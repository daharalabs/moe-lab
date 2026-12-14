import json
import math

import pytest
import torch

from moelab import store, train
from moelab.data import Windows, data_dir

pytestmark = pytest.mark.integration


@pytest.fixture
def one_thread():
    """CPU reductions vary with the thread count (~1e-4) between otherwise identical runs: pin it for float comparisons."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_train_20_steps_then_checkpoint_roundtrip(ci_env, f32, ci_cfg, ffn):
    extra = dict(ffn='moe', n_experts=16, top_k=4) if ffn == 'moe' else {}
    cfg = ci_cfg(name=f'rt-{ffn}', save=f'rt-{ffn}', **extra)
    out = train.run(cfg, verbose=False)
    assert out['steps'] == 20 and not out['diverged']
    # The stub tokens are uniform random over 512 ids, so nothing can be learned: the loss must sit at chance, ln(512) = 6.2383.
    # Measured on 20 steps: 6.2473 (dense) and 6.2442 (MoE), i.e. within 0.01.  A band of 0.1 still catches a loss that is
    # NaN, diverged, or stuck at the initial value of a broken head (which a bare `< 8` let through).
    assert abs(out['final_val'] - math.log(512)) < 0.1, out['final_val']

    dev = torch.device('cpu')
    model, c = train.load_ckpt(f'rt-{ffn}', dev)
    val = Windows(data_dir() / 'val.bin', c['seq'], seed=99)
    again = train.evaluate(model, val, c, dev, c['final_eval_tokens'])
    assert again == pytest.approx(out['final_val'], abs=1e-4)
    model2, _ = train.load_ckpt(f'rt-{ffn}', dev)
    assert again == train.evaluate(model2, val, c, dev, c['final_eval_tokens'])   # identical, not just close
    store.save(f'run_rt-{ffn}', out)
    assert json.loads(store.path(f'run_rt-{ffn}').read_text())['steps'] == 20


def test_expert_choice_trains_and_evaluates_causally(ci_env, f32, ci_cfg):
    """A short expert-choice run: even load and a tokens-with-zero-experts curve in training, causal eval on a saved checkpoint."""
    cfg = ci_cfg(name='rt-ec', save='rt-ec', ffn='moe', n_experts=16, top_k=4, router='expert_choice', ec_capacity=1.0,
                 score='softmax', balance='none', seq_aux=0.0, trace=True)
    out = train.run(cfg, verbose=False)
    assert out['steps'] == 20 and not out['diverged'] and out['final_val'] < 8
    cv = out['curve']
    assert all(v == 0 for v in cv['maxvio']) and all(v == 0 for v in cv['dead'])      # perfect balance by construction
    assert all(0.0 <= v < 1.0 for v in cv['zero_tok'])
    model, c = train.load_ckpt('rt-ec', torch.device('cpu'))
    assert model.moes()[0].c.router == 'expert_choice'
    val = Windows(data_dir() / 'val.bin', c['seq'], seed=99)
    assert train.evaluate(model, val, c, torch.device('cpu'), c['final_eval_tokens']) == pytest.approx(out['final_val'], abs=1e-4)


@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_mixture_of_depths_trains_and_reports_the_eval_mismatch(ci_env, f32, ci_cfg, one_thread, ffn):
    extra = dict(ffn='moe', n_experts=16, top_k=4) if ffn == 'moe' else {}
    out = train.run(ci_cfg(name=f'mod-{ffn}', save=f'mod-{ffn}', mod_capacity=0.25, mod_every=2, **extra), verbose=False)
    assert out['steps'] == 20 and not out['diverged'] and out['final_val'] < 8
    assert out['counts']['mod'] > 0
    final = out['evals']['mod'][-1]
    assert set(final) == {'predictor', 'threshold', 'topk'}
    assert final['predictor']['val'] == pytest.approx(out['final_val'], abs=1e-4)         # the reported val is the causal path
    assert len(out['evals']['mod']) == len(out['evals']['val'])
    assert len(out['curve']['mod_acc']) == len(out['curve']['loss'])
    model, c = train.load_ckpt(f'mod-{ffn}', torch.device('cpu'))
    assert [b.mod is not None for b in model.blocks] == [False, True]
    val = Windows(data_dir() / 'val.bin', c['seq'], seed=99)
    assert train.evaluate(model, val, c, torch.device('cpu'), c['final_eval_tokens']) == pytest.approx(out['final_val'], abs=1e-4)


def test_run_without_mod_has_no_mod_keys(ci_env, f32, ci_cfg):
    out = train.run(ci_cfg(name='nomod'), verbose=False)
    assert 'mod' not in out['evals'] and 'mod' not in out['counts'] and 'mod_acc' not in out['curve']


def test_run_rejects_monitor_with_mod_blocks(ci_env, f32, ci_cfg):
    with pytest.raises(ValueError, match='Mixture-of-Depths'):
        train.run(ci_cfg(name='mod-mon', ffn='moe', n_experts=16, top_k=4, mod_capacity=0.25, monitor=True), verbose=False)
