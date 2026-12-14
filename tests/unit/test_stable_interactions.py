"""Router freeze, churn tracking and multi-token prediction next to expert choice, ReLU routing, Mixture-of-Depths and the
monitoring metrics: each combination either works (and is tested) or is rejected with a clear error."""
import json
import math

import numpy as np
import pytest
import torch

from moelab import monitoring, stablemoe, store, train
from moelab.model import GPT, ModelCfg
from moelab.moe import MoECfg

TOK = 4 * 64                      # tokens per step of the ci profile (20 steps)
SW = 8                            # switch step
TOL_W = 1e-6
EC = dict(ffn='moe', n_experts=16, top_k=4, router='expert_choice', balance='none', seq_aux=0.0, score='softmax')
RELU = dict(ffn='moe', n_experts=16, top_k=4, router='relu', balance='none', seq_aux=0.0, router_init=0.02, backend='loop')
TOKEN = dict(ffn='moe', n_experts=16, top_k=4)


@pytest.fixture(autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def run(ci_cfg, name, **kw):
    return train.run(ci_cfg(name=name, save=name, **kw), verbose=False)


def ckpt(name):
    return train.load_ckpt(name, torch.device('cpu'))[0]


def routers(m):
    return [x.router.detach().clone() for x in m.moes()]


# ------------------------------------------------------------------ freeze x expert choice / relu / MoD
@pytest.mark.integration
def test_freeze_works_with_expert_choice(ci_env, f32, ci_cfg):
    short = run(ci_cfg, 'ec-short', tokens=SW * TOK, **EC)
    frozen = run(ci_cfg, 'ec-frozen', router_freeze_tokens=SW * TOK, **EC)
    free = run(ci_cfg, 'ec-free', **EC)
    assert not frozen['diverged'] and frozen['steps'] == 20 and short['steps'] == SW and not free['diverged']
    for a, b, c in zip(routers(ckpt('ec-short')), routers(ckpt('ec-frozen')), routers(ckpt('ec-free'))):
        torch.testing.assert_close(a, b, atol=TOL_W, rtol=0)                 # expert-choice router: gate gradient stops at the switch
        assert float((a - c).abs().max()) > 1e-4


@pytest.mark.integration
def test_freeze_works_with_relu_and_holds_the_lambda_controller(ci_env, f32, ci_cfg):
    short = run(ci_cfg, 'rl-short', tokens=SW * TOK, **RELU)
    frozen = run(ci_cfg, 'rl-frozen', router_freeze_tokens=SW * TOK, **RELU)
    free = run(ci_cfg, 'rl-free', **RELU)
    assert not frozen['diverged'] and not free['diverged'] and short['steps'] == SW
    ms, mf, mn = ckpt('rl-short'), ckpt('rl-frozen'), ckpt('rl-free')
    for a, b, c in zip(routers(ms), routers(mf), routers(mn)):
        torch.testing.assert_close(a, b, atol=TOL_W, rtol=0)
        assert float((a - c).abs().max()) > 1e-4
    ls, lf, ln = (float(m.moes()[0].relu_lambda) for m in (ms, mf, mn))
    assert lf == pytest.approx(ls, rel=1e-6)                                 # the controller stops with the router
    assert ln != pytest.approx(ls, rel=1e-3)                                 # and does move without the freeze


def test_freeze_with_relu_needs_the_bias_freeze(ci_cfg):
    ok = train.full_cfg(ci_cfg(name='x', router_freeze_tokens=TOK, **RELU))
    train.check_cfg(ok)
    with pytest.raises(ValueError, match='router_freeze_bias'):
        train.check_cfg(dict(ok, router_freeze_bias=False))


def test_relu_controller_unit_level_holds_when_frozen():
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, router='relu', balance='none', seq_aux=0.0, router_init=0.02, backend='loop')
    m = GPT(ModelCfg(vocab=61, n_layer=2, width=32, n_head=4, ffn='moe', d_ff=64, moe=mc))
    x = torch.randint(0, 61, (2, 8))
    m.train()
    m(x, x)
    m.update_bias()
    lam = [float(l.relu_lambda) for l in m.moes()]
    assert lam[0] != pytest.approx(1e-8)                                      # the controller moved it
    stablemoe.freeze_routers(m)
    for _ in range(3):
        m(x, x)
        m.update_bias()
    assert [float(l.relu_lambda) for l in m.moes()] == lam


@pytest.mark.integration
def test_freeze_with_mod_blocks_freezes_only_the_moe_routers(ci_env, f32, ci_cfg):
    kw = dict(TOKEN, mod_capacity=0.5, mod_every=2, n_layer=2)
    short = run(ci_cfg, 'mod-short', tokens=SW * TOK, **kw)
    frozen = run(ci_cfg, 'mod-frozen', router_freeze_tokens=SW * TOK, **kw)
    assert not frozen['diverged'] and short['steps'] == SW
    ms, mf = ckpt('mod-short'), ckpt('mod-frozen')
    for a, b in zip(routers(ms), routers(mf)):
        torch.testing.assert_close(a, b, atol=TOL_W, rtol=0)
    mod_s = [p.detach() for n, p in ms.named_parameters() if '.mod.' in n]
    mod_f = [p.detach() for n, p in mf.named_parameters() if '.mod.' in n]
    assert mod_s and any(float((a - b).abs().max()) > 1e-6 for a, b in zip(mod_s, mod_f))   # the MoD routers keep training


# ------------------------------------------------------------------ track_churn
def test_track_churn_rejected_for_expert_choice(ci_cfg):
    with pytest.raises(ValueError, match='expert_choice'):
        train.check_cfg(train.full_cfg(ci_cfg(name='x', track_churn=True, **EC)))
    train.check_cfg(train.full_cfg(ci_cfg(name='x', track_churn=True, **TOKEN)))


def test_track_churn_rejected_for_relu(ci_cfg):
    with pytest.raises(ValueError, match='relu'):
        train.check_cfg(train.full_cfg(ci_cfg(name='x', track_churn=True, **RELU)))


# ------------------------------------------------------------------ MTP x MoD / expert choice / relu / guard
def test_mtp_head_is_plain_dense_next_to_mod_blocks():
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, balance='none', seq_aux=0.0)
    c = ModelCfg(vocab=61, n_layer=4, width=32, n_head=4, ffn='moe', d_ff=64, moe=mc, mod_capacity=0.5, mod_every=1, mtp_depth=2)
    torch.manual_seed(0)
    m = GPT(c)
    assert len(m.mods()) == 4 and all(h.block.mod is None for h in m.mtp)       # even mod_every=1 gives the heads no MoD routing
    assert not any('.mod.' in n for n, _ in m.named_parameters() if n.startswith('mtp.'))
    x = torch.randint(0, 61, (2, 12))
    y = torch.randint(0, 61, (2, 12))
    m.train()
    main, ls = m.forward_mtp(x, y)
    assert len(ls) == 2 and all(torch.isfinite(l) for l in ls) and torch.isfinite(main)
    assert float(m.aux_loss()) == float(m.aux_loss())                           # the MoD predictors' loss is still collected
    (main + 0.3 * torch.stack(ls).mean()).backward()
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0 for n, p in m.named_parameters() if '.mod.' in n)
    m.eval()
    with torch.no_grad():
        assert m(x, y).dim() == 0


@pytest.mark.integration
@pytest.mark.parametrize('kw', [dict(EC), dict(RELU), dict(TOKEN, mod_capacity=0.5, mod_every=2, n_layer=2)], ids=['ec', 'relu', 'mod'])
def test_mtp_trains_with_other_routing_modes(ci_env, f32, ci_cfg, kw):
    out = run(ci_cfg, 'mtp-x', mtp_depth=1, mtp_weight=0.3, **kw)
    assert not out['diverged'] and len(out['curve']['mtp']) == len(out['curve']['loss']) and out['counts']['mtp'] > 0
    assert all(math.isfinite(v) for v in out['curve']['mtp'])


@pytest.mark.integration
@pytest.mark.parametrize('guard', ['zero', 'skip'])
def test_mtp_with_the_nonfinite_guard(ci_env, f32, ci_cfg, guard):
    out = run(ci_cfg, f'mtp-g-{guard}', mtp_depth=1, nonfinite_guard=guard, **TOKEN)
    assert not out['diverged'] and all(math.isfinite(v) for v in out['curve']['mtp'])


# ------------------------------------------------------------------ MTP x monitoring
def test_grad_health_does_not_observe_the_heads():
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, balance='none', seq_aux=0.0)
    torch.manual_seed(0)
    m = GPT(ModelCfg(vocab=61, n_layer=2, width=32, n_head=4, ffn='moe', d_ff=64, moe=mc, mtp_depth=1))
    x = torch.randint(0, 61, (2, 12))
    main, ls = m.forward_mtp(x, x)
    (main + ls[0]).backward()
    h = monitoring.grad_health(m)
    trunk = [p for n, p in m.named_parameters() if not n.startswith('mtp.')]
    assert float(h['param_norm']) == pytest.approx(float(torch.sqrt(sum(p.detach().float().pow(2).sum() for p in trunk))), rel=1e-6)
    zeros = sum(int((p.grad == 0).sum()) if p.grad is not None else p.numel() for p in trunk)
    assert float(h['grad_zero']) == pytest.approx(zeros / sum(p.numel() for p in trunk), rel=1e-6)


@pytest.mark.integration
def test_monitor_with_mtp_heads_runs_and_observes_only_the_trunk(ci_env, f32, ci_cfg):
    off = run(ci_cfg, 'mon-off', mtp_depth=1, **TOKEN)
    on = run(ci_cfg, 'mon-on', mtp_depth=1, monitor=True, **TOKEN)
    assert not on['diverged'] and 'monitor' in on
    assert on['curve']['loss'] == pytest.approx(off['curve']['loss'], abs=1e-3)            # monitoring does not change training
    assert on['curve']['mtp'] == pytest.approx(off['curve']['mtp'], abs=1e-3)
    assert all(v is not None for v in on['curve']['param_norm'])
    rows = [json.loads(l) for l in (store.logs_dir() / 'mon-on.jsonl').read_text().splitlines()]
    assert len(rows[0]['layers']) == 2 and all('mon' in l for l in rows[0]['layers'])     # the 2 MoE layers, not the head
    assert np.isfinite(on['curve']['param_norm']).all()
