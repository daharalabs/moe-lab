"""Rehearsal of the public-model study on CPU: a tiny randomly initialised checkpoint is written to disk in the released
per-expert layout, loaded back through ``AutoModelForCausalLM.from_pretrained`` the way the Modal driver loads the real
weights, and every analysis stage (calibration, router statistics, EP simulation, pruning) runs on a random token sample.
No download, no GPU, no network.  Covers the three families that have an entry in ``moelab.hf_moe``'s registry that this
study can load as plain transformers models: OLMoE, Qwen1.5-MoE and DeepSeek-V2-Lite.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip('transformers')
from transformers import AutoModelForCausalLM  # noqa: E402

from moelab import hf_moe, public_study  # noqa: E402

from .test_hf_moe import _make as make_olmoe  # noqa: E402
from .test_hf_moe_public_families import V, build_dsv2, build_qwen, randomise_routers  # noqa: E402

pytestmark = pytest.mark.filterwarnings('ignore')


def _qwen():
    torch.manual_seed(0)
    return randomise_routers(build_qwen())


def _dsv2():
    torch.manual_seed(0)
    return randomise_routers(build_dsv2())


CASES = [pytest.param((_qwen, 'qwen2_moe', 60, 4, 3), id='qwen1.5-moe'),
         pytest.param((_dsv2, 'deepseek_v2', 64, 6, 2), id='deepseek-v2-lite'),
         pytest.param((lambda: make_olmoe(False), 'olmoe', 8, 2, 3), id='olmoe-control')]


@pytest.fixture(params=CASES)
def checkpoint(request, tmp_path):
    build, fam, E, K, L = request.param
    src = build()
    src.save_pretrained(tmp_path)                    # the released layout: one tensor set per expert
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32, experts_implementation='eager').eval()
    return dict(src=src, model=loaded, fam=fam, E=E, K=K, L=L, path=tmp_path)


def test_released_layout_round_trips_through_from_pretrained(checkpoint):
    src, m, E, K, L = (checkpoint[k] for k in ('src', 'model', 'E', 'K', 'L'))
    assert hf_moe.family_of(m).name == checkpoint['fam']
    assert hf_moe.n_experts_topk(m) == (E, K) and len(hf_moe.gates(m)) == L
    ids = torch.randint(0, V, (2, 9), generator=torch.Generator().manual_seed(3))
    with hf_moe.Recorder(src, store=True) as ra, hf_moe.Recorder(m, store=True) as rb, torch.no_grad():
        la, lb = src(ids, use_cache=False).logits, m(ids, use_cache=False).logits
    for l in range(L):
        assert torch.equal(ra.idx[l][0], rb.idx[l][0])                    # same routing from the reloaded weights
    assert torch.allclose(la, lb, atol=1e-5)                              # same function (eager vs default expert kernel)


def _run(checkpoint, fracs=(0.25, 0.5), seeds=(0, 1), batch=4):
    m, E, K, L = (checkpoint[k] for k in ('model', 'E', 'K', 'L'))
    calib, ev = public_study.tiny_sample(V, 4, 16, seed=1), public_study.tiny_sample(V, 8, 16, seed=2)
    saved = []
    sample = {'calibration_sequences': 4, 'evaluation_sequences': 8}
    out = public_study.describe(m, 'tiny/' + checkpoint['fam'], 'cpu', 'float32', torch.__version__, 'x', True, sample)
    out = public_study.run_stages(m, calib, ev, out, lambda stage: saved.append((stage, json.dumps(out))), fracs=fracs,
                                  seeds=seeds, batch=batch, log=lambda *a: None)
    return out, saved, calib, ev


def test_every_stage_runs_and_is_saved_in_order(checkpoint):
    out, saved, calib, ev = _run(checkpoint)
    assert [s for s, _ in saved] == ['calibration', 'A_router', 'C_ep', 'D_prune_0.25', 'D_prune_0.5']
    assert out['family'] == checkpoint['fam'] and out['layers'] == checkpoint['L'] and out['experts'] == checkpoint['E']
    assert out['top_k'] == checkpoint['K']
    json.loads(json.dumps(out))                                           # plain JSON types only
    for _, snap in saved:                                                 # each snapshot is valid JSON of what existed so far
        json.loads(snap)
    assert 'D_prune' not in json.loads(saved[0][1]) and 'A_router' not in json.loads(saved[0][1])


def test_router_statistics_match_counting_by_hand(checkpoint):
    out, _, calib, ev = _run(checkpoint)
    m, E, K, L = (checkpoint[k] for k in ('model', 'E', 'K', 'L'))
    a = out['A_router']
    assert a['tokens'] == ev.numel()
    with hf_moe.Recorder(m, store=True) as rec, torch.no_grad():
        for i in range(0, len(ev), 4):
            rec.set_shape(4, ev.shape[1])
            m(ev[i:i + 4], use_cache=False)
    for l in range(L):
        ref = np.bincount(torch.cat(rec.idx[l]).reshape(-1).numpy(), minlength=E)
        assert (np.array(a['counts'][l]) == ref).all() and sum(a['counts'][l]) == ev.numel() * K
    assert out['calibration_counts'] and all(sum(c) == calib.numel() * K for c in out['calibration_counts'])
    mean = np.array(a['counts']).mean(1)
    assert a['maxvio'] == pytest.approx(((np.array(a['counts']).max(1) - mean) / mean).tolist())


def test_baseline_loss_is_the_models_own_next_token_loss(checkpoint):
    out, _, calib, ev = _run(checkpoint)
    m = checkpoint['model']
    with torch.no_grad():
        lg = m(ev, use_cache=False).logits[:, :-1].float()
    ref = torch.nn.functional.cross_entropy(lg.reshape(-1, V), ev[:, 1:].reshape(-1)).item()
    assert out['base']['nll'] == pytest.approx(ref, rel=1e-4) and out['base']['predicted_tokens'] == 8 * 15


def test_pruning_stage_removes_the_stated_share_and_leaves_no_hooks(checkpoint):
    out, _, calib, ev = _run(checkpoint)
    m, E, K = checkpoint['model'], checkpoint['E'], checkpoint['K']
    D = out['D_prune']
    assert D['fracs'] == [0.25, 0.5] and D['seeds_random'] == [0, 1]
    for f in D['fracs']:
        row = D['results'][str(f)]
        assert set(row) == {'reap', 'frequency', 'random_s0', 'random_s1'}
        for crit, v in row.items():
            assert v['experts_kept_per_layer'] == E - min(int(round(f * E)), E - K)
            assert np.isfinite(v['nll']) and v['delta_nll'] == pytest.approx(v['nll'] - out['base']['nll'])
    # the study leaves no hook behind on gates or experts
    assert not any(g._forward_hooks or g._forward_pre_hooks for g in hf_moe.gates(m))
    assert not any(e._forward_hooks or e._forward_pre_hooks for e in hf_moe.experts(m))


def test_calibration_counts_and_both_keep_masks_are_recomputed_from_the_result(checkpoint):
    """calibration_counts equal a hand count over the calibration sample, and the reap / frequency pruned losses equal a direct
    pruned pass with the keep masks recomputed from the saved scores and counts (as the random_s0 test does for the random one)."""
    out, _, calib, ev = _run(checkpoint)
    m, E, K, L = (checkpoint[k] for k in ('model', 'E', 'K', 'L'))
    with hf_moe.Recorder(m) as rec, torch.no_grad():
        for i in range(0, len(calib), 4):
            rec.set_shape(4, calib.shape[1])
            m(calib[i:i + 4], use_cache=False)
    hand = np.array(rec.stats()['counts'])
    assert (np.array(out['calibration_counts']) == hand).all()
    scores = {'reap': np.array(out['reap_calibration']['score']), 'frequency': np.array(out['calibration_counts'], dtype=float)}
    assert scores['reap'].shape == (L, E) and (scores['reap'] >= 0).all()
    for f in (0.25, 0.5):
        for crit, sc in scores.items():
            keep = hf_moe.keep_mask(sc, f, min_keep=K)
            with hf_moe.Pruner(m, keep):
                a, b = hf_moe.nll(m, ev, batch=4)
            assert out['D_prune']['results'][str(f)][crit]['nll'] == pytest.approx(a / b, rel=1e-6), (crit, f)


def test_ep_summary_is_fitted_on_calibration_and_measured_on_held_out(checkpoint):
    """The argument order matters: placements are fitted on the calibration counts and measured on the held-out counts."""
    out, *_ = _run(checkpoint)
    cal, held = np.array(out['calibration_counts']), np.array(out['A_router']['counts'])
    right, swapped = hf_moe.ep_summary(cal, held, G=8), hf_moe.ep_summary(held, cal, G=8)
    for kind in ('inorder', 'greedy', 'greedy_oracle'):
        assert out['C_ep'][kind]['layers'] == right[kind]['layers']
    assert any(right[k]['layers'] != swapped[k]['layers'] for k in ('inorder', 'greedy', 'greedy_oracle')), 'order untestable here'
    assert any(out['C_ep'][k]['layers'] != swapped[k]['layers'] for k in ('inorder', 'greedy', 'greedy_oracle'))


def test_pruning_is_deterministic_and_matches_one_direct_pruned_pass(checkpoint):
    a, _, calib, ev = _run(checkpoint)
    b, *_ = _run(checkpoint)
    assert a['D_prune']['results'] == b['D_prune']['results']
    m, E, K, L = (checkpoint[k] for k in ('model', 'E', 'K', 'L'))
    keep = hf_moe.keep_mask(np.random.default_rng(1000).random((L, E)), 0.25, min_keep=K)
    with hf_moe.Pruner(m, keep):
        s, n = hf_moe.nll(m, ev, batch=4)
    assert a['D_prune']['results']['0.25']['random_s0']['nll'] == pytest.approx(s / n, rel=1e-6)


def test_ep_summary_is_in_the_result(checkpoint):
    out, *_ = _run(checkpoint)
    c = out['C_ep']
    assert c['G'] == 8 and {'inorder', 'greedy', 'greedy_oracle'} <= set(c)
    assert len(c['greedy']['layers']) == checkpoint['L'] and c['greedy']['mean'] >= 1.0


def test_dsv2_layer_count_is_moe_layers_only(tmp_path):
    out, *_ = _run(dict(model=_dsv2(), fam='deepseek_v2', E=64, K=6, L=2))
    assert out['layers'] == 2 and out['hidden_layers'] == 3             # the dense first layer has no router


def _load_driver(monkeypatch, name):
    """Import tools/modal_public.py against a stand-in ``modal`` module (CI does not install modal): every call on it returns
    another stand-in, which is all the module needs at import time (Image, App, Volume, the function decorators)."""
    import sys
    from unittest.mock import MagicMock
    monkeypatch.setitem(sys.modules, 'modal', MagicMock(name='modal'))
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, root / 'tools' / 'modal_public.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_modal_driver_passes_its_settings_to_the_container(monkeypatch):
    """The container re-imports the driver module, so the model id, result tag and batch size must travel with the function."""
    monkeypatch.setenv('MOELAB_HF_MODEL', 'Qwen/Qwen1.5-MoE-A2.7B')
    monkeypatch.setenv('MOELAB_PUBLIC_TAG', 'qwen15moe')
    monkeypatch.setenv('MOELAB_BATCH', '4')
    monkeypatch.delenv('MOELAB_GPU', raising=False)
    mod = _load_driver(monkeypatch, 'modal_public_under_test')
    assert (mod.MODEL, mod.TAG, mod.BATCH, mod.GPU) == ('Qwen/Qwen1.5-MoE-A2.7B', 'qwen15moe', 4, 'A100-80GB')
    assert mod.REMOTE_ENV['MOELAB_HF_MODEL'] == mod.MODEL and mod.REMOTE_ENV['MOELAB_PUBLIC_TAG'] == 'qwen15moe'
    assert mod.REMOTE_ENV['MOELAB_BATCH'] == '4' and mod.RESULT_PREFIX == 'qwen15moe_'


def test_modal_driver_defaults_are_the_committed_olmoe_settings(monkeypatch):
    for k in ('MOELAB_HF_MODEL', 'MOELAB_PUBLIC_TAG', 'MOELAB_BATCH', 'MOELAB_TIMEOUT', 'MOELAB_GPU'):
        monkeypatch.delenv(k, raising=False)
    mod = _load_driver(monkeypatch, 'modal_public_default')
    assert (mod.MODEL, mod.TAG, mod.BATCH, mod.TIMEOUT, mod.GPU, mod.RESULT_PREFIX) == \
           ('allenai/OLMoE-1B-7B-0924', 'olmoe', 8, 3600, 'A100-80GB', '')
    assert (mod.SEQ, mod.CALIB_SEQ, mod.EVAL_SEQ, mod.FRACS, mod.RANDOM_SEEDS) == (2048, 64, 512, (0.125, 0.25, 0.5), (0, 1, 2))
