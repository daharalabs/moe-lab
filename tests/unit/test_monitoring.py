"""Issue #23: the monitoring collector (``moelab/monitoring.py``) wired into the layer and the training loop.

What is checked: each logged number equals a direct recomputation from the layer's own routing; logging off changes nothing
and logging on changes nothing about training either (bit-identical); no device-to-host read happens while a forward is
observed; the probes leave the model as they found it; the non-finite guard skips or zeroes a bad step."""
import json

import pytest
import torch
import torch.nn.functional as F

from moelab import arms, metrics as M, monitoring, store, train
from moelab.moe import MoE, MoECfg

pytestmark = pytest.mark.unit


def layer(E=8, k=2, C=16, h=8, seed=0, ranks=4, nodes=2, mon=True, **kw):
    torch.manual_seed(seed)
    cfg = dict(n_experts=E, top_k=k, d_expert=h, **{'router_init': 0.5, **kw})
    m = MoE(C, MoECfg(**cfg), 2).train()
    if mon:
        m.mon = monitoring.LayerMonitor(E, k, ranks, nodes)
    return m


def routed_counts(m, x):
    """capture the layer's routing of x (eval-free: capture works in train mode) and return idx, w"""
    m.capture = []
    m(x)
    idx, w = m.capture[0]
    m.capture = None
    return idx.long(), w.double()


# ------------------------------------------------------------------ the layer collector
def test_layer_monitor_matches_direct_recomputation(f64):
    m = layer(d_shared=8, backend='loop')
    x = torch.randn(2, 16, 16)
    m.capture = []
    y = m(x)
    idx, w = m.capture[0][0].long(), m.capture[0][1].double()
    m.capture = None
    st = m.read_stats()
    out = m.mon.read(st['counts'])
    B, T, E, k = 2, 16, 8, 2
    assert out['calls'] == 1
    assert out['mv_mb_mean'] == pytest.approx(st['maxvio'])                       # one call: window MaxVio = micro-batch MaxVio
    seq = torch.stack([torch.bincount(idx[b * T:(b + 1) * T].reshape(-1), minlength=E).double() for b in range(B)])
    ref = M.maxvio(seq)
    assert out['mv_seq_mean'] == pytest.approx(float(ref.mean())) and out['mv_seq_max'] == pytest.approx(float(ref.max()))
    assert out['mv_seq_p95'] == pytest.approx(float(torch.quantile(ref, 0.95)))
    sw = M.selected_weight_stats(w)
    assert out['q_max'] == pytest.approx(float(sw['max_q'])) and out['q_rms'] == pytest.approx(float(sw['rms']))
    assert out['q_ent'] == pytest.approx(float(sw['ent_q'])) and out['q_max1_max2'] == pytest.approx(float(sw['max1_max2']))
    assert out['aux'] == pytest.approx(float(m.aux.detach()))                              # item 4: per-layer aux loss
    sh = m.shared(x)
    routed = y - sh
    rr = M.shared_routed_ratio(sh, routed)
    assert out['shared_ratio'] == pytest.approx(float(rr['sum_ratio'] / rr['n_valid']))
    assert out['shared_zero_den'] == 0
    assert sum(out['rank_load']) == B * T * k and len(out['rank_load']) == 4
    assert 1.0 <= out['fan_rank_mean'] <= k and 1.0 <= out['fan_node_mean'] <= out['fan_rank_mean']
    place = M.contiguous_placement(8, 4)
    assert out['rank_maxvio'] == pytest.approx(M.rank_maxvio(M.rank_loads(st['counts'], place, 4)))
    assert 'cap_demand_over_cap' not in out                                       # dropless layer: no capacity metrics


@pytest.mark.parametrize('backend', ['loop', 'bmm'])
def test_expert_output_norms_equal_brute_force_on_every_backend(f64, backend):
    m = layer(backend=backend, seed=1)
    x = torch.randn(2, 16, 16)
    idx, _ = routed_counts(layer(backend='loop', seed=1, mon=False), x)           # same weights (same seed), same routing
    m(x)
    out = m.mon.read(torch.bincount(idx.reshape(-1), minlength=8).tolist())
    xf, h = x.reshape(-1, 16), 8
    ref = []
    for e in range(8):
        rows = (idx == e).any(-1).nonzero().flatten()
        if len(rows) == 0:
            assert out['expert_norm'][e] == 0.0
            continue
        hgu = xf[rows] @ m.w_gu[e]
        o = (F.silu(hgu[:, :h]) * hgu[:, h:]) @ m.w_d[e]
        ref.append(float(o.norm(dim=-1).mean()))
        assert out['expert_norm'][e] == pytest.approx(ref[-1], abs=1e-5)             # the log rounds to 5 decimals
    nz = torch.tensor(ref)
    med = torch.quantile(nz, 0.5)
    assert out['en_max_med'] == pytest.approx(float(nz.max() / med), rel=1e-4)
    assert out['en_min_med'] == pytest.approx(float(nz.min() / med), rel=1e-4)


def test_capacity_metrics_report_intended_demand(f64):
    m = layer(capacity_factor=1.0, router_init=3.0, seed=2)
    x = torch.randn(2, 16, 16)
    idx, _ = routed_counts(m, x)
    m.mon.read([0] * 8)                                                           # discard the capture call's window
    m(x)
    st = m.read_stats()
    out = m.mon.read(st['counts'])
    cnt = torch.bincount(idx.reshape(-1), minlength=8)
    cap = -(-(32 * 2) // 8)                                                       # ceil(N k / E * 1.0) = 8
    ref = M.capacity_overflow(cnt, cap)
    assert out['cap_demand_over_cap'] == pytest.approx(float(ref['demand_over_cap']))
    assert out['cap_overflow_experts'] == pytest.approx(float(ref['n_over']))
    assert st['dropped'] == pytest.approx(float(ref['dropped_frac']))             # the existing metric agrees with the new one
    assert out['cap_demand_over_cap'] > 1                                         # this skewed router overflows


def test_recompute_does_not_double_count_expert_norms(f64):
    m = layer(recompute=True)
    x = torch.randn(2, 16, 16, requires_grad=True)
    m(x).sum().backward()                                                         # forward + checkpoint recompute
    assert float(m.mon.en_n.sum()) == 2 * 16 * 2                                  # N k rows, once


def test_eval_forward_is_not_observed(f64):
    m = layer().eval()
    m(torch.randn(2, 16, 16))
    assert m.mon.n == 0 and m.mon.read([0] * 8) == {}


def test_hash_router_has_no_router_distribution(f64):
    m = layer(router='hash', balance='none', seq_aux=0.0, hash_vocab=64)
    m(torch.randn(2, 16, 16), torch.randint(0, 64, (2, 16)))
    out = m.mon.read([1] * 8)
    assert out['topk_mass'] is None and out['q_max1_max2'] == pytest.approx(1.0)


def test_observing_does_not_touch_the_host(f64, monkeypatch):
    m = layer(d_shared=8, capacity_factor=1.0, backend='bmm')
    x = torch.randn(2, 16, 16)
    idx, w = routed_counts(layer(d_shared=8, capacity_factor=1.0, mon=False), x)
    Pn = torch.rand(32, 8).softmax(-1)
    counts = torch.bincount(idx.reshape(-1), minlength=8).double()
    y = torch.randn(2, 16, 16)

    def boom(*a, **k):
        raise AssertionError('host read during observation')
    for name in ('item', 'tolist', '__float__', '__int__', '__bool__', '__index__'):
        monkeypatch.setattr(torch.Tensor, name, boom)
    m.mon.observe(idx, w, Pn, counts, 2, 16, torch.zeros(()), y, y, 8)
    m.mon.observe_experts(torch.randn(64, 16), torch.tensor([8, 8, 8, 8, 8, 8, 8, 8]))
    monitoring.grad_health(types_model(m))                                        # parameter norm / zero fraction stay on device


def types_model(m):
    class _M(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.m = m

        def moes(s):
            return [s.m]
    return _M()


def test_monitor_on_leaves_outputs_and_gradients_bit_identical(f64):
    x = torch.randn(2, 16, 16)
    outs = []
    for on in (False, True):
        m = layer(d_shared=8, capacity_factor=1.5, mon=on)
        y = m(x)
        (y.pow(2).sum() + m.aux).backward()
        outs.append((y, [p.grad.clone() for p in m.parameters()]))
    assert torch.equal(outs[0][0], outs[1][0])
    assert all(torch.equal(a, b) for a, b in zip(outs[0][1], outs[1][1]))


def test_off_by_default():
    m = MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8), 2)
    assert m.mon is None


# ------------------------------------------------------------------ item 3: parameter and gradient health
def test_grad_health_matches_manual(ci_env, f32, ci_cfg):
    model = train.build(train.full_cfg(ci_cfg(name='h', ffn='moe', n_experts=16, top_k=4)), torch.device('cpu'))
    x = torch.randint(0, 512, (2, 32))
    model(x, x).backward()
    h = monitoring.grad_health(model)
    allp = list(model.parameters())
    assert float(h['param_norm']) == pytest.approx(float(torch.sqrt(sum((p.double() ** 2).sum() for p in allp))), rel=1e-5)
    zeros = sum(int((p.grad == 0).sum()) for p in allp if p.grad is not None)
    total = sum(p.numel() for p in allp)
    assert float(h['grad_zero']) == pytest.approx(zeros / total, rel=1e-6)
    ex = [p for m in model.moes() for p in (m.w_gu, m.w_d)]
    assert float(h['expert_param_norm']) == pytest.approx(float(torch.sqrt(sum((p.double() ** 2).sum() for p in ex))), rel=1e-5)
    assert float(h['expert_grad_zero']) == pytest.approx(sum(int((p.grad == 0).sum()) for p in ex) / sum(p.numel() for p in ex))
    dense = train.build(train.full_cfg(ci_cfg(name='d', ffn='dense')), torch.device('cpu'))
    assert 'expert_param_norm' not in monitoring.grad_health(dense)


def test_grad_health_counts_a_dead_expert(ci_env, f32, ci_cfg):
    model = train.build(train.full_cfg(ci_cfg(name='h', ffn='moe', n_experts=16, top_k=4, n_layer=1)), torch.device('cpu'))
    m = model.moes()[0]
    m.keep = torch.arange(16) < 8                                                 # experts 8..15 can never be chosen
    x = torch.randint(0, 512, (2, 32))
    model(x, x).backward()
    assert float(monitoring.grad_health(model)['expert_grad_zero']) == pytest.approx(0.5)


# ------------------------------------------------------------------ the training loop
def _run(ci_env, ci_cfg, name, **kw):
    cfg = ci_cfg(name=name, ffn='moe', n_experts=16, top_k=4, **kw)
    return train.run(cfg, verbose=False)


@pytest.fixture(autouse=True)
def one_thread():
    """CPU matmul reductions vary with the thread count between otherwise identical runs (~1e-4 in the grad norm): pin it."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def assert_same_curve(a, b, key, tol=1e-3):
    """identical training curves: integers and None exactly, floats within ``tol`` (residual CPU-thread noise).  The layer-level
    tests above compare outputs and gradients bit for bit in float64."""
    x, y = a['curve'][key], b['curve'][key]
    assert len(x) == len(y), key
    for u, v in zip(x, y):
        if isinstance(u, float) and isinstance(v, float):
            assert u == pytest.approx(v, abs=tol), key
        else:
            assert u == v, key


OLD_CURVE = ('tokens', 'loss', 'aux', 'lr', 'gnorm', 'rgnorm', 'maxvio', 'maxvio_max', 'dead', 'entropy', 'z', 'dropped',
             'zero_tok')


@pytest.mark.parametrize('kw', [dict(balance='bias'), dict(d_shared=16, capacity_factor=1.0),
                                dict(balance='aux', score='softmax', recompute=True)])
def test_monitor_on_trains_bit_identically(ci_env, f32, ci_cfg, kw):
    a = _run(ci_env, ci_cfg, 'off', **kw)
    b = _run(ci_env, ci_cfg, 'on', monitor=True, **kw)
    for key in OLD_CURVE:
        assert_same_curve(a, b, key)                                              # every training curve
    assert a['evals']['val'] == pytest.approx(b['evals']['val'], abs=1e-4)
    assert a['final_val'] == pytest.approx(b['final_val'], abs=1e-5)             # CPU matmul reductions vary at ~1e-7 between identical runs
    assert torch.allclose(torch.tensor(a['final_bias']), torch.tensor(b['final_bias']), atol=1e-4)


def test_defaults_add_no_new_keys(ci_env, f32, ci_cfg):
    out = _run(ci_env, ci_cfg, 'plain')
    assert set(out['curve']) == set(OLD_CURVE) and 'monitor' not in out
    row = json.loads((store.logs_dir() / 'plain.jsonl').read_text().splitlines()[0])
    assert 'mon' not in row and all('mon' not in l for l in row['layers']) and 'skipped' not in row


def test_monitor_logs_new_keys_only(ci_env, f32, ci_cfg):
    out = _run(ci_env, ci_cfg, 'mon', monitor=True, monitor_ranks=4, d_shared=16, capacity_factor=1.0)
    n = len(out['curve']['loss'])
    for key in monitoring.SUMMARY_KEYS:
        assert len(out['curve'][key]) == n, key
    assert set(out['curve']) - set(OLD_CURVE) == set(monitoring.SUMMARY_KEYS) | set(monitoring.GLOBAL_KEYS)
    assert all(v is not None for v in out['curve']['mon_mv_seq_p95'] + out['curve']['param_norm'] + out['curve']['mon_shared_ratio'])
    rows = [json.loads(l) for l in (store.logs_dir() / 'mon.jsonl').read_text().splitlines()]
    assert set(rows[0]['mon']) == set(monitoring.GLOBAL_KEYS) and 'mv_mb_mean' in rows[0]['layers'][0]['mon']
    probes = out['monitor']['probes']
    assert len(probes['tokens']) == len(probes['probe']) == len(out['evals']['val'])
    p = probes['probe'][-1]
    assert len(p['flip']) == 2 and len(p['uniform']['actual']) == 2 and len(p['uniform']['uniform']) == 2
    assert out['curve']['mon_cap_demand'][0] is not None                          # capacity is on: intended demand reported


def test_monitor_on_a_dense_run_is_a_no_op(ci_env, f32, ci_cfg):
    out = train.run(ci_cfg(name='dense-mon', ffn='dense', monitor=True), verbose=False)
    assert set(out['curve']) == set(OLD_CURVE) and 'monitor' not in out


def test_site_exporter_ignores_the_new_keys(ci_env, f32, ci_cfg):
    import sys
    sys.path.insert(0, str(store.ROOT / 'tools')) if hasattr(store, 'ROOT') else None
    from tools import export_site
    out = _run(ci_env, ci_cfg, 'exp', monitor=True)
    view = export_site.run_view(out)
    assert set(view['curve']) == set(OLD_CURVE) - {'lr', 'zero_tok'}              # exactly the keys the page already had
    assert not any(k.startswith('mon_') or k in monitoring.GLOBAL_KEYS or k == 'skipped' for k in view['curve'])


# ------------------------------------------------------------------ item 9: non-finite guard
@pytest.fixture
def inject_nan(monkeypatch):
    """make the gradient of the 3rd optimizer step non-finite (NaN in one expert weight's gradient)"""
    real = torch.nn.utils.clip_grad_norm_
    calls = {'n': 0}

    def fake(params, max_norm, *a, **k):
        params = list(params)
        calls['n'] += 1
        if calls['n'] == 3:
            next(p for p in params if p.grad is not None).grad.view(-1)[0] = float('nan')
        return real(params, max_norm, *a, **k)
    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', fake)
    steps = {'n': 0}
    orig = torch.optim.AdamW.step

    def counted(self, *a, **k):
        steps['n'] += 1
        return orig(self, *a, **k)
    monkeypatch.setattr(torch.optim.AdamW, 'step', counted)
    return steps


@pytest.mark.parametrize('mode,applied', [('skip', 19), ('zero', 20)])
def test_guard_stops_a_nonfinite_step(ci_env, f32, ci_cfg, inject_nan, mode, applied):
    out = _run(ci_env, ci_cfg, f'g-{mode}', nonfinite_guard=mode)
    assert inject_nan['n'] == applied                                             # 'skip' never calls the optimizer on the bad step
    assert sum(out['curve']['skipped']) == 1 and not out['diverged']
    assert out['final_val'] == out['final_val'] and out['final_val'] < 8          # finite and trained
    rows = [json.loads(l) for l in (store.logs_dir() / f'g-{mode}.jsonl').read_text().splitlines()]
    assert sum(r['skipped'] for r in rows) == 1


def test_without_the_guard_the_same_step_poisons_the_run(ci_env, f32, ci_cfg, inject_nan):
    out = _run(ci_env, ci_cfg, 'g-off')
    assert out['diverged'] or out['final_val'] != out['final_val']


@pytest.mark.parametrize('mode', ['skip', 'zero'])
def test_guard_does_not_change_a_healthy_run(ci_env, f32, ci_cfg, mode):
    a, b = _run(ci_env, ci_cfg, 'h-off'), _run(ci_env, ci_cfg, f'h-{mode}', nonfinite_guard=mode)
    assert_same_curve(a, b, 'loss')
    assert a['final_val'] == pytest.approx(b['final_val'], abs=1e-5)
    assert sum(b['curve']['skipped']) == 0


def test_bad_guard_mode_is_rejected(ci_env, f32, ci_cfg):
    with pytest.raises(ValueError, match='nonfinite_guard'):
        _run(ci_env, ci_cfg, 'bad', nonfinite_guard='maybe')


# ------------------------------------------------------------------ probes (items 6 and 13)
def _tiny_model(ci_cfg, **kw):
    cfg = train.full_cfg(ci_cfg(name='p', ffn='moe', n_experts=16, top_k=4, **kw))
    return train.build(cfg, torch.device('cpu'))


def test_router_flip_probe_reads_and_restores(ci_env, f32, ci_cfg):
    model = _tiny_model(ci_cfg, d_shared=16)
    x = torch.randint(0, 512, (4, 64))
    before = [p.clone() for p in model.parameters()]
    out = monitoring.router_flip_probe(model, x)
    assert len(out) == 2 and all(0 <= r['slot_flip'] <= r['token_flip'] <= 1 for r in out)
    assert all(m.c.router_fp32 for m in model.moes()) and model.training            # toggle restored
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert all(float(m.log_counts.sum()) == 0 for m in model.moes())                # the probe left no statistics behind


def test_flip_probe_skips_hash_layers(ci_env, f32, ci_cfg):
    model = _tiny_model(ci_cfg, router='hash', balance='none', seq_aux=0.0)
    assert monitoring.router_flip_probe(model, torch.randint(0, 512, (2, 64))) == [None, None]


def test_uniform_control_is_a_control_and_changes_nothing(ci_env, f32, ci_cfg):
    model = _tiny_model(ci_cfg)
    for m in model.moes():
        m.bias[:4] = 10.0                                                          # a collapsed router: every token picks experts 0-3
    x = torch.randint(0, 512, (4, 64))
    bias = [m.bias.clone() for m in model.moes()]
    rng = torch.get_rng_state()
    out = monitoring.uniform_control_probe(model, x)
    assert torch.equal(rng, torch.get_rng_state())                                  # random logits did not move the global RNG
    assert not any(m.c.force_even for m in model.moes()) and model.training
    assert all(torch.equal(m.bias, b) for m, b in zip(model.moes(), bias))          # the control zeroed the bias only while it ran
    assert len(out['actual']) == len(out['uniform']) == 2
    ref = out['reference']
    assert ref['max_q'] == 0.25 and out['floor_seq'] > out['floor_mb'] > 0
    for a, u in zip(out['actual'], out['uniform']):
        assert a['mv_mb'] == pytest.approx(3.0) and u['mv_mb'] < 0.5                 # collapsed onto 4 of 16 experts versus sampling noise
        assert 0 < u['q_max'] < 1 and u['q_ent'] <= ref['ent_q'] + 1e-9


def test_probes_only_run_with_the_flag_and_cover_dense_models(ci_env, f32, ci_cfg):
    dense = train.build(train.full_cfg(ci_cfg(name='d', ffn='dense')), torch.device('cpu'))
    assert monitoring.eval_probe(dense, None, torch.device('cpu')) is None


# ------------------------------------------------------------------ item 13 arms
def test_monitor_arms_registered_and_match_their_references():
    r = arms.runs()
    ref, even = r['mon-ref'], r['mon-forced-even']
    assert arms.waves()['monitor'] == ['mon-ref', 'mon-forced-even']
    from moelab.experiments import balance_runs
    base = balance_runs()['bal-bias-seq']
    assert {k: v for k, v in ref.items() if k not in ('name', 'save', 'monitor')} == \
        {k: v for k, v in base.items() if k not in ('name', 'save')}
    assert ref['monitor'] and even['monitor'] and even['force_even'] and not ref.get('force_even')
    sh = r['sh-forced-even']
    drop = ('name', 'save', 'seed')
    assert {k: v for k, v in even.items() if k not in drop + ('monitor',)} == {k: v for k, v in sh.items() if k not in drop}


# ------------------------------------------------------------------ review fixes
def test_monitor_on_with_force_even_trains_identically(ci_env, f32, ci_cfg):
    """force_even draws random logits in every forward; the eval probes must not move the global RNG (they run in fork_rng)."""
    kw = dict(balance='none', seq_aux=0.0, force_even=True)
    a = _run(ci_env, ci_cfg, 'fe-off', **kw)
    b = _run(ci_env, ci_cfg, 'fe-on', monitor=True, **kw)
    for key in OLD_CURVE:
        assert_same_curve(a, b, key)
    assert a['evals']['val'] == pytest.approx(b['evals']['val'], abs=1e-4)
    assert torch.allclose(torch.tensor(a['final_bias']), torch.tensor(b['final_bias']), atol=1e-4)
    assert a['final_val'] == pytest.approx(b['final_val'], abs=1e-5)


def test_flip_probe_keeps_rng_and_statistics_for_force_even_and_hash_layers(ci_env, f32, ci_cfg):
    for kw in (dict(force_even=True, balance='none', seq_aux=0.0), dict(router='hash', balance='none', seq_aux=0.0)):
        model = _tiny_model(ci_cfg, **kw)
        x = torch.randint(0, 512, (2, 64))
        rng = torch.get_rng_state()
        assert monitoring.router_flip_probe(model, x) == [None, None]
        assert torch.equal(rng, torch.get_rng_state()) and model.training
        assert all(float(m.log_counts.sum()) == 0 and float(m.step_counts.sum()) == 0 for m in model.moes())


def test_flip_probe_restores_train_mode_on_error(ci_env, f32, ci_cfg):
    model = _tiny_model(ci_cfg)
    with pytest.raises(Exception):
        monitoring.router_flip_probe(model, torch.randint(0, 512, (2, 64)) + 10_000)      # token ids outside the vocabulary
    assert model.training


def test_actual_snapshot_keeps_a_force_even_layers_own_setting(ci_env, f32, ci_cfg):
    model = _tiny_model(ci_cfg, force_even=True, balance='none', seq_aux=0.0)
    x = torch.randint(0, 512, (4, 64))
    seen = []
    for m in model.moes():
        m.register_forward_pre_hook(lambda mod, args: seen.append(mod.c.force_even))
    monitoring.routing_snapshot(model, x, force_even=False)
    assert seen == [True, True]                                                    # not switched to the untrained learned router
    assert all(m.c.force_even for m in model.moes())                               # and restored


def test_enable_monitor_rejects_ranks_that_do_not_divide_the_experts(ci_env, f32, ci_cfg):
    model = _tiny_model(ci_cfg)                                                    # 16 experts
    with pytest.raises(ValueError, match='monitor_ranks=3'):
        monitoring.enable_monitor(model, ranks=3)
    with pytest.raises(ValueError, match='monitor_nodes'):
        monitoring.enable_monitor(model, ranks=4, nodes=3)
    monitoring.enable_monitor(model, ranks=0)                                      # 0 = rank metrics off, allowed
    assert all(m.mon.ranks == 0 for m in model.moes())
    with pytest.raises(ValueError, match='monitor_ranks=3'):
        _run(ci_env, ci_cfg, 'badranks', monitor=True, monitor_ranks=3)


def test_guarded_step_is_left_out_of_the_window_mean(ci_env, f32, ci_cfg, inject_nan):
    out = _run(ci_env, ci_cfg, 'g-mean', nonfinite_guard='skip')
    assert all(v == v for v in out['curve']['loss'] + out['curve']['gnorm'])         # no nan leaked into the logged means


# ------------------------------------------------------------------ expert choice (no per-token top-k in training)
def test_expert_choice_layer_skips_token_choice_metrics(f64):
    m = layer(d_shared=8, router='expert_choice', balance='none', seq_aux=0.0, score='softmax')
    x = torch.randn(2, 16, 16)
    y = m(x)
    out = m.mon.read(m.read_stats()['counts'])
    for k in ('mv_mb_mean', 'mv_mb_p95', 'mv_mb_max', 'mv_seq_mean', 'mv_seq_p95', 'mv_seq_max',
              'q_max', 'q_ent', 'q_max1_max2', 'q_rms', 'topk_mass'):
        assert out[k] is None, k
    assert not any(k.startswith(('fan_', 'cap_')) for k in out)
    assert out['aux'] == pytest.approx(0.0) and out['shared_zero_den'] == 0 and out['shared_ratio'] > 0
    assert len(out['expert_norm']) == 8 and all(v > 0 for v in out['expert_norm'])   # every expert gets exactly c tokens
    assert sum(out['rank_load']) == 2 * 16 * 2 and out['rank_maxvio'] == 0.0           # c per expert: even by construction
    m2 = layer(d_shared=8, router='expert_choice', balance='none', seq_aux=0.0, score='softmax', mon=False)
    assert torch.equal(y, m2(x))                                                        # observing changes nothing


def test_expert_choice_run_trains_identically_with_monitor_and_probes_work(ci_env, f32, ci_cfg):
    kw = dict(router='expert_choice', balance='none', seq_aux=0.0, score='softmax', d_shared=16)
    a = _run(ci_env, ci_cfg, 'ec-off', **kw)
    b = _run(ci_env, ci_cfg, 'ec-on', monitor=True, **kw)
    for key in OLD_CURVE:
        assert_same_curve(a, b, key)
    assert all(v is None for v in b['curve']['mon_mv_seq_p95'] + b['curve']['mon_q_max'])      # skipped, not zero
    assert all(v is not None for v in b['curve']['mon_shared_ratio'] + b['curve']['mon_en_max_med'])
    p = b['monitor']['probes']['probe'][-1]
    assert len(p['flip']) == 2 and len(p['uniform']['actual']) == 2                              # eval is token choice: probes run
