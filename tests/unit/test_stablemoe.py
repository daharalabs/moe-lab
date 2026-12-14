"""StableMoE freeze (stage 2) and the routing-fluctuation metric.  CPU; float64 where exact."""
import numpy as np
import pytest
import torch

from moelab import stablemoe, train
from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg

TOL = 1e-3        # CPU thread noise on whole-run float curves is ~1e-4; the runs below also pin one thread
TOL_W = 1e-6      # weights of two single-thread runs of the same steps


@pytest.fixture(autouse=True)
def one_thread():
    """CPU runs are bit-reproducible only with one intra-op thread (threaded reductions reorder float sums)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def layer(**kw):
    c = dict(n_experts=8, top_k=2, d_expert=8, router_init=0.02, balance='bias', seq_aux=0.0, bias_gamma=1e-2)
    c.update(kw)
    torch.manual_seed(0)
    return MoE(16, MoECfg(**c), 1).double()


def step(m, opt, x):
    opt.zero_grad(set_to_none=True)
    m.train()
    (m(x) ** 2).sum().backward()
    opt.step()
    m.update_bias()


# ------------------------------------------------------------------ fluctuation metric (hand-computable)
A = np.array([[0, 1], [2, 3], [4, 5]])
B = np.array([[1, 0], [2, 6], [7, 8]])


def test_set_fluctuation_by_hand():
    # token 0: {0,1} vs {1,0} same set; token 1: {2,3} vs {2,6} differs; token 2: {4,5} vs {7,8} differs  -> 2/3
    assert stablemoe.routing_fluctuation(A, B) == pytest.approx(2 / 3)


def test_slot_fluctuation_by_hand():
    # lost fraction of the k experts: token 0: 0, token 1: 1 of 2 = 0.5, token 2: 2 of 2 = 1  -> mean 0.5
    assert stablemoe.routing_fluctuation(A, B, mode='slot') == pytest.approx(0.5)


def test_fluctuation_identity_and_disjoint_and_order_free():
    assert stablemoe.routing_fluctuation(A, A) == 0.0
    assert stablemoe.routing_fluctuation(A, A[:, ::-1]) == 0.0                 # order inside the top-k is irrelevant
    assert stablemoe.routing_fluctuation(A, A + 100) == 1.0
    assert stablemoe.routing_fluctuation(A, A + 100, mode='slot') == 1.0


def test_fluctuation_per_layer_and_symmetry():
    a = np.stack([A, A])
    b = np.stack([A, B])                                                         # layer 0 unchanged, layer 1 as above
    np.testing.assert_allclose(stablemoe.routing_fluctuation(a, b), [0.0, 2 / 3])
    assert stablemoe.routing_fluctuation(A, B) == stablemoe.routing_fluctuation(B, A)


def test_fluctuation_rejects_bad_shapes_and_mode():
    with pytest.raises(ValueError, match='shape'):
        stablemoe.routing_fluctuation(A, B[:2])
    with pytest.raises(ValueError, match='mode'):
        stablemoe.routing_fluctuation(A, B, mode='x')


def test_churn_series_consecutive_pairs():
    stack = np.stack([np.stack([A, A]), np.stack([A, B]), np.stack([A, B])])    # [T=3, L=2, N=3, k=2]
    out = stablemoe.churn_series(stack)
    assert out.shape == (2, 2)                                                   # T-1 pairs x L layers
    np.testing.assert_allclose(out, [[0.0, 2 / 3], [0.0, 0.0]])
    assert stablemoe.churn_series(stack[:1]).shape == (0, 2)


def test_churn_from_trace_reads_the_npz(tmp_path):
    stack = np.stack([np.stack([A, A]), np.stack([A, B]), np.stack([A, B])])
    np.savez(tmp_path / 't.npz', tokens=np.array([0, 10, 20]), idx=stack)
    toks, ch = stablemoe.churn_from_trace(tmp_path / 't.npz')
    assert toks.tolist() == [10, 20]
    np.testing.assert_allclose(ch, [[0.0, 2 / 3], [0.0, 0.0]])


def test_freeze_step_rounds_up_and_zero_means_off():
    assert stablemoe.freeze_step(0, 256) is None
    assert stablemoe.freeze_step(512, 256) == 2
    assert stablemoe.freeze_step(513, 256) == 3
    assert stablemoe.freeze_step(1, 256) == 1


# ------------------------------------------------------------------ the freeze
def test_frozen_router_gets_no_gradient_and_never_moves():
    m = layer()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    x = torch.randn(2, 6, 16, dtype=torch.float64)
    step(m, opt, x)
    assert float((m.router.detach() - 0).abs().max()) > 0
    r0, e0 = m.router.detach().clone(), m.w_gu.detach().clone()
    m.freeze_routing()
    for _ in range(5):
        step(m, opt, x)
        assert m.router.grad is None
    assert torch.equal(m.router.detach(), r0)                                    # not even weight decay touched it
    assert not torch.equal(m.w_gu.detach(), e0)                                  # the experts keep learning
    assert not m.router.requires_grad and m.router_frozen


def test_unfrozen_router_does_move():
    m = layer()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randn(2, 6, 16, dtype=torch.float64)
    r0 = m.router.detach().clone()
    for _ in range(3):
        step(m, opt, x)
    assert not torch.equal(m.router.detach(), r0)


def test_selection_bias_frozen_with_the_router_by_default_and_optionally_not():
    x = torch.randn(2, 12, 16, dtype=torch.float64)
    for freeze_bias in (True, False):
        m = layer()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        step(m, opt, x)
        m.freeze_routing(freeze_bias=freeze_bias)
        b0 = m.bias.clone()
        for _ in range(4):
            step(m, opt, x)
        assert torch.equal(m.bias, b0) == freeze_bias
        assert float(m.step_counts.sum()) == 0                                    # counters still reset


@pytest.mark.parametrize('balance', ['quantile', 'quantile_oracle'])
def test_quantile_thresholds_frozen(balance):
    m = layer(balance=balance, score='softmax')
    x = torch.randn(2, 12, 16, dtype=torch.float64)
    m.train()
    m(x)
    m.freeze_routing()
    b0 = m.bias.clone()
    for _ in range(3):
        m(torch.randn(2, 12, 16, dtype=torch.float64))
    assert torch.equal(m.bias, b0)


def test_frozen_routing_is_a_pure_function_of_input():
    m = layer()
    m.freeze_routing()
    x = torch.randn(40, 16, dtype=torch.float64)
    m.eval()
    assert torch.equal(m.route(x)[2], m.route(x)[2])


def test_freeze_routers_counts_layers_and_dense_is_zero():
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8)
    m = GPT(ModelCfg(vocab=97, n_layer=3, width=32, n_head=4, ffn='moe', moe_layers=(0, 2), d_ff=64, moe=mc))
    assert stablemoe.freeze_routers(m) == 2
    assert all(l.router_frozen and not l.router.requires_grad for l in m.moes())
    d = GPT(ModelCfg(vocab=97, n_layer=2, width=32, n_head=4, ffn='dense', d_ff=64))
    assert stablemoe.freeze_routers(d) == 0


# ------------------------------------------------------------------ inside the training loop (tiny CPU run)
def _run(ci_cfg, name, **kw):
    cfg = ci_cfg(name=name, save=name, ffn='moe', n_experts=16, top_k=4, **kw)
    return train.run(cfg, verbose=False)


def _routers(name):
    model, _ = train.load_ckpt(name, torch.device('cpu'))
    return [m.router.detach().clone() for m in model.moes()], model


@pytest.mark.integration
@pytest.mark.parametrize('balance', ['bias', 'none'])
def test_router_stops_at_the_switch_step_in_a_real_run(ci_env, f32, ci_cfg, balance):
    tok_step = 4 * 64
    sw = 8
    short = _run(ci_cfg, f'short-{balance}', tokens=sw * tok_step, balance=balance)
    frozen = _run(ci_cfg, f'frozen-{balance}', router_freeze_tokens=sw * tok_step, balance=balance)
    free = _run(ci_cfg, f'free-{balance}', balance=balance)
    assert frozen['steps'] == 20 and short['steps'] == sw
    rs, ms = _routers(f'short-{balance}')
    rf, mf = _routers(f'frozen-{balance}')
    rn, mn = _routers(f'free-{balance}')
    for a, b, c in zip(rs, rf, rn):
        torch.testing.assert_close(a, b, atol=TOL_W, rtol=0)                     # frozen run == the router after 8 updates
        assert float((a - c).abs().max()) > 100 * TOL_W                          # the unfrozen run kept moving it
    if balance == 'bias':
        assert abs(np.array(frozen['final_bias']) - np.array(short['final_bias'])).max() <= TOL_W
        assert abs(np.array(frozen['final_bias']) - np.array(free['final_bias'])).max() > 100 * TOL_W
    assert not torch.equal(mf.moes()[0].w_gu, ms.moes()[0].w_gu)                 # experts trained on after the switch
    assert all(l.router.requires_grad and not l.router_frozen for l in mf.moes())   # the frozen state is not checkpointed
    assert not frozen['diverged']


@pytest.mark.integration
def test_default_is_off_and_run_is_unchanged(ci_env, f32, ci_cfg):
    base = _run(ci_cfg, 'base')
    explicit = _run(ci_cfg, 'explicit', router_freeze_tokens=0, router_freeze_bias=True, track_churn=False)
    assert explicit['final_val'] == pytest.approx(base['final_val'], abs=TOL) and explicit['curve']['loss'] == pytest.approx(base['curve']['loss'], abs=TOL)
    assert 'churn' not in base['evals']
    ra, _ = _routers('base')
    rb, _ = _routers('explicit')
    for a, b in zip(ra, rb):
        torch.testing.assert_close(a, b, atol=TOL_W, rtol=0)


@pytest.mark.integration
def test_track_churn_logs_between_evals_and_is_numerically_inert(ci_env, f32, ci_cfg):
    base = _run(ci_cfg, 'nochurn', eval_every=1280)
    out = _run(ci_cfg, 'churn', eval_every=1280, track_churn=True)
    assert out['final_val'] == pytest.approx(base['final_val'], abs=TOL) and out['curve']['loss'] == pytest.approx(base['curve']['loss'], abs=TOL)
    ch = out['evals']['churn']
    assert len(ch) == len(out['evals']['val']) and ch[0] is not None     # the first entry compares with the probe at the start
    assert all(len(r) == 2 and all(0.0 <= v <= 1.0 for v in r) for r in ch)       # 2 MoE layers
    assert 'churn' not in base['evals'] and 'churn_slot' not in base['evals']
    cs = out['evals']['churn_slot']
    assert len(cs) == len(ch) and all(len(r) == 2 and all(a <= b + 1e-9 for a, b in zip(r, q)) for r, q in zip(cs, ch))   # slot <= set


def test_freeze_at_or_after_the_last_step_is_rejected(ci_cfg):
    tok_step, steps = 4 * 64, 20
    ok = train.full_cfg(ci_cfg(name='x', ffn='moe', router_freeze_tokens=(steps - 1) * tok_step))
    train.check_cfg(ok)                                                              # last step still trains with a frozen router
    for tokens in (steps * tok_step, steps * tok_step + 1, 10 * steps * tok_step):
        bad = train.full_cfg(ci_cfg(name='x', ffn='moe', router_freeze_tokens=tokens))
        with pytest.raises(ValueError, match='never happen'):
            train.check_cfg(bad)


@pytest.mark.integration
def test_freeze_with_hash_or_dense_is_rejected(ci_env, f32, ci_cfg):
    with pytest.raises(ValueError, match='router_freeze_tokens'):
        train.run(ci_cfg(name='x1', ffn='moe', router='hash', hash_vocab=512, n_experts=16, top_k=4,
                         router_freeze_tokens=512), verbose=False)
    with pytest.raises(ValueError, match='router_freeze_tokens'):
        train.run(ci_cfg(name='x2', ffn='dense', router_freeze_tokens=512), verbose=False)


def test_arms_registered(monkeypatch):
    from moelab import arms, experiments
    r = experiments.all_runs()
    w = arms.waves()
    assert set(w['stablemoe']) <= set(r)
    ctl = r['stable-ctl']
    assert ctl['track_churn'] and ctl.get('router_freeze_tokens', 0) == 0
    frozen = [r[n] for n in w['stablemoe'] if r[n].get('router_freeze_tokens', 0) > 0]
    assert frozen and all(f['track_churn'] and f['balance'] == ctl['balance'] and f.get('seed', 0) in (0, 1) for f in frozen)
