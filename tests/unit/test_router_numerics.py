"""Router numerics options (issue #21): logit soft-capping, router-input RMS normalisation, gating-logit normalisation,
plus the pre-existing renormalisation / scale / bf16 switches.  CPU tests; hand-computable examples where the numbers matter.

This file tests the routing OPTIONS.  The fp32-versus-bf16 flip-rate probe for logging belongs to the monitoring PR (#23);
the flip tests below only show that the two precisions of ``MoE.route`` can disagree on a constructed example."""
import dataclasses
import inspect
import math

import pytest
import torch

from moelab import arms, experiments
from moelab.arms import router_numerics
from moelab.moe import MoE, MoECfg
from moelab.train import DEFAULTS, MOE_KEYS, model_cfg, full_cfg

D = torch.float64


def _m(E=8, k=2, C=16, dtype=D, **kw):
    torch.manual_seed(0)
    c = dict(n_experts=E, top_k=k, d_expert=8, router_init=0.5, seq_aux=0.0)
    c.update(kw)
    return MoE(C, MoECfg(**c), 2).to(dtype)


def _x(n=64, C=16, dtype=D, seed=1, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, C, generator=g, dtype=torch.float64) * scale).to(dtype)


# ------------------------------------------------------------------ defaults are bit-identical
def _old_route(m, xf):
    """independent copy of the routing code before this change (default selection rule: plain top-k of score + bias)"""
    c = m.c
    if c.router_fp32:
        with torch.autocast(xf.device.type, enabled=False):
            logits = torch.nn.functional.linear(xf.float() if xf.dtype != torch.float64 else xf,
                                                m.router.to(torch.float64 if xf.dtype == torch.float64 else torch.float32))
            scores = logits.softmax(-1) if c.score == 'softmax' else torch.sigmoid(logits)
    else:
        with torch.autocast(xf.device.type, enabled=False):
            lb = torch.nn.functional.linear(xf.bfloat16(), m.router.bfloat16())
            sb = lb.softmax(-1) if c.score == 'softmax' else torch.sigmoid(lb)
        logits, scores = lb.float(), sb.float()
    idx = (scores.detach() + m.bias.to(scores.dtype)).topk(c.top_k, dim=-1).indices
    w = scores.gather(1, idx)
    if c.norm_topk:
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
    return logits, scores, idx, w * c.route_scale


@pytest.mark.parametrize('kw', [
    {}, {'score': 'softmax'}, {'router_fp32': False}, {'router_fp32': False, 'score': 'softmax'},
    {'norm_topk': False, 'route_scale': 2.5}, {'top_k': 3, 'balance': 'aux'}])
@pytest.mark.parametrize('dtype', [torch.float32, D])
def test_new_options_off_is_bit_identical_to_old_routing(kw, dtype):
    m = _m(dtype=dtype, **kw)
    m.bias.data = (torch.randn(8, dtype=torch.float64) * 0.1).to(dtype)
    xf = _x(dtype=dtype)
    got = m.route(xf)
    ref = _old_route(m, xf)
    for a, b in zip(got, ref):
        assert torch.equal(a, b)
    # spelling the off values out changes nothing
    m2 = _m(dtype=dtype, router_softcap=0.0, router_in_norm=False, logit_norm=0.0, **kw)
    m2.load_state_dict(m.state_dict())
    for a, b in zip(m2.route(xf), ref):
        assert torch.equal(a, b)


def test_default_forward_and_gradients_are_unchanged():
    x = _x(12, dtype=D).view(2, 6, 16).requires_grad_()
    m = _m()
    m2 = _m(router_softcap=0.0, router_in_norm=False, logit_norm=0.0)
    m2.load_state_dict(m.state_dict())
    y, y2 = m(x), m2(x)
    assert torch.equal(y, y2)
    g = torch.randn_like(y)
    a = torch.autograd.grad((y * g).sum(), [x, m.router, m.w_gu])
    b = torch.autograd.grad((y2 * g).sum(), [x, m2.router, m2.w_gu])
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_new_fields_default_off_everywhere():
    c = MoECfg()
    assert (c.router_softcap, c.router_in_norm, c.logit_norm) == (0.0, False, 0.0)
    for k in ('router_softcap', 'router_in_norm', 'logit_norm'):
        assert k in MOE_KEYS and DEFAULTS[k] == getattr(c, k)        # train.model_cfg reads every MoECfg field from the run config
    assert dataclasses.replace(model_cfg(full_cfg({})).moe, backend=c.backend) == c    # train's default backend is bmm, the layer's is loop


def test_route_helpers_add_no_host_sync():
    src = inspect.getsource(MoE._shape_logits) + inspect.getsource(MoE._router_input)
    for bad in ('.item(', '.tolist(', '.cpu(', 'float(', 'int(', 'bool(', 'numpy'):
        assert bad not in src


# ------------------------------------------------------------------ soft-capping
def test_softcap_worked_example():
    """cap 30: logits 5, 30, 100 -> 4.954, 22.848, 29.924 (the docs example)"""
    m = _m(router_softcap=30.0)
    out = m._shape_logits(torch.tensor([5.0, 30.0, 100.0], dtype=D))
    assert torch.allclose(out, torch.tensor([4.9542, 22.8482, 29.9242], dtype=D), atol=5e-4)


@pytest.mark.parametrize('cap', [0.5, 3.0, 30.0])
def test_softcap_bounds_logits_for_any_input(cap):
    m = _m(router_softcap=cap)
    for scale in (1e-3, 1.0, 50.0, 1e4):
        l = _x(40, 8, scale=scale)
        o = m._shape_logits(l)
        assert bool((o.abs() <= cap).all()) and torch.isfinite(o).all()
    # in float32 the bound is non-strict at saturation but never exceeded
    o32 = m._shape_logits(torch.tensor([-1e9, -50.0, 0.0, 50.0, 1e9]) * 10)
    assert bool((o32.abs() <= cap).all())


def test_softcap_is_odd_monotone_and_near_identity_for_small_logits():
    m = _m(router_softcap=30.0)
    l = torch.linspace(-200, 200, 401, dtype=D)
    o = m._shape_logits(l)
    assert torch.allclose(o, -o.flip(0)) and bool((o[1:] >= o[:-1]).all())
    small = torch.linspace(-0.3, 0.3, 13, dtype=D)
    assert torch.allclose(m._shape_logits(small), small, atol=1e-4)


def test_softcap_gradient_matches_closed_form_and_flows_to_router():
    cap = 3.0
    m = _m(router_softcap=cap)
    l = torch.tensor([-7.0, -1.0, 0.0, 2.0, 9.0], dtype=D, requires_grad=True)
    g, = torch.autograd.grad(m._shape_logits(l).sum(), l)
    assert torch.allclose(g, 1 - torch.tanh(l.detach() / cap) ** 2)
    x = _x(10)
    m.router.grad = None
    out = m.route(x)
    out[3].sum().backward()
    assert m.router.grad is not None and float(m.router.grad.abs().sum()) > 0


def test_softcap_leaves_routing_order_alone_and_bounds_route_logits():
    plain, capped = _m(), _m(router_softcap=2.0)
    capped.load_state_dict(plain.state_dict())
    x = _x(80, scale=3.0)
    lp, _, ip, _ = plain.route(x)
    lc, _, ic, _ = capped.route(x)
    assert float(lp.detach().abs().max()) > 2.0 and float(lc.detach().abs().max()) < 2.0
    assert torch.equal(ip, ic)                                      # tanh is monotone: same top-k when there is no bias or tie


def test_softcap_applies_in_the_bf16_router_too():
    m = _m(dtype=torch.float32, router_fp32=False, router_softcap=1.5)
    l, s, _, _ = m.route(_x(30, dtype=torch.float32, scale=20.0))
    assert float(l.detach().abs().max()) <= 1.5 and torch.isfinite(s).all()


# ------------------------------------------------------------------ renormalisation and the routed scale
@pytest.mark.parametrize('score', ['softmax', 'sigmoid'])
@pytest.mark.parametrize('scale', [1.0, 2.5, 8 ** 0.5])
def test_renormalised_weights_sum_to_route_scale(score, scale):
    m = _m(score=score, top_k=3, route_scale=scale)
    w = m.route(_x(50))[3]
    assert torch.allclose(w.sum(-1), torch.full((50,), scale, dtype=D))


@pytest.mark.parametrize('score', ['softmax', 'sigmoid'])
def test_unnormalised_weights_are_the_raw_scores(score):
    m = _m(score=score, top_k=3, norm_topk=False, route_scale=2.0)
    _, sc, idx, w = m.route(_x(50))
    assert torch.allclose(w, 2.0 * sc.gather(1, idx))
    if score == 'softmax':                                          # kept mass is < 1, so the layer output shrinks with it
        assert bool((w.sum(-1) < 2.0).all())


def test_norm_topk_and_route_scale_only_rescale_the_same_experts():
    a, b = _m(norm_topk=True), _m(norm_topk=False, route_scale=0.7)
    b.load_state_dict(a.state_dict())
    x = _x(50)
    _, sc, ia, wa = a.route(x)
    _, _, ib, wb = b.route(x)
    assert torch.equal(ia, ib)
    ratio = wb / wa
    assert torch.allclose(ratio, ratio[:, :1].expand_as(ratio))      # one factor per token: the kept score mass times 0.7
    assert torch.allclose(ratio[:, 0], 0.7 * sc.gather(1, ia).sum(-1))


def test_equal_logits_give_equal_weights_and_hand_computed_scale_rms():
    """all logits equal: k weights of scale/k each; mixture RMS sqrt(sum w^2) = scale/sqrt(k), so scale sqrt(k) restores unit"""
    k = 4
    m = _m(E=8, k=k, router_init=0.0, route_scale=math.sqrt(k))
    w = m.route(_x(5))[3]
    assert torch.allclose(w, torch.full_like(w, math.sqrt(k) / k))
    assert torch.allclose(w.pow(2).sum(-1).sqrt(), torch.ones(5, dtype=D))


def test_top1_unnormalised_softmax_keeps_router_gradient_normalised_does_not():
    for norm, zero in ((True, True), (False, False)):
        m = _m(E=4, k=1, score='softmax', norm_topk=norm)
        m(_x(12).view(1, 12, 16)).pow(2).sum().backward()
        assert (float(m.router.grad.abs().max()) < 1e-15) == zero


# ------------------------------------------------------------------ router input normalisation
def test_input_norm_makes_routing_invariant_to_the_scale_of_x_and_off_is_not():
    on, off = _m(router_in_norm=True), _m()
    off.load_state_dict(on.state_dict())
    x = _x(60)
    for scale in (0.5, 7.0, 300.0):                                  # the eps (1e-6) only matters for tiny inputs
        l1, _, i1, w1 = on.route(x)
        l2, _, i2, w2 = on.route(x * scale)
        assert torch.allclose(l1, l2, atol=1e-5) and torch.equal(i1, i2) and torch.allclose(w1, w2, atol=1e-5)
    assert not torch.allclose(off.route(x)[0], off.route(x * 7.0)[0])


def test_input_norm_hand_example():
    """x = [3, 4]: rms = sqrt((9+16)/2) = 3.5355, so the router sees [0.8485, 1.1314]"""
    m = _m(E=2, k=1, C=2, router_in_norm=True)
    m.router.data = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=D)
    logits = m.route(torch.tensor([[3.0, 4.0]], dtype=D))[0]
    assert torch.allclose(logits, torch.tensor([[0.848528, 1.131371]], dtype=D), atol=1e-5)


def test_input_norm_changes_only_what_the_router_sees():
    """the experts still get x itself: the dispatch of a layer with input norm equals the reference built from route()'s own output"""
    from tests.test_moe import reference_moe
    m = _m(router_in_norm=True)
    x = _x(12).view(2, 6, 16)
    assert torch.allclose(m(x), reference_moe(m, x), atol=1e-12)


def test_input_norm_gradient_reaches_x_and_router():
    m = _m(router_in_norm=True)
    x = _x(12).view(2, 6, 16).requires_grad_()
    m(x).pow(2).sum().backward()
    assert float(x.grad.abs().sum()) > 0 and float(m.router.grad.abs().sum()) > 0


# ------------------------------------------------------------------ gating-logit normalisation
@pytest.mark.parametrize('lam', [0.5, 1.0, 3.0])
def test_logit_norm_standardises_logits_over_experts(lam):
    m = _m(E=16, k=4, logit_norm=lam)
    logits = m.route(_x(40))[0]
    assert torch.allclose(logits.mean(-1), torch.zeros(40, dtype=D), atol=1e-9)
    assert torch.allclose(logits.std(-1, unbiased=False), torch.full((40,), lam, dtype=D), atol=1e-6)


def test_logit_norm_hand_example():
    """logits [1, 2, 3]: mean 2, population std sqrt(2/3) = 0.81650 -> [-1.2247, 0, 1.2247]"""
    m = _m(E=3, k=1, C=3, logit_norm=1.0)
    m.router.data = torch.eye(3, dtype=D)
    out = m.route(torch.tensor([[1.0, 2.0, 3.0]], dtype=D))[0]
    assert torch.allclose(out, torch.tensor([[-1.224745, 0.0, 1.224745]], dtype=D), atol=1e-5)


def test_logit_norm_is_invariant_to_scale_and_shift_of_the_raw_logits_and_keeps_the_ranking():
    m, ref = _m(logit_norm=1.0), _m()
    ref.load_state_dict(m.state_dict())
    x = _x(50)
    li, ii = ref.route(x)[0], ref.route(x)[2]
    a, b = m._shape_logits(li), m._shape_logits(4.0 * li + 9.0)
    assert torch.allclose(a, b, atol=1e-8)
    assert torch.equal(m.route(x)[2], ii)                           # no bias: a positive affine map of the logits cannot reorder them


def test_logit_norm_with_equal_logits_is_finite():
    m = _m(E=4, k=2, router_init=0.0, logit_norm=1.0)               # std = 0 -> must not divide by zero
    l, s, idx, w = m.route(_x(4))
    assert torch.isfinite(l).all() and torch.isfinite(s).all() and torch.isfinite(w).all()


def test_options_compose_in_the_documented_order():
    """input norm -> router matmul -> logit norm -> soft cap -> score"""
    m = _m(router_in_norm=True, logit_norm=2.0, router_softcap=1.0)
    x = _x(30)
    xr = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    l = xr @ m.router.t()
    l = 2.0 * (l - l.mean(-1, keepdim=True)) / torch.sqrt(l.var(-1, unbiased=False, keepdim=True) + 1e-6)
    ref = torch.tanh(l / 1.0) * 1.0
    assert torch.allclose(m.route(x)[0], ref, atol=1e-6)


# ------------------------------------------------------------------ bf16 versus fp32 routing flips (constructed example)
def _two_close_rows(dtype):
    """expert 1's router row is expert 0's plus 1e-4 in every column: the logit gap is 1e-4 * sum(x), so its sign depends on
    the token (about half favour each expert) and its size is far below the bf16 grid near |logit| ~ 1-8"""
    torch.manual_seed(0)
    m = MoE(8, MoECfg(n_experts=2, top_k=1, d_expert=4, router_init=0.0, balance='none', seq_aux=0.0,
                      score='softmax'), 1).to(dtype)
    u = torch.randn(8, dtype=torch.float64)
    m.router.data = torch.stack([u, u + 1e-4]).to(dtype)
    return m


def test_bf16_router_flips_near_ties_that_fp32_resolves():
    m = _two_close_rows(torch.float32)
    x = torch.randn(400, 8, generator=torch.Generator().manual_seed(3))
    ref = _two_close_rows(torch.float64)
    ref.router.data = m.router.data.double()
    truth = ref.route(x.double())[2]                                    # float64 ground truth
    assert 0.3 < float((truth == 1).float().mean()) < 0.7              # the constructed gap favours either expert
    m.c.router_fp32 = True
    fp32 = m.route(x)[2]
    m.c.router_fp32 = False
    bf16 = m.route(x)[2]
    flips_fp32 = float((fp32 != truth).float().mean())
    flips_bf16 = float((bf16 != truth).float().mean())
    assert flips_fp32 < 0.01
    assert flips_bf16 > 0.3                                              # bf16 rounds the two logits together, so the winner no longer follows the gap


def test_bf16_grid_ties_two_close_logits():
    """3.1415 and 3.1416 are one bf16 value (spacing 0.0156 near 3.14), as in the router-numerics page"""
    a = torch.tensor([3.1415, 3.1416])
    assert a[0] != a[1] and a.bfloat16()[0] == a.bfloat16()[1]


def test_softcap_does_not_remove_the_bf16_rounding():
    """capping is monotone but not a fix for precision: the bf16 router still ties the two close logits"""
    m = _two_close_rows(torch.float32)
    m.c.router_softcap = 30.0
    m.c.router_fp32 = False
    l = m.route(torch.rand(50, 8) * 3 + 0.5)[0]
    assert float((l[:, 0] == l[:, 1]).float().mean()) > 0.2


# ------------------------------------------------------------------ validation and composition
@pytest.mark.parametrize('kw,match', [
    ({'router_softcap': -1.0}, 'router_softcap'), ({'logit_norm': -0.5}, 'logit_norm'),
    ({'router': 'hash', 'router_softcap': 5.0}, 'hash'), ({'router': 'hash', 'router_in_norm': True}, 'hash'),
    ({'router': 'hash', 'logit_norm': 1.0}, 'hash')])
def test_bad_combinations_fail_loudly(kw, match):
    with pytest.raises(ValueError, match=match):
        _m(**kw)


@pytest.mark.parametrize('kw', [{'balance': 'bias'}, {'balance': 'quantile'}, {'balance': 'aux', 'score': 'softmax'},
                                {'router': 'sinkhorn', 'balance': 'none'}, {'n_group': 4, 'topk_group': 2}, {'capacity_factor': 1.0}])
def test_options_work_inside_every_balancer_and_dispatch_path(kw):
    m = _m(router_softcap=3.0, router_in_norm=True, logit_norm=1.0, **kw)
    m.train()
    x = _x(12).view(2, 6, 16).requires_grad_()
    y = m(x)
    (y.pow(2).sum() + m.aux).backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()


def test_force_even_control_ignores_the_shaping_options():
    a, b = _m(force_even=True), _m(force_even=True, router_softcap=1.0, router_in_norm=True, logit_norm=2.0)
    torch.manual_seed(5)
    la = a.route(_x(8))[0]
    torch.manual_seed(5)
    lb = b.route(_x(8))[0]
    assert torch.equal(la, lb)


# ------------------------------------------------------------------ arms
def test_arm_set_matches_the_issue_and_is_registered():
    r = router_numerics.runs()
    assert len(r) == 16 and len({v['name'] for v in r.values()}) == 16
    assert {n for n in r if n.endswith('-s1')} == {f'{n}-s1' for n in r if not n.endswith('-s1')}
    assert set(router_numerics.waves()['router-numerics']) == set(r)
    assert set(r) <= set(experiments.all_runs()) and set(r) <= set(arms.runs())
    assert 'router-numerics' in arms.waves()


def test_arms_differ_from_the_baseline_recipe_in_exactly_the_named_option():
    base = experiments.balance_runs()['bal-bias']
    expect = {
        'rn-nonorm': {'norm_topk': False},
        'rn-scale-0p5': {'route_scale': 0.5}, 'rn-scale-2p83': {'route_scale': 2.83}, 'rn-scale-8': {'route_scale': 8.0},
        'rn-softcap-3': {'router_softcap': 3.0}, 'rn-innorm': {'router_in_norm': True},
        'rn-lognorm': {'logit_norm': 1.0}, 'rn-bf16': {'router_fp32': False}}
    r = router_numerics.runs()
    for n, diff in expect.items():
        for seed, suffix in ((0, ''), (1, '-s1')):
            c = r[n + suffix]
            got = {k: v for k, v in c.items() if k not in ('name', 'save') and base.get(k, DEFAULTS.get(k)) != v}
            want = dict(diff, **({'seed': 1} if seed else {}))
            assert got == want, (n + suffix, got)
            assert c['name'] == n + suffix and c['save'] == ''
    assert set(expect) == {n for n in r if not n.endswith('-s1')}


def test_arm_configs_build_a_model_and_baselines_exist():
    for n, c in router_numerics.runs().items():
        model_cfg(full_cfg(c))
    assert {'bal-bias', 'bal-bias-s1'} <= set(experiments.balance_runs())
    assert experiments.balance_runs()['bal-bias-s1']['seed'] == 1


def test_serving_route_refuses_options_it_does_not_implement():
    from moelab.serving_study import serve_route
    xf = _x(6)
    serve_route(_m(), xf)                                           # defaults: fine
    for kw in ({'router_softcap': 3.0}, {'logit_norm': 1.0}, {'router_in_norm': True}):
        with pytest.raises(AssertionError, match='router-numerics'):
            serve_route(_m(**kw), xf)


def test_tiny_model_trains_a_few_steps_with_every_option_on():
    from moelab.model import GPT, ModelCfg
    torch.manual_seed(0)
    moe = MoECfg(n_experts=8, top_k=2, d_expert=8, balance='bias', seq_aux=1e-4, router_init=0.02, route_scale=2.0,
                 router_softcap=3.0, router_in_norm=True, logit_norm=1.0)
    model = GPT(ModelCfg(vocab=50, n_layer=2, width=16, n_head=2, ffn='moe', d_ff=32, moe=moe)).to(D)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids = torch.randint(0, 50, (4, 17))
    losses = []
    for _ in range(25):
        out = model(ids[:, :-1], ids[:, 1:])
        loss = out[1] if isinstance(out, tuple) else out
        opt.zero_grad()
        loss.backward()
        opt.step()
        for b in model.moes():
            b.update_bias()
        losses.append(float(loss))
    assert all(math.isfinite(v) for v in losses) and losses[-1] < losses[0] - 0.2
