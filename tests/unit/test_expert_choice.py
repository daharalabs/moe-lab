"""Expert-choice routing (issue #11): each expert takes its top-c tokens in training; evaluation is token-choice top-k.

float64 CPU; every worked example is hand-computable (see docs/learn/expert-choice.md)."""
import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings, strategies as st

from moelab import ec_study
from moelab.model import GPT, ModelCfg
from moelab.moe import (MoE, MoECfg, SENTINEL, assignments_to_padded, ec_capacity, expert_choice_select)
from tests.helpers import assert_causal

torch.set_default_dtype(torch.float64)

# the guide's worked example: 6 tokens, 3 experts, k = 2 -> c = 4
GUIDE = torch.tensor([[.9, .05, .05], [.8, .1, .1], [.7, .2, .1], [.6, .3, .1], [.2, .5, .3], [.1, .2, .7]])


def layer(E=8, k=2, C=16, seed=0, **kw):
    torch.manual_seed(seed)
    kw = dict(dict(router='expert_choice', balance='none', seq_aux=0.0, score='softmax', ec_capacity=1.0), **kw)
    return MoE(C, MoECfg(n_experts=E, top_k=k, d_expert=8, router_init=0.5, **kw), 1)


# ---------------------------------------------------------------- capacity and selection (hand-computable)
def test_capacity_formula():
    assert ec_capacity(6, 3, 2, 1.0) == 4                 # N k / E
    assert ec_capacity(4, 2, 1, 0.5) == 1
    assert ec_capacity(6, 3, 2, 2.0) == 6                 # clamped to N
    assert ec_capacity(10, 4, 1, 1.0) == 3                # 2.5 rounds up
    assert ec_capacity(2, 8, 1, 1.0) == 1                 # never below 1


def test_guide_worked_example_with_tie_rule():
    tok = expert_choice_select(GUIDE, 4)
    assert tok.tolist() == [[0, 1, 2, 3], [4, 3, 2, 5], [5, 4, 1, 2]]       # ties go to the lower token index
    e = torch.arange(3).repeat_interleave(4)
    per_tok = torch.bincount(tok.reshape(-1), minlength=6)
    assert per_tok.tolist() == [1, 2, 3, 2, 2, 2]
    assert torch.bincount(e, minlength=3).tolist() == [4, 4, 4]


def test_tokens_can_get_zero_experts():
    # 4 tokens, 2 experts, k=1, capacity factor 0.5 -> c = 1: expert 0 takes token 1, expert 1 takes token 3
    S = torch.tensor([[.5, .5], [.9, .1], [.8, .2], [.1, .9]])
    c = ec_capacity(4, 2, 1, 0.5)
    tok = expert_choice_select(S, c)
    assert tok.tolist() == [[1], [3]]
    assert torch.bincount(tok.reshape(-1), minlength=4).tolist() == [0, 1, 0, 1]      # tokens 0 and 2 get nothing


def test_stable_tie_break_is_deterministic():
    S = torch.full((7, 3), 0.25)
    assert expert_choice_select(S, 3).tolist() == [[0, 1, 2]] * 3


def test_padded_assignments_use_the_sentinel():
    tok = expert_choice_select(GUIDE, 4)
    e = torch.arange(3).repeat_interleave(4)
    w = GUIDE[tok.reshape(-1), e]
    idx, wp = assignments_to_padded(tok.reshape(-1), e, w, 6, 3)
    assert idx.tolist() == [[0, SENTINEL, SENTINEL], [0, 2, SENTINEL], [0, 1, 2], [0, 1, SENTINEL],
                            [1, 2, SENTINEL], [1, 2, SENTINEL]]
    assert wp[0].tolist() == [.9, 0, 0] and wp[2].tolist() == [.7, .2, .1]
    assert SENTINEL == 255


@settings(deadline=None, max_examples=40)
@given(N=st.integers(4, 48), E=st.sampled_from([2, 3, 4, 8]), k=st.integers(1, 2), cf=st.sampled_from([0.5, 1.0, 2.0]),
       seed=st.integers(0, 1000))
def test_every_expert_gets_exactly_c_distinct_tokens(N, E, k, cf, seed):
    g = torch.Generator().manual_seed(seed)
    S = (torch.randn(N, E, generator=g)).softmax(-1)
    c = ec_capacity(N, E, k, cf)
    tok = expert_choice_select(S, c)
    assert tok.shape == (E, c)
    for e in range(E):
        assert len(set(tok[e].tolist())) == c
        # they really are the top-c of that expert's column
        assert torch.allclose(S[tok[e], e].sort(descending=True).values, S[:, e].sort(descending=True).values[:c])


# ---------------------------------------------------------------- the layer: balance by construction, no host syncs
def test_load_is_perfectly_balanced_by_construction():
    m = layer(E=8, k=2).train()
    x = torch.randn(4, 16, 16) * 3
    m(x)
    st_ = m.read_stats()
    assert st_['counts'] == [16] * 8                    # N k / E = 64 * 2 / 8
    assert st_['maxvio'] == 0.0 and st_['dead'] == 0
    assert st_['dropped'] == 0.0


def test_stats_report_tokens_with_zero_experts():
    m = layer(E=4, k=1, ec_capacity=0.5).train()        # c = N/8: at most N/2 of N tokens can be served
    x = torch.randn(2, 16, 16)
    m(x)
    z = m.read_stats()['zero_tok']
    assert 0.5 <= z < 1.0
    with torch.no_grad():
        _, _, idx, _ = m.route(x.reshape(-1, 16))
    assert z == pytest.approx(float((idx == SENTINEL).all(-1).double().mean()))


def test_token_choice_layers_report_zero_tok_zero():
    m = MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8), 1).train()
    m(torch.randn(2, 8, 16))
    assert m.read_stats()['zero_tok'] == 0.0


def test_forward_matches_an_explicit_assignment_reference():
    m = layer(E=6, k=2).train()
    x = torch.randn(3, 10, 16)
    N = 30
    xf = x.reshape(N, 16)
    _, scores = m._router_scores(xf)
    tok = expert_choice_select(scores.detach(), ec_capacity(N, 6, 2, 1.0))
    ref = torch.zeros(N, 16)
    for e in range(6):
        for t in tok[e].tolist():
            h = xf[t] @ m.w_gu[e]
            o = (F.silu(h[:8]) * h[8:]) @ m.w_d[e]
            ref[t] += scores[t, e] * o
    torch.testing.assert_close(m(x).reshape(N, 16), ref, atol=1e-12, rtol=0)


@pytest.mark.parametrize('backend', ['loop', 'bmm'])
def test_backends_agree(backend):
    a = layer(E=6, k=2).train()
    b = layer(E=6, k=2, backend=backend).train()
    x = torch.randn(3, 10, 16)
    torch.testing.assert_close(a(x), b(x), atol=1e-12, rtol=0)


def test_zero_expert_tokens_get_a_zero_output():
    m = layer(E=4, k=1, ec_capacity=0.5).train()
    x = torch.randn(1, 16, 16)
    _, _, idx, _ = m.route(x.reshape(-1, 16))
    none = (idx == SENTINEL).all(-1)
    assert none.any()
    y = m(x)[0]
    assert torch.equal(y[none], torch.zeros_like(y[none]))
    assert (y[~none].abs().sum(-1) > 0).all()


def test_router_receives_a_gradient_in_training():
    m = layer().train()
    m(torch.randn(2, 12, 16)).square().sum().backward()
    assert m.router.grad is not None and float(m.router.grad.abs().sum()) > 0


def test_training_dispatch_needs_no_host_count_sync(monkeypatch):
    """Per-expert counts are the constant c, so the layer must not read them back from the device."""
    m = layer().train()
    seen = []
    orig = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, 'tolist', lambda self: (seen.append(self.shape), orig(self))[1])
    m(torch.randn(2, 12, 16))
    assert (8,) not in seen                           # the [E] counts vector was never converted


def test_route_in_eval_mode_is_token_choice_top_k_on_raw_scores():
    m = layer().eval()
    x = torch.randn(40, 16)
    _, scores, idx, w = m.route(x)
    assert idx.shape == (40, 2)
    assert torch.equal(idx.sort(-1).values, scores.topk(2, -1).indices.sort(-1).values)
    torch.testing.assert_close(w, scores.gather(1, idx))              # raw gate scores, as in training (no renormalisation)


# ---------------------------------------------------------------- causality
def test_eval_path_is_causal():
    m = layer().eval()
    x = torch.randn(3, 8, 16)
    assert_causal(m, x, 3)


def test_training_path_is_not_causal_and_the_leak_is_measurable():
    m = layer(E=8, k=2).train()
    x = torch.randn(2, 16, 16)
    leak = ec_study.leak_fraction(m, x, 7)
    assert leak > 0.0                                  # past tokens' experts change when only future tokens change
    m.eval()
    assert ec_study.leak_fraction(m, x, 7) == 0.0      # the serving path does not leak


def test_leak_fraction_is_zero_for_token_choice():
    m = MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8, router_init=0.5), 1).train()
    assert ec_study.leak_fraction(m, torch.randn(2, 16, 16), 7) == 0.0


def test_whole_model_eval_is_causal_and_leaky_eval_is_not():
    cfg = ModelCfg(vocab=61, n_layer=2, width=16, n_head=2, ffn='moe',
                   moe=MoECfg(n_experts=4, top_k=2, d_expert=8, router='expert_choice', balance='none', seq_aux=0.0,
                              score='softmax', router_init=0.5))
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    toks = torch.randint(0, 61, (3, 12))
    assert_causal(model, toks, 5)
    with ec_study.leaky(model):
        with pytest.raises(AssertionError):
            assert_causal(model, toks, 5)
    assert not any(m.ec_leaky for m in model.moes())


# ---------------------------------------------------------------- the train/eval mismatch report
def test_route_mismatch_report():
    m = layer(E=8, k=2).train()
    x = torch.randn(2, 16, 16)
    r = ec_study.route_mismatch(m, x)
    N = 32
    assert r['n_tokens'] == N and r['capacity'] == 8 and r['train_assignments'] == 64 and r['eval_assignments'] == 64
    assert r['train_maxvio'] == 0.0 and r['train_dead'] == 0
    assert 0.0 <= r['frac_train_in_eval'] <= 1.0 and 0.0 <= r['jaccard'] <= 1.0
    assert r['frac_train_in_eval'] == pytest.approx(r['frac_eval_in_train'])           # equal when cf = 1 (same set sizes)
    assert r['experts_per_token_max'] >= 2 and 0.0 <= r['zero_expert_frac'] < 1.0
    assert r['eval_maxvio'] >= 0.0 and r['rel_output_diff'] > 0.0
    assert m.training and m.ec_leaky is False                                           # the mode is restored


def test_route_mismatch_identical_when_routes_coincide():
    """One expert, k=1, cf=1 -> c = N: every token goes to the only expert on both paths."""
    m = layer(E=1, k=1)
    r = ec_study.route_mismatch(m, torch.randn(1, 8, 16))
    assert r['jaccard'] == 1.0 and r['rel_output_diff'] == pytest.approx(0.0, abs=1e-12) and r['zero_expert_frac'] == 0.0


def test_loss_gap_on_a_tiny_model():
    cfg = ModelCfg(vocab=61, n_layer=2, width=16, n_head=2, ffn='moe',
                   moe=MoECfg(n_experts=4, top_k=2, d_expert=8, router='expert_choice', balance='none', seq_aux=0.0,
                              score='softmax', router_init=0.5))
    torch.manual_seed(0)
    model = GPT(cfg)
    assert model.training
    x = torch.randint(0, 61, (4, 16))
    r = ec_study.loss_gap(model, x, x)
    assert model.training                                # mode restored
    assert set(r) == {'causal', 'leaky', 'gap'} and r['gap'] == pytest.approx(r['leaky'] - r['causal'])
    assert r['causal'] != r['leaky']
    model.eval()
    with torch.no_grad():
        assert r['causal'] == pytest.approx(float(model(x, x)))


# ---------------------------------------------------------------- capture / trace format
def test_capture_pads_with_the_sentinel():
    m = layer(E=4, k=1, ec_capacity=0.5).train()
    m.capture = []
    m(torch.randn(1, 16, 16))
    idx, w = m.capture[0]
    assert idx.dtype == torch.int16 and idx.shape[0] == 16
    assert (idx == SENTINEL).any() and int(idx[idx != SENTINEL].max()) < 4
    assert (w[idx == SENTINEL] == 0).all()


# ---------------------------------------------------------------- validation, defaults
@pytest.mark.parametrize('kw', [dict(balance='aux'), dict(balance='bias'), dict(balance='quantile'), dict(seq_aux=1e-4),
                                dict(force_even=True), dict(capacity_factor=1.0), dict(n_group=2, topk_group=1),
                                dict(ec_capacity=0.0), dict(ec_capacity=-1.0)])
def test_incompatible_settings_rejected(kw):
    with pytest.raises(ValueError):
        layer(**kw)


def test_too_many_experts_for_the_trace_sentinel():
    with pytest.raises(ValueError):
        MoE(8, MoECfg(n_experts=255, top_k=1, d_expert=4, router='expert_choice', balance='none', seq_aux=0.0), 1)


def test_prob_tau_and_keep_rejected_in_training():
    m = layer().train()
    m.prob_tau = 1.0
    with pytest.raises(ValueError):
        m(torch.randn(1, 8, 16))
    m.prob_tau = 0.0
    m.keep = torch.ones(8, dtype=torch.bool)
    with pytest.raises(ValueError):
        m(torch.randn(1, 8, 16))


@pytest.mark.parametrize('kw', [dict(), dict(score='softmax', balance='aux'), dict(balance='none', score='softmax'),
                                dict(balance='quantile'), dict(n_group=2, topk_group=1), dict(router='sinkhorn', balance='none'),
                                dict(capacity_factor=1.0, score='softmax', balance='aux')])
def test_defaults_bit_identical(kw):
    """ec_capacity is inert unless router='expert_choice'; every other router is byte-for-byte what it was."""
    kw = dict(dict(n_experts=8, top_k=2, d_expert=8), **kw)
    torch.manual_seed(0)
    a = MoE(16, MoECfg(**kw), 1)
    torch.manual_seed(0)
    b = MoE(16, MoECfg(**kw, ec_capacity=7.0), 1)
    x = torch.randn(2, 6, 16)
    assert MoECfg().router == 'learned' and MoECfg().ec_capacity == 1.0
    assert torch.equal(a(x), b(x))
    a.eval(), b.eval()
    assert torch.equal(a(x), b(x))


def test_expert_parallel_layer_refuses_expert_choice_in_training():
    from moelab.ep import EPMoE
    with pytest.raises(ValueError):
        EPMoE.from_moe(layer())


def test_arms_registered():
    from moelab import arms, experiments
    from moelab.train import DEFAULTS, model_cfg
    r = experiments.all_runs()
    assert arms.waves()['ec'] == ['ec-cf1', 'ec-cf2', 'ec-cf1-s1', 'ec-cf2-s1']
    assert arms.waves()['ec-ctl'] == ['ec-ctl-k8', 'ec-ctl-k16', 'ec-ctl-k8-s1', 'ec-ctl-k16-s1']
    for name, cf, seed in (('ec-cf1', 1.0, 0), ('ec-cf1-s1', 1.0, 1), ('ec-cf2', 2.0, 0), ('ec-cf2-s1', 2.0, 1)):
        c = dict(DEFAULTS, **r[name])
        mc = model_cfg(c).moe
        assert (mc.router, mc.balance, mc.score, mc.ec_capacity, mc.seq_aux) == ('expert_choice', 'none', 'softmax', cf, 0.0)
        assert mc.norm_topk is False                                   # the stored config says what the layer does
        assert c['seed'] == seed and c['tokens'] == 30_000_000 and c['n_experts'] == 64 and c['top_k'] == 8


def test_control_arms_match_the_ec_gate_convention_and_compute():
    from moelab import experiments
    from moelab.train import DEFAULTS, model_cfg
    r = experiments.all_runs()
    for name, k, seed in (('ec-ctl-k8', 8, 0), ('ec-ctl-k8-s1', 8, 1), ('ec-ctl-k16', 16, 0), ('ec-ctl-k16-s1', 16, 1)):
        c = dict(DEFAULTS, **r[name])
        mc = model_cfg(c).moe
        assert (mc.router, mc.balance, mc.score, mc.aux_alpha, mc.seq_aux, mc.norm_topk) == ('learned', 'aux', 'softmax', 0.001, 0.0, False)
        assert mc.top_k == k and mc.n_experts == 64 and mc.d_expert == dict(DEFAULTS, **r['ec-cf1'])['d_expert']
        assert c['seed'] == seed and c['tokens'] == 30_000_000
        assert (c['recompute'], c['ce_chunk']) == ((True, 4096) if k == 16 else (False, 0))
    # the compute-matched control has the active expert compute of capacity factor 2
    assert dict(DEFAULTS, **r['ec-ctl-k16'])['top_k'] == 2 * dict(DEFAULTS, **r['ec-cf1'])['top_k']
    # baselines renormalise; the ec arms and their controls do not (documented, not hidden)
    assert dict(DEFAULTS, **r['bal-aux-1e-3'])['norm_topk'] is True


def test_serve_route_refuses_expert_choice():
    from moelab import serving_study as ss
    m = layer().eval()
    with pytest.raises(ValueError, match='expert-choice'):
        ss.serve_route(m, torch.randn(5, 16))


def test_zero_tok_statistic_uses_no_bincount_in_training(monkeypatch):
    """bincount reads its output size back from the device (a host sync on a GPU); the expert-choice training step must not."""
    m = layer().train()
    monkeypatch.setattr(torch, 'bincount', lambda *a, **k: (_ for _ in ()).throw(AssertionError('bincount in the EC training step')))
    m(torch.randn(2, 12, 16)).sum().backward()
    assert m.read_stats()['zero_tok'] >= 0.0
