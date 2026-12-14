"""ReMoE (2412.14711): ReLU routing with an adaptive L1 sparsity controller, router='relu'."""
import pytest
import torch
import torch.nn.functional as F

from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg, relu_lambda_update, relu_reg
from tests.helpers import assert_causal

torch.set_default_dtype(torch.float64)


@pytest.fixture(autouse=True)
def one_thread():
    """CPU matmul reductions vary with the thread count between otherwise identical runs (~1e-4): pin it."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def layer(E=5, k=2, C=5, seed=0, **kw):
    torch.manual_seed(seed)
    kw = dict(dict(router='relu', balance='none', seq_aux=0.0, route_scale=1.0, backend='loop', router_init=0.02), **kw)
    return MoE(C, MoECfg(n_experts=E, top_k=k, d_expert=6, **kw), 1)


def tiny_gpt(E=8, k=2, n_layer=2, **kw):
    kw = dict(dict(router='relu', balance='none', seq_aux=0.0, backend='loop'), **kw)
    torch.manual_seed(0)
    return GPT(ModelCfg(vocab=64, n_layer=n_layer, width=32, n_head=4, ffn='moe', d_ff=64,
                        moe=MoECfg(n_experts=E, top_k=k, d_expert=16, **kw)))


# ------------------------------------------------------------------ the gate
def test_gates_hand_example():
    m = layer(E=5)
    with torch.no_grad():
        m.router.copy_(torch.eye(5))                          # logits = x
    x = torch.tensor([[1.2, -0.4, 0.3, -2.0, 0.8]])
    logits, gates = m.route_relu(x)
    assert torch.equal(logits, x)
    assert gates.tolist() == [[1.2, 0.0, 0.3, 0.0, 0.8]]       # 3 of 5 active, the example on the study page


def test_output_is_the_gate_weighted_sum_of_active_experts():
    for backend in ('loop', 'bmm'):
        m = layer(E=6, C=8, backend=backend, route_scale=1.5)
        x = torch.randn(2, 5, 8)
        xf = x.reshape(-1, 8)
        _, g = m.route_relu(xf)
        ref = torch.zeros(10, 8)
        for e in range(6):
            h = xf @ m.w_gu[e]
            o = (F.silu(h[:, :6]) * h[:, 6:]) @ m.w_d[e]
            ref += (g[:, e:e + 1] * 1.5) * o                       # inactive experts have gate 0
        torch.testing.assert_close(m(x).reshape(-1, 8), ref, atol=1e-12, rtol=1e-9)


def test_tokens_with_no_active_expert_get_zero_and_counts_vary_per_token():
    m = layer(E=4, C=4)
    with torch.no_grad():
        m.router.copy_(torch.eye(4))
    x = torch.tensor([[[-1.0, -1.0, -1.0, -1.0], [2.0, -1.0, 3.0, -1.0], [1.0, 1.0, 1.0, 1.0]]])
    y = m(x)
    assert float(y[0, 0].abs().max()) == 0.0                       # no expert fires: no shared expert, output 0
    cnt = m.read_stats()
    assert cnt['zero_tok'] == pytest.approx(1 / 3)                 # one of the three tokens had no active expert
    assert cnt['counts'] == [2, 1, 2, 1]                           # token 1 -> experts 0,2; token 2 -> all four
    assert cnt['active_mean'] == pytest.approx(6 / 3) and cnt['sparsity'] == pytest.approx(1 - 6 / 12)


def test_inactive_experts_get_no_router_gradient():
    m = layer(E=4, C=4)
    with torch.no_grad():
        m.router.copy_(torch.eye(4))
    x = torch.tensor([[[2.0, -1.0, 3.0, -1.0]]])
    m(x).sum().backward()
    g = m.router.grad
    assert float(g[1].abs().max()) == 0 and float(g[3].abs().max()) == 0
    assert float(g[0].abs().max()) > 0 and float(g[2].abs().max()) > 0


# ------------------------------------------------------------------ the regulariser
def test_reg_hand_computed_plain_and_load_balanced():
    gates = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])       # T=2, E=3, k=1
    assert float(relu_reg(gates, 1, lb=False)) == pytest.approx((3 + 3) / 2)             # Eq. 9: mean of the L1 norms
    # Eq. 10-11: f_e = E/(kT) * #active_e = 3/2 * [1, 0, 2] = [1.5, 0, 3];  (1/T) sum_t sum_e f_e g_te
    assert float(relu_reg(gates, 1, lb=True)) == pytest.approx((1.5 * 1 + 3 * 2 + 3 * 3) / 2)


def test_reg_gradient_is_lambda_f_over_T_on_active_outputs_only():
    gates = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]], requires_grad=True)
    relu_reg(gates, 1, lb=True).backward()
    f = torch.tensor([1.5, 0.0, 3.0])
    assert torch.allclose(gates.grad, f[None, :].expand(2, 3) / 2)   # f_e / T, f carries no gradient itself
    g2 = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]], requires_grad=True)
    relu_reg(g2, 1, lb=False).backward()
    assert torch.allclose(g2.grad, torch.full((2, 3), 0.5))          # 1/T for the plain L1 norm


def test_layer_aux_is_lambda_times_reg_over_layers():
    m = layer(E=3, C=3, k=1, relu_lambda0=0.25)
    with torch.no_grad():
        m.router.copy_(torch.eye(3))
    m.layer_scale = 0.5                                             # two ReLU layers
    m.train()
    m(torch.tensor([[[1.0, -1.0, 2.0], [-1.0, -1.0, 3.0]]]))
    assert float(m.aux) == pytest.approx(0.25 * 0.5 * 8.25)           # reg = (1.5*1 + 3*2 + 3*3) / 2 = 8.25


def test_aux_is_zero_in_eval_forward_of_a_fresh_layer():
    m = layer().eval()
    m(torch.randn(1, 4, 5))
    assert float(m.aux) == 0.0


# ------------------------------------------------------------------ the controller
def test_lambda_update_rule():
    lam = torch.tensor(1e-3)
    tgt = 0.75
    assert float(relu_lambda_update(lam, torch.tensor(0.5), torch.tensor(1.0), tgt, 1.2)) == pytest.approx(1.2e-3)    # too dense: up
    assert float(relu_lambda_update(lam, torch.tensor(0.9), torch.tensor(1.0), tgt, 1.2)) == pytest.approx(1e-3 / 1.2)  # too sparse: down
    assert float(relu_lambda_update(lam, torch.tensor(0.75), torch.tensor(1.0), tgt, 1.2)) == pytest.approx(1e-3)       # on target: hold
    assert float(relu_lambda_update(lam, torch.tensor(0.1), torch.tensor(0.0), tgt, 1.2)) == pytest.approx(1e-3)        # no tokens seen: hold


def test_lambda_stays_inside_numerical_bounds():
    hi, lo = torch.tensor(1e5), torch.tensor(1e-29)
    for _ in range(100):
        hi = relu_lambda_update(hi, torch.tensor(0.0), torch.tensor(1.0), 0.9, 1.2)
        lo = relu_lambda_update(lo, torch.tensor(1.0), torch.tensor(1.0), 0.9, 1.2)
    assert float(hi) == 1e6 and float(lo) == 1e-30                    # guards the multiplicative update from inf / underflow-to-0


def test_gpt_controller_uses_global_sparsity_and_updates_every_layer_in_lockstep():
    m = tiny_gpt(E=8, k=2, relu_lambda0=1e-3, relu_alpha=2.0)
    ms = m.moes()
    assert all(float(x.layer_scale) == 0.5 for x in ms)               # 1 / number of ReLU layers
    for x in ms:                                                     # layer 0: dense (all 8 active), layer 1: 3 of 8 active -> mean sparsity < 0.75
        x.relu_tok += 100
    ms[0].relu_act += 100 * 8
    ms[1].relu_act += 100 * 3
    s_expected = 1 - (800 + 300) / (200 * 8)
    assert s_expected < 0.75
    m.update_bias()
    assert [float(x.relu_lambda) for x in ms] == pytest.approx([2e-3, 2e-3])
    assert all(float(x.relu_act) == 0 and float(x.relu_tok) == 0 for x in ms)      # accumulators reset
    for x in ms:                                                     # now too sparse
        x.relu_tok += 100
    m.update_bias()
    assert [float(x.relu_lambda) for x in ms] == pytest.approx([1e-3, 1e-3])


def test_controller_does_no_host_sync(monkeypatch):
    m = tiny_gpt()
    x = torch.randint(0, 64, (2, 8))
    m.train()
    m(x)

    def boom(*a, **k):
        raise AssertionError('host sync in update_bias')
    for name in ('item', 'tolist', '__float__', '__int__', '__bool__'):
        monkeypatch.setattr(torch.Tensor, name, boom)
    m.update_bias()


def test_eval_forward_does_not_touch_the_controller_accumulators():
    m = tiny_gpt()
    m.eval()
    m(torch.randint(0, 64, (2, 8)))
    assert all(float(x.relu_act) == 0 and float(x.relu_tok) == 0 for x in m.moes())


def _markov_batches(seed, n, B, T, V=64):
    """n batches [B, T+1] from a fixed random first-order Markov chain (vocabulary V): learnable, unlike uniform random tokens."""
    g = torch.Generator().manual_seed(1000 + seed)
    P = torch.softmax(torch.randn(V, V, generator=g) * 2, -1)
    x = torch.zeros(n * B, T + 1, dtype=torch.long)
    x[:, 0] = torch.randint(0, V, (n * B,), generator=g)
    for t in range(T):
        x[:, t + 1] = torch.multinomial(P[x[:, t]], 1, generator=g)[:, 0]
    return x.view(n, B, T + 1)


def _train_relu_toy(seed, steps=450, E=8, k=2):
    """Paper defaults (lambda0 = 1e-8, alpha = 1.2); returns per-step sparsity (mean over layers) and lambda."""
    torch.manual_seed(seed)
    m = tiny_gpt(E=E, k=k, router_init=0.02)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    data = _markov_batches(seed, steps, 16, 32)
    sp, lam = [], []
    m.train()
    for step in range(steps):
        x = data[step]
        (m(x[:, :-1], x[:, 1:]) + m.aux_loss()).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sp.append(float(sum(1 - a.relu_act / (a.relu_tok * E) for a in m.moes()) / len(m.moes())))
        lam.append(float(m.moes()[0].relu_lambda))
        m.update_bias()
    return sp, lam


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_sparsity_controller_reaches_target_on_a_tiny_model(seed):
    """Dense start (about half the gates open), then the regulariser plus the adaptive lambda bring the achieved sparsity to
    1 - k/E = 0.75 and keep it there.  Learnable data on purpose: on uniform random tokens the language loss has no gradient
    pulling gates back open, one overshoot kills experts for good and lambda runs to its floor (see the study page).
    This is a 450-step, 2-layer, 8-expert toy: it shows the rule can hold a target, not how a 915-step real run behaves."""
    sp, lam = _train_relu_toy(seed)
    target = 0.75
    first, last = sum(sp[:25]) / 25, sum(sp[-112:]) / 112
    assert first < 0.62, first                                   # starts near-dense (about half of the gates open)
    assert abs(last - target) < 0.05, (seed, last)                # last quarter of the run within 0.05 of the target
    assert max(sp[-112:]) < 0.92 and min(sp[-112:]) > 0.6         # no collapse and no runaway oscillation
    assert min(lam) > 1e-20 and max(lam) < 1e3                    # the numerical clamps were never reached


# ------------------------------------------------------------------ causality
def test_layer_and_model_are_causal():
    m = layer(E=6, C=8, router_init=0.1)
    assert_causal(m, torch.randn(2, 8, 8), 3)
    assert_causal(tiny_gpt(), torch.randint(0, 64, (2, 12)), 5)


# ------------------------------------------------------------------ guards and bookkeeping
@pytest.mark.parametrize('kw', [dict(balance='bias'), dict(balance='aux'), dict(seq_aux=1e-4), dict(z_loss=1e-3),
                                dict(capacity_factor=1.25), dict(force_even=True), dict(n_group=5, topk_group=1),
                                dict(router_init=0.0), dict(router_fp32=False), dict(router_softcap=30.0), dict(logit_norm=1.0), dict(router_in_norm=True), dict(relu_alpha=1.0),
                                dict(relu_lambda0=0.0)])
def test_incompatible_options_rejected(kw):
    with pytest.raises(ValueError):
        layer(**kw)


def test_unsupported_runtime_options_rejected():
    m = layer()
    m.prob_tau = 1.0
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 5))
    m = layer()
    m.capture = []
    with pytest.raises(ValueError, match='capture'):
        m(torch.randn(1, 3, 5))
    m = layer()
    m.keep = torch.ones(5, dtype=torch.bool)
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 5))


def test_stats_and_state_dict_keys():
    m = layer(E=8, k=2, C=16)
    m.train()
    m(torch.randn(2, 8, 16))
    st = m.read_stats()
    assert st['entropy'] is None and st['z'] is None and st['dropped'] == 0.0
    assert 0.0 <= st['sparsity'] <= 1.0 and st['relu_lambda'] == pytest.approx(1e-8)
    assert 'relu_lambda' in m.state_dict()                            # persistent: a resumed run keeps its coefficient
    assert 'relu_act' not in m.state_dict() and 'relu_tok' not in m.state_dict()


@pytest.mark.parametrize('kw', [dict(), dict(score='softmax', balance='aux'), dict(balance='none', score='softmax'),
                                dict(balance='quantile'), dict(router='sinkhorn', balance='none', score='softmax')])
def test_relu_fields_are_inert_for_other_routers(kw):
    """relu_* fields do nothing unless router='relu'; other routers keep their state_dict keys and outputs."""
    kw = dict(dict(n_experts=8, top_k=2, d_expert=8), **kw)
    torch.manual_seed(0)
    a = MoE(16, MoECfg(**kw), 1)
    torch.manual_seed(0)
    b = MoE(16, MoECfg(**kw, relu_lambda0=3.0, relu_alpha=7.0, relu_lb=False), 1)
    x = torch.randn(2, 6, 16)
    assert MoECfg().router == 'learned' and MoECfg().relu_lambda0 == 1e-8 and MoECfg().relu_alpha == 1.2
    assert set(a.state_dict()) == set(b.state_dict()) and not any('relu' in n for n in a.state_dict())
    assert torch.equal(a(x), b(x)) and torch.equal(a.aux, b.aux)
    assert 'sparsity' not in a.read_stats()
    assert float(tiny_gpt(router='learned', balance='bias').aux_loss()) == 0.0


def _reference_topk_layer(m, x, aux_alpha=0.0):
    """Hand-written copy of the pre-ReMoE top-k routing and combine (score, bias, top-k, renormalise, scale, weighted sum),
    independent of MoE.forward and MoE.route.  Returns output [N, C], expert counts and the Switch aux loss."""
    c = m.c
    xf = x.reshape(-1, x.shape[-1])
    logits = xf @ m.router.t()
    scores = logits.softmax(-1) if c.score == 'softmax' else torch.sigmoid(logits)
    idx = (scores + m.bias).topk(c.top_k, dim=-1).indices
    w = scores.gather(1, idx)
    if c.norm_topk:
        w = w / w.sum(-1, keepdim=True)
    w = w * c.route_scale
    y = torch.zeros_like(xf)
    for e in range(c.n_experts):
        h = xf @ m.w_gu[e]
        o = (F.silu(h[:, :c.d_expert]) * h[:, c.d_expert:]) @ m.w_d[e]
        y = y + ((idx == e).to(w.dtype) * w).sum(-1, keepdim=True) * o
    counts = torch.bincount(idx.reshape(-1), minlength=c.n_experts)
    f = counts.to(w.dtype) / idx.numel()
    return y, counts, aux_alpha * c.n_experts * (f * scores.mean(0)).sum()


@pytest.mark.parametrize('kw', [dict(), dict(score='softmax', norm_topk=False, route_scale=2.0),
                                dict(score='softmax', balance='aux', aux_alpha=0.05, seq_aux=0.0)])
@pytest.mark.parametrize('backend', ['loop', 'bmm'])
def test_default_routers_match_an_independent_reference(kw, backend):
    """Pins today's top-k behaviour (float64) against code that shares nothing with MoE.route / MoE.forward, so the ReMoE
    edits to forward cannot have changed it."""
    torch.manual_seed(1)
    m = MoE(16, MoECfg(n_experts=8, top_k=3, d_expert=8, backend=backend, router_init=0.3, **kw), 1).train()
    with torch.no_grad():
        m.bias.copy_(torch.randn(8) * 0.05)
    x = torch.randn(2, 9, 16)
    ref_y, ref_counts, ref_aux = _reference_topk_layer(m, x, kw.get('aux_alpha', 0.0) if kw.get('balance') == 'aux' else 0.0)
    y = m(x)
    torch.testing.assert_close(y.reshape(-1, 16), ref_y, atol=1e-12, rtol=1e-9)
    assert m.read_stats()['counts'] == ref_counts.tolist()
    if kw.get('balance') == 'aux':
        torch.testing.assert_close(m.aux, ref_aux, atol=1e-12, rtol=1e-9)


def test_monitoring_rejects_relu_clearly():
    """The monitor's metrics and eval probes assume a fixed top-k per token; enabling it on a ReLU model must fail loudly."""
    from moelab import monitoring
    with pytest.raises(ValueError, match='relu'):
        monitoring.enable_monitor(tiny_gpt())
    m = tiny_gpt()
    assert all(x.mon is None for x in m.moes())
    m.train()
    m(torch.randint(0, 64, (2, 8)))                                # still trains and logs without the monitor


def test_ep_and_serving_study_reject_relu():
    """Both re-implement the top-k route; silently running them on a ReLU layer would route it with top-k sigmoid."""
    from moelab import ep, serving_study as ss
    m = layer()
    with pytest.raises(ValueError, match='relu'):
        ep.EPMoE.from_moe(m)
    with pytest.raises(ValueError, match='relu'):
        ep.EPMoE(5, m.c)
    with pytest.raises(ValueError, match='relu'):
        ss.serve_route(m, torch.randn(4, 5))
    with pytest.raises(ValueError, match='relu'):
        with ss.patched(tiny_gpt(), k_serve=2):
            pass


def test_arms_registered_and_configured():
    from moelab import arms, experiments
    from moelab.train import DEFAULTS, model_cfg
    r = experiments.all_runs()
    assert arms.waves()['relu'] == ['rt-relu', 'rt-relu-s1']
    for name, seed in (('rt-relu', 0), ('rt-relu-s1', 1)):
        c = dict(DEFAULTS, **r[name])
        mc = model_cfg(c).moe
        assert (mc.router, mc.balance, mc.seq_aux, mc.relu_lambda0, mc.relu_alpha, mc.relu_lb) == ('relu', 'none', 0.0, 1e-8, 1.2, True)
        assert (mc.n_experts, mc.top_k, c['seed'], c['trace'], c['tokens']) == (64, 8, seed, False, 30_000_000)
        GPT(model_cfg(dict(c, n_layer=2, width=32, n_head=4, d_expert=8, vocab=64)))       # builds


@pytest.mark.integration
def test_training_run_logs_sparsity_and_lambda_for_relu_only_and_roundtrips(ci_env, f32, ci_cfg):
    from moelab import train
    from moelab.data import Windows, data_dir
    relu = train.run(ci_cfg(name='relu-rt', save='relu-rt', ffn='moe', n_experts=16, top_k=4, router='relu', balance='none',
                            seq_aux=0.0, backend='loop'), verbose=False)
    assert relu['steps'] == 20 and not relu['diverged'] and relu['final_val'] < 8
    cv = relu['curve']
    assert len(cv['sparsity']) == len(cv['loss']) == len(cv['relu_lambda']) and cv['sparsity'][0] is not None
    assert all(0.0 <= v <= 1.0 for v in cv['sparsity']) and cv['relu_lambda'][-1] > 1e-8      # lambda has started to move
    dev = torch.device('cpu')
    model, c = train.load_ckpt('relu-rt', dev)
    val = Windows(data_dir() / 'val.bin', c['seq'], seed=99)
    assert train.evaluate(model, val, c, dev, c['final_eval_tokens']) == pytest.approx(relu['final_val'], abs=1e-4)
    base = train.run(ci_cfg(name='relu-rt-base', ffn='moe', n_experts=16, top_k=4), verbose=False)
    assert 'sparsity' not in base['curve'] and 'relu_lambda' not in base['curve']
