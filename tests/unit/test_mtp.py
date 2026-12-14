"""Multi-token prediction as an auxiliary loss.  CPU, float64."""
import math

import pytest
import torch
import torch.nn.functional as F

from moelab import mtp, train
from moelab.model import GPT, ModelCfg
from moelab.moe import MoECfg


@pytest.fixture(autouse=True)
def one_thread():
    """CPU runs are bit-reproducible only with one intra-op thread (threaded reductions reorder float sums)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)

V, T = 61, 12


def model(depth=0, seed=0, ffn='dense', **kw):
    torch.manual_seed(seed)
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, balance='none', seq_aux=0.0)
    return GPT(ModelCfg(vocab=V, n_layer=2, width=32, n_head=4, ffn=ffn, d_ff=64, moe=mc, mtp_depth=depth, **kw)).double()


def batch(B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(0, V, (B, T + 1), generator=g)
    return seq[:, :-1], seq[:, 1:]


# ------------------------------------------------------------------ alignment
def test_shift_by_hand():
    y = torch.arange(10, 16).view(1, 6)                                          # t_1..t_6 = 10..15
    inp1, tgt1 = mtp.shift(y, 1)
    assert inp1.tolist() == [[10, 11, 12, 13, 14]] and tgt1.tolist() == [[11, 12, 13, 14, 15]]
    inp2, tgt2 = mtp.shift(y, 2)
    assert inp2.tolist() == [[11, 12, 13, 14]] and tgt2.tolist() == [[12, 13, 14, 15]]
    # position i of depth k pairs the hidden state at i (it has seen t_0..t_i) with t_{i+k}, and predicts t_{i+k+1}
    assert mtp.shift(y, 5)[0].shape == (1, 1)


def test_shift_rejects_depth_not_shorter_than_sequence():
    with pytest.raises(ValueError, match='depth'):
        mtp.shift(torch.zeros(1, 4, dtype=torch.long), 4)
    with pytest.raises(ValueError, match='depth'):
        mtp.shift(torch.zeros(1, 4, dtype=torch.long), 0)


def test_combine_is_weight_times_mean_of_depths():
    main = torch.tensor(4.0, dtype=torch.float64)
    ls = [torch.tensor(4.6, dtype=torch.float64), torch.tensor(5.0, dtype=torch.float64)]
    assert float(mtp.combine(main, ls, 0.3)) == pytest.approx(4.0 + 0.3 * 4.8)       # lambda/D * sum_k L_k
    assert float(mtp.combine(main, ls[:1], 0.1)) == pytest.approx(4.0 + 0.1 * 4.6)    # docs worked example: 4.46
    assert float(mtp.combine(main, [], 0.3)) == 4.0


# ------------------------------------------------------------------ off by default, main path untouched
def test_depth_zero_adds_nothing():
    m = model(0)
    assert not any(k.startswith('mtp') for k in m.state_dict())
    x, y = batch()
    main, ls = m.forward_mtp(x, y)
    assert ls == [] and torch.equal(main, m(x, y))
    assert 'mtp' not in m.counts()


def test_main_parameters_identical_with_and_without_heads():
    a, b = model(0, seed=3), model(2, seed=3)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)                              # same seed -> same trunk, bit for bit
    assert {k for k in sb if not k.startswith('mtp')} == set(sa)


def test_eval_loss_path_ignores_heads():
    a, b = model(0, seed=3), model(2, seed=3)
    x, y = batch()
    a.eval(); b.eval()
    assert torch.equal(a(x, y), b(x, y))
    assert torch.equal(a(x), b(x))
    b.train()
    assert torch.equal(a.train()(x, y), b(x, y))                                   # plain forward never runs the heads


def test_main_loss_does_not_touch_head_parameters():
    m = model(2)
    x, y = batch()
    m(x, y).backward()
    assert all(p.grad is None for n, p in m.named_parameters() if n.startswith('mtp'))
    assert any(p.grad is not None for n, p in m.named_parameters() if not n.startswith('mtp'))


def test_forward_mtp_main_equals_plain_forward():
    m = model(2)
    x, y = batch()
    main, _ = m.forward_mtp(x, y)
    assert torch.equal(main, m(x, y))


# ------------------------------------------------------------------ shapes and values
@pytest.mark.parametrize('depth', [1, 2, 3])
@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_one_scalar_loss_per_depth(depth, ffn):
    m = model(depth, ffn=ffn)
    x, y = batch()
    main, ls = m.forward_mtp(x, y)
    assert main.dim() == 0 and len(ls) == depth
    assert all(l.dim() == 0 and torch.isfinite(l) for l in ls)
    assert all(abs(float(l) - math.log(V)) < 1.0 for l in ls)                      # near chance at initialisation
    assert len(m.mtp) == depth


def test_loss_matches_a_manual_computation():
    m = model(2)
    x, y = batch()
    _, ls = m.forward_mtp(x, y)
    h = m.hidden(x)
    prev, W = h, m.wte.weight
    for k, head in enumerate(m.mtp, 1):
        prev = head(prev[:, :T - k], m.wte(y[:, k - 1:T - 1]))
        want = F.cross_entropy((prev @ W.t()).reshape(-1, V), y[:, k:].reshape(-1))
        assert torch.equal(ls[k - 1], want)
        assert prev.shape == (2, T - k, 32)


def test_head_is_causal_in_its_inputs():
    m = model(1)
    head = m.mtp[0]
    h = torch.randn(2, 8, 32, dtype=torch.float64)
    e = torch.randn(2, 8, 32, dtype=torch.float64)
    h2, e2 = h.clone(), e.clone()
    h2[:, 5:] += 1
    e2[:, 5:] += 1
    with torch.no_grad():
        a, b = head(h, e), head(h2, e2)
    torch.testing.assert_close(a[:, :5], b[:, :5], atol=1e-12, rtol=0)
    assert not torch.allclose(a[:, 5:], b[:, 5:])


def test_head_ends_in_its_own_rmsnorm_before_the_tied_matrix():
    m = model(1)
    head = m.mtp[0]
    assert isinstance(head.norm_out, torch.nn.RMSNorm)
    h = 50 * torch.randn(2, 8, 32, dtype=torch.float64)                            # a large raw residual stream
    e = torch.randn(2, 8, 32, dtype=torch.float64)
    out = head(h, e)
    torch.testing.assert_close(out.pow(2).mean(-1), torch.ones(2, 8, dtype=torch.float64), atol=1e-5, rtol=0)   # unit RMS per position
    head.norm_out.weight.data.fill_(2.0)                                           # and the gain is a trained parameter
    torch.testing.assert_close(head(h, e).pow(2).mean(-1), torch.full((2, 8), 4.0, dtype=torch.float64), atol=1e-4, rtol=0)


def test_head_gradient_scales_with_weight():
    x, y = batch()
    grads = []
    for w in (0.1, 0.3):
        m = model(2, seed=4)
        main, ls = m.forward_mtp(x, y)
        mtp.combine(main, ls, w).backward()
        grads.append(m.mtp[0].proj.weight.grad.clone())
    torch.testing.assert_close(grads[1], 3 * grads[0], rtol=1e-9, atol=0)          # only the MTP term reaches the heads


def test_mtp_loss_reaches_the_trunk_through_the_shared_hidden_state():
    x, y = batch()
    m = model(1)
    main, ls = m.forward_mtp(x, y)
    ls[0].backward()
    assert m.blocks[0].qkv.weight.grad is not None and float(m.blocks[0].qkv.weight.grad.abs().max()) > 0
    assert m.wte.weight.grad is not None


def test_ce_chunk_gives_the_same_loss():
    x, y = batch()
    a, b = model(2, seed=2), model(2, seed=2, ce_chunk=7)
    la = a.forward_mtp(x, y)[1]
    lb = b.forward_mtp(x, y)[1]
    lc = model(2, seed=2, mtp_ce_chunk=5).forward_mtp(x, y)[1]                       # chunk only the heads' loss
    for u, v in zip(la, lc):
        torch.testing.assert_close(u.float(), v.float(), rtol=1e-6, atol=0)
    for u, v in zip(la, lb):                                                       # chunked CE sums in float32
        torch.testing.assert_close(u.float(), v.float(), rtol=1e-6, atol=0)


def test_depth_validation():
    with pytest.raises(ValueError, match='mtp_depth'):
        model(-1)
    m = model(3)
    x, y = batch()
    with pytest.raises(ValueError, match='depth'):
        m.forward_mtp(x[:, :3], y[:, :3])                                          # depth 3 needs T > 3


def test_counts_exclude_heads_and_report_them():
    a, b = model(0), model(2)
    assert b.counts()['total'] == a.counts()['total'] and b.counts()['norms'] == a.counts()['norms']
    assert b.counts()['mtp'] == sum(p.numel() for n, p in b.named_parameters() if n.startswith('mtp'))


def test_train_flops_by_hand():
    C, Vv, dff = 32, V, 64
    per_head = 6 * (6 * C * C + 3 * C * dff + C * Vv) + 12 * C * 1024                # proj 2C^2, qkv 3C^2, out C^2, SwiGLU 3 C d_ff
    for chunk, extra in ((0, 0), (7, 2 * C * Vv)):
        m = model(2, mtp_ce_chunk=chunk)
        n = m.counts()
        assert n['flops_per_token_train'] - n['flops_per_token'] == 2 * (per_head + extra)
    assert 'flops_per_token_train' not in model(0).counts()


def test_cost_guard_scales_mtp_runs_by_the_analytic_flop_ratio():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
    import cost_guard
    from moelab import experiments
    r = experiments.all_runs()
    assert cost_guard.mtp_slowdown(train.full_cfg(r['stable-ctl'])) == 1.0
    f1, f2 = (cost_guard.mtp_slowdown(train.full_cfg(r[n])) for n in ('mtp-d1', 'mtp-d2'))
    assert 1.5 < f1 < 1.65 and 2.1 < f2 < 2.2                                       # 1.57 and 2.14 with the chunked head loss


# ------------------------------------------------------------------ inside the training loop
@pytest.mark.integration
@pytest.mark.parametrize('opt', ['adamw', 'muon'])
def test_run_with_heads_logs_mtp_and_keeps_main_loss_separate(ci_env, f32, ci_cfg, opt):
    out = train.run(ci_cfg(name='m1', ffn='moe', mtp_depth=2, mtp_weight=0.3, optimizer=opt, mtp_ce_chunk=64), verbose=False)
    assert not out['diverged'] and out['steps'] == 20
    assert len(out['curve']['mtp']) == len(out['curve']['loss']) and all(v > 0 for v in out['curve']['mtp'])
    assert out['counts']['mtp'] > 0
    # the logged train loss and the eval loss are main-path losses: near ln(512) = 6.24, not main + weighted heads
    assert out['curve']['loss'][0] == pytest.approx(math.log(512), abs=0.6)


@pytest.mark.integration
def test_default_run_has_no_mtp_keys_and_is_unchanged(ci_env, f32, ci_cfg):
    a = train.run(ci_cfg(name='d0', ffn='moe'), verbose=False)
    b = train.run(ci_cfg(name='d1', ffn='moe', mtp_depth=0, mtp_weight=0.3), verbose=False)
    assert 'mtp' not in a['curve'] and 'mtp' not in a['counts']
    assert b['final_val'] == pytest.approx(a['final_val'], abs=1e-3) and b['curve']['loss'] == pytest.approx(a['curve']['loss'], abs=1e-3)


@pytest.mark.integration
def test_heads_do_not_change_what_the_first_step_sees(ci_env, f32, ci_cfg):
    """Same seed -> same trunk init; the first logged train loss is the main loss on the same batch, so equal."""
    a = train.run(ci_cfg(name='a0', ffn='moe', log_every=1), verbose=False)
    b = train.run(ci_cfg(name='b0', ffn='moe', log_every=1, mtp_depth=2), verbose=False)
    assert b['curve']['loss'][0] == pytest.approx(a['curve']['loss'][0], abs=1e-3)


@pytest.mark.integration
def test_bad_weight_or_depth_rejected(ci_env, f32, ci_cfg):
    with pytest.raises(ValueError, match='mtp_weight'):
        train.run(ci_cfg(name='w0', mtp_depth=1, mtp_weight=0.0), verbose=False)
    with pytest.raises(ValueError, match='mtp_depth'):
        train.run(ci_cfg(name='w1', mtp_depth=-1), verbose=False)


def test_mtp_arms_registered():
    from moelab import arms, experiments
    r = experiments.all_runs()
    w = arms.waves()
    assert set(w['mtp']) <= set(r)
    for n in w['mtp']:
        assert r[n]['mtp_depth'] >= 1 and r[n]['mtp_weight'] > 0
        assert r[n]['balance'] == r['stable-ctl']['balance'] and r[n]['tokens'] == r['stable-ctl']['tokens']
        assert r[n]['mtp_ce_chunk'] == 4096 and r[n].get('ce_chunk', 0) == 0           # head loss chunked, main loss as in the control
