import torch
from moelab.moe import MoE, MoECfg, _switch_loss


def _m(w, E=8, k=2):
    c = MoECfg(n_experts=E, top_k=k, d_expert=8, score='softmax', balance='aux', aux_alpha=1.0, seq_aux=0.0,
               aux_window=w)
    return MoE(16, c)


def _inputs(N=32, E=8, k=2, seed=0, req=False):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(N, E, generator=g)
    P = torch.softmax(logits, -1).requires_grad_(req)
    idx = logits.topk(k, -1).indices
    return P, idx


def test_window1_equals_switch_loss():
    m = _m(1)
    P, idx = _inputs()
    a = m.balance_loss(P.log(), P, idx, 4, 8)
    ref = _switch_loss(P.reshape(1, -1, 8), idx.reshape(1, -1, 2), 8, 2)
    assert torch.allclose(a, ref)


def test_window_uses_history_counts():
    m = _m(3)
    m.hist = torch.zeros(2, 8)
    m.hist[0, 0] = 10.
    m.hist[1, 1] = 6.
    P, idx = _inputs(N=4)
    cur = torch.bincount(idx.reshape(-1), minlength=8).float()
    f = (cur + torch.tensor([10., 6, 0, 0, 0, 0, 0, 0])) / (cur.sum() + 16)
    want = 8 * (f * P.mean(0)).sum()
    got = m.balance_loss(P.log(), P, idx, 1, 4)
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.equal(m.hist[1], cur) and m.hist[0, 1] == 6.     # shifted, newest last


def test_window_grad_only_through_P():
    m = _m(4)
    m.hist = torch.rand(3, 8) * 10
    P, idx = _inputs(req=True)
    loss = m.balance_loss(P.log(), P, idx, 4, 8)
    (gP,) = torch.autograd.grad(loss, P)
    assert gP.abs().sum() > 0 and not m.hist.requires_grad


def test_grad_matches_hand_formula():
    m = _m(2)
    old = torch.rand(1, 8) * 5
    m.hist = old.clone()
    P, idx = _inputs(N=16, req=True)
    cur = torch.bincount(idx.reshape(-1), minlength=8).float()
    f = (cur + old[0]) / (cur.sum() + old.sum())
    (gP,) = torch.autograd.grad(m.balance_loss(P.log(), P, idx, 1, 16), P)
    assert torch.allclose(gP, (8 * f / 16).expand(16, 8), atol=1e-6)


def test_no_history_update_in_eval():
    m = _m(3).eval()
    m.hist = torch.rand(2, 8)
    before = m.hist.clone()
    P, idx = _inputs()
    m.balance_loss(P.log(), P, idx, 4, 8)
    assert torch.equal(m.hist, before)


def test_history_not_persistent_and_arms_registered():
    assert 'hist' not in _m(3).state_dict()
    from moelab import arms
    assert set(arms.runs()) >= {'bal-gb-w8', 'bal-gb-w64', 'bal-gb-w8-s1', 'bal-gb-w64-s1'}
    assert arms.waves()['gb']


def test_train_defaults_cover_aux_window():
    from moelab import train
    assert train.DEFAULTS['aux_window'] == 1


def test_load_fractions_are_float32_under_a_bf16_router(f32):
    """With router_fp32=False the scores are bf16.  Counts above 256 are not exact in bf16 (8 significant bits), so f must be
    formed in float32: here 301 tokens to one expert out of 2,000 assignments would be rounded in bf16."""
    m = _m(2)
    m.hist = torch.zeros(1, 8)
    m.hist[0, 3] = 301.
    N, E, k = 1000, 8, 2
    idx = torch.zeros(N, k, dtype=torch.long)
    idx[:, 1] = torch.arange(N) % 7 + 1                           # expert 0 gets 1000, experts 1..7 about 143 each
    P = torch.softmax(torch.randn(N, E, generator=torch.Generator().manual_seed(5)), -1).bfloat16()
    cur = torch.bincount(idx.reshape(-1), minlength=E).float()
    assert cur[0] == 1000 and (cur.max() > 256)
    f = (cur + m.hist[0]) / (cur.sum() + m.hist.sum())
    want = E * (f * P.mean(0).float()).sum()
    bf = torch.bfloat16                                          # what counting in the scores' dtype would have produced
    f_lossy = (cur.to(bf) + m.hist.sum(0).to(bf)) / (cur.sum().to(bf) + m.hist.sum().to(bf))
    assert not torch.allclose(f_lossy.float(), f, rtol=1e-4)     # the rounding is real: 301 -> 300 or 302, 2,301 -> 2,304
    got = m.balance_loss(P.float().log(), P, idx, 1, N)
    assert got.dtype == torch.float32 and torch.allclose(got, want, rtol=1e-6)


def test_float32_and_float64_results_unchanged_by_the_dtype_rule():
    """The default router is fp32 (scores fp32 or fp64): the windowed loss keeps the dtype of the scores, as before."""
    for dt in (torch.float32, torch.float64):
        m = _m(3)
        m.hist = torch.rand(2, 8).to(dt) * 10
        P, idx = _inputs(N=16)
        P = P.to(dt)
        cur = torch.bincount(idx.reshape(-1), minlength=8).to(dt)
        f = (cur + m.hist.sum(0).to(dt)) / (cur.sum() + m.hist.sum().to(dt))       # before the call: it shifts the history
        out = m.balance_loss(P.log(), P, idx, 1, 16)
        assert out.dtype == dt and torch.equal(out, 8 * (f * P.mean(0)).sum())


def test_aux_scope_is_ignored_when_the_window_is_on():
    """Documented behaviour: aux_window > 1 counts load over the window and does not look at aux_scope."""
    P, idx = _inputs(N=32)
    outs = []
    for scope in (0, 2):
        m = _m(3)
        m.c.aux_scope = scope
        m.hist = torch.full((2, 8), 3.0)
        outs.append(m.balance_loss(P.log(), P, idx, 4, 8))
    assert torch.equal(outs[0], outs[1])


def test_history_is_not_saved_so_a_resumed_run_starts_with_a_shortened_window():
    """hist is a non-persistent buffer: a run resumed from a checkpoint starts with zeros, so its first pass counts load over
    one forward pass only (the same as W=1), the next over two, until the window of W passes is full again."""
    P, idx = _inputs(N=16)
    w1 = _m(1).balance_loss(P.log(), P, idx, 2, 8)
    m = _m(3)                                                   # a fresh (or resumed) module: history is all zeros
    first = m.balance_loss(P.log(), P, idx, 2, 8)
    assert torch.allclose(first, _switch_loss(P.reshape(1, -1, 8), idx.reshape(1, -1, 2), 8, 2)) and torch.allclose(first, w1)
    second = m.balance_loss(P.log(), P, idx, 2, 8)            # same batch again: f over two identical passes is unchanged
    assert torch.allclose(second, first)
    other = torch.zeros_like(idx)                               # a third pass with a different load: now f mixes three passes
    m.balance_loss(P.log(), P, other, 2, 8)
    assert m.hist[-1].sum() == other.numel() and m.hist[0].sum() == idx.numel()
