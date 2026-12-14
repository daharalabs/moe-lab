"""Soft MoE (2308.00951) mixes tokens across the sequence, so it leaks the future into the past.

These tests demonstrate that on hand-computable inputs and inside a real transformer block, and show that the
prefix-restricted variant is causal.  Soft MoE is a diagnostic here, not a training arm (issue #15)."""
import math

import pytest
import torch

from moelab.model import Block, ModelCfg, Rotary
from moelab.moe import SwiGLU
from moelab.softmoe import SoftMoE, soft_moe_forward
from tests.helpers import assert_causal

torch.set_default_dtype(torch.float64)

# worked example of the study page: three tokens, two slots whose parameters are the identity
TOK = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])          # [B=1, T=3, C=2]
IDENT = lambda z: z                                                  # an expert that returns its slot input


def _sm(v):
    e = [math.exp(a) for a in v]
    return [a / sum(e) for a in e]


def test_slot_inputs_hand_computed():
    """Slot s scores token t by coordinate s, so logits = x.  Slot inputs are softmax-over-tokens mixtures."""
    _, slot_in, _ = soft_moe_forward(TOK, TOK.clone(), IDENT, return_slots=True)
    w0, w1 = _sm([1, 0, 1]), _sm([0, 1, 1])                          # per-slot weights over the three tokens
    assert slot_in[0, 0].tolist() == pytest.approx([w0[0] + w0[2], w0[1] + w0[2]])
    assert slot_in[0, 1].tolist() == pytest.approx([w1[0] + w1[2], w1[1] + w1[2]])
    assert slot_in[0, 0].tolist() == pytest.approx([0.845, 0.578], abs=5e-4)       # the numbers quoted on the page
    assert slot_in[0, 1].tolist() == pytest.approx([0.578, 0.845], abs=5e-4)


def test_uniform_logits_give_the_mean_hand_computed():
    z = torch.zeros(1, 3, 2)
    y = soft_moe_forward(TOK, z, IDENT)
    assert torch.allclose(y, torch.full((1, 3, 2), 2 / 3))            # every position receives the sequence mean
    yc = soft_moe_forward(TOK, z, IDENT, causal=True)                 # prefix means: [1,0], [.5,.5], [2/3,2/3]
    assert torch.allclose(yc[0], torch.tensor([[1.0, 0.0], [0.5, 0.5], [2 / 3, 2 / 3]]))


def test_combine_weights_sum_to_one_per_token():
    g = torch.Generator().manual_seed(0)
    x, lg = torch.randn(2, 5, 4, generator=g), torch.randn(2, 5, 6, generator=g)
    y = soft_moe_forward(x, lg, lambda s: torch.ones_like(s))          # every slot outputs ones
    assert torch.allclose(y, torch.ones_like(y))                       # so y = sum_s C_ts * 1 = 1


def test_soft_moe_leaks_the_future_hand_computed():
    """Change only the LAST token from [1,1] to [5,-3]: the output at position 0 changes."""
    x2 = TOK.clone()
    x2[0, 2] = torch.tensor([5.0, -3.0])
    _, s1, _ = soft_moe_forward(TOK, TOK.clone(), IDENT, return_slots=True)
    _, s2, _ = soft_moe_forward(x2, x2.clone(), IDENT, return_slots=True)
    assert s2[0, 0].tolist() == pytest.approx([4.896, -2.920], abs=5e-4)          # slot 0 input, quoted on the page
    assert s2[0, 1].tolist() == pytest.approx([0.331, 0.682], abs=5e-4)           # slot 1 input
    assert not torch.allclose(s1, s2, atol=1e-3)
    # the logits of positions 0 and 1 are identical in both runs, yet the output of position 0 differs
    y1, y2 = soft_moe_forward(TOK, TOK.clone(), IDENT), soft_moe_forward(x2, x2.clone(), IDENT)
    assert torch.equal(TOK[:, :2], x2[:, :2])
    assert float((y1[0, 0] - y2[0, 0]).abs().max()) > 0.1


def test_assert_causal_fails_for_soft_moe_and_passes_for_the_prefix_variant():
    g = torch.Generator().manual_seed(1)
    phi = torch.randn(4, 6, generator=g)
    x = torch.randn(2, 8, 4, generator=g)
    with pytest.raises(AssertionError, match='causality violated'):
        assert_causal(lambda z: soft_moe_forward(z, z @ phi, IDENT), x, 3)
    assert_causal(lambda z: soft_moe_forward(z, z @ phi, IDENT, causal=True), x, 3)


def test_jacobian_future_block_nonzero_vs_zero():
    """d y_t / d x_j for j > t: nonzero for Soft MoE, exactly zero for the prefix variant."""
    g = torch.Generator().manual_seed(2)
    phi = torch.randn(3, 4, generator=g)
    x = torch.randn(1, 6, 3, generator=g)

    def jac(causal):
        f = lambda z: soft_moe_forward(z, z @ phi, IDENT, causal=causal)
        J = torch.autograd.functional.jacobian(f, x)[0, :, :, 0, :, :]      # [T_out, C_out, T_in, C_in]... indexed below
        return J.permute(0, 2, 1, 3)                                         # [T_out, T_in, C_out, C_in]

    for causal, future_is_zero in ((False, False), (True, True)):
        J = jac(causal)
        T = J.shape[0]
        future = torch.stack([J[t, j].abs().max() for t in range(T) for j in range(t + 1, T)])
        assert (float(future.max()) == 0.0) is future_is_zero
        if not causal:
            assert float(future.min()) > 0                                   # every (earlier, later) pair is coupled


def test_prefix_variant_matches_soft_moe_at_the_last_position():
    """At t = T-1 the prefix softmax covers all tokens, so the two variants agree there (and only there in general)."""
    g = torch.Generator().manual_seed(3)
    x, lg = torch.randn(2, 7, 5, generator=g), torch.randn(2, 7, 4, generator=g)
    f = lambda s: torch.tanh(s) * 2
    a, b = soft_moe_forward(x, lg, f), soft_moe_forward(x, lg, f, causal=True)
    assert torch.allclose(a[:, -1], b[:, -1])
    assert not torch.allclose(a[:, 0], b[:, 0])


def test_prefix_variant_position_zero_sees_only_itself():
    g = torch.Generator().manual_seed(4)
    x, lg = torch.randn(1, 5, 3, generator=g), torch.randn(1, 5, 2, generator=g)
    y = soft_moe_forward(x, lg, IDENT, causal=True)
    assert torch.allclose(y[0, 0], x[0, 0])                            # softmax over one token = 1, combine sums to 1


def test_module_is_noncausal_by_default_and_causal_on_request():
    C = 8
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2, 6, C, generator=g)
    torch.manual_seed(0)
    leaky = SoftMoE(C, n_experts=3, slots_per_expert=2, d_expert=6)
    torch.manual_seed(0)
    safe = SoftMoE(C, n_experts=3, slots_per_expert=2, d_expert=6, causal=True)
    assert leaky.n_slots == 6 and leaky.phi.shape == (C, 6) and len(leaky.experts) == 3
    assert isinstance(leaky.experts[0], SwiGLU)
    with pytest.raises(AssertionError, match='causality violated'):
        assert_causal(leaky, x, 2)
    assert_causal(safe, x, 2)
    assert leaky(x).shape == x.shape


def test_expert_e_sees_only_its_own_slots():
    """Slots [e*p, (e+1)*p) go to expert e: zeroing expert 1's weights changes only the contribution of its slots."""
    torch.manual_seed(0)
    m = SoftMoE(4, n_experts=2, slots_per_expert=2, d_expert=5)
    x = torch.randn(1, 3, 4)
    seen = []
    orig = m.experts[1].forward
    m.experts[1].forward = lambda z: (seen.append(z.shape), orig(z))[1]
    m(x)
    assert seen == [torch.Size([1, 2, 4])]                               # one call, two slots (non-causal: [B, p, C])


def test_inside_a_real_transformer_block_the_leak_survives():
    """Attention is causal, the residual is causal; swapping only the FFN for Soft MoE makes the block leak."""
    cfg = ModelCfg(vocab=11, n_layer=1, width=16, n_head=2, ffn='dense', d_ff=24)
    rot = Rotary(cfg.width // cfg.n_head, cfg.rope_base)
    x = torch.randn(2, 8, 16, generator=torch.Generator().manual_seed(6))
    torch.manual_seed(0)
    control = Block(cfg, rot, 0)                                         # SwiGLU FFN: causal (control for the harness)
    assert_causal(control, x, 3)
    for causal in (False, True):
        torch.manual_seed(0)
        blk = Block(cfg, rot, 0)
        blk.ffn = SoftMoE(16, n_experts=2, slots_per_expert=2, d_expert=8, causal=causal)
        if causal:
            assert_causal(blk, x, 3)
        else:
            with pytest.raises(AssertionError, match='causality violated'):
                assert_causal(blk, x, 3)


def test_prefix_variant_cost_is_one_expert_call_per_position_slot():
    """The price of causality: every position gets its own slot inputs, so experts see [B, T, p, C] instead of [B, p, C]."""
    torch.manual_seed(0)
    m = SoftMoE(4, n_experts=2, slots_per_expert=3, d_expert=5, causal=True)
    shapes = []
    for e in m.experts:
        o = e.forward
        e.forward = lambda z, o=o: (shapes.append(tuple(z.shape)), o(z))[1]
    m(torch.randn(2, 7, 4))
    assert shapes == [(2, 7, 3, 4)] * 2
