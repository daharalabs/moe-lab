"""Soft MoE (From Sparse to Soft Mixtures of Experts, 2308.00951): a reference implementation for causality tests.

NOT a training arm and NOT wired into ``GPT``.  The plain version mixes tokens across the whole sequence, so it
CANNOT be used in a causal language model: the output at position t depends on tokens after t (tests/unit/
test_soft_moe.py demonstrates it).  The paper lists this as a limitation (section 6, "Auto-regressive decoding").

    logits   L = X Phi                       [T, S]   token-slot affinities, S = n_experts * slots_per_expert
    dispatch D = softmax over TOKENS of L    [T, S]   column s sums to 1: slot input X~_s = sum_t D_ts x_t
    combine  C = softmax over SLOTS of L     [T, S]   row t sums to 1:    y_t = sum_s C_ts Y~_s,  Y~_s = expert(X~_s)

Expert e processes slots [e*p, (e+1)*p).  The paper's l2 normalisation of X and Phi (with a learnable scale) is left out.

``causal=True`` is a diagnostic, prefix-restricted variant, written here only to show what restoring causality costs:
position t gets its OWN slot inputs, a softmax over tokens j <= t only, and its output uses only those.  Nothing after t
reaches t, so the layer is causal, but experts now run on [T, S] slot inputs instead of [S] (T times the expert FLOPs of
the plain version, S/k times those of a top-k MoE) and the memory for the dispatch weights is T x T x S.  Slot inputs of
different positions are different vectors, so there is no batching of tokens per expert as in a sparse MoE.  This
is the obvious causal mask applied to the dispatch softmax (the paper itself suggests causal masks and warns about
correlations between token and slot indices); no claim is made that it trains well, and it is not trained here.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .moe import SwiGLU


def soft_moe_forward(x, logits, expert_fn, causal=False, return_slots=False):
    """x [B, T, C], logits [B, T, S], ``expert_fn`` maps slot inputs [..., S, C] to slot outputs [..., S, C].

    Returns y [B, T, C]; with ``return_slots`` also the slot inputs and outputs.  Slot inputs are [B, S, C] for the
    plain version and [B, T, S, C] (one set per position) for ``causal=True``."""
    comb = logits.softmax(-1)                                                  # over slots, per token
    if not causal:
        disp = logits.softmax(1)                                               # over tokens, per slot (sees ALL positions)
        slot_in = torch.einsum('bts,btc->bsc', disp, x)
        slot_out = expert_fn(slot_in)
        y = torch.einsum('bts,bsc->btc', comb, slot_out)
    else:
        T = x.shape[1]
        j_after_t = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)     # [t, j]: True where j > t
        lg = logits[:, None].expand(-1, T, -1, -1).masked_fill(j_after_t[None, :, :, None], float('-inf'))   # [B, t, j, S]
        disp = lg.softmax(2)                                                   # over tokens j <= t only
        slot_in = torch.einsum('btjs,bjc->btsc', disp, x)
        slot_out = expert_fn(slot_in)
        y = torch.einsum('bts,btsc->btc', comb, slot_out)
    return (y, slot_in, slot_out) if return_slots else y


class SoftMoE(nn.Module):
    """Soft MoE feed-forward layer with SwiGLU experts (see the module docstring: reference / diagnostic only)."""

    def __init__(s, C, n_experts, slots_per_expert, d_expert, causal=False):
        super().__init__()
        s.n_experts, s.p, s.causal = n_experts, slots_per_expert, causal
        s.n_slots = n_experts * slots_per_expert
        s.phi = nn.Parameter(torch.randn(C, s.n_slots) * C ** -0.5)
        s.experts = nn.ModuleList(SwiGLU(C, d_expert) for _ in range(n_experts))

    def _experts(s, slots):
        p = s.p
        return torch.cat([e(slots[..., i * p:(i + 1) * p, :]) for i, e in enumerate(s.experts)], dim=-2)

    def forward(s, x):
        return soft_moe_forward(x, x @ s.phi.to(x.dtype), s._experts, causal=s.causal)
