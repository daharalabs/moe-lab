"""Multi-token prediction (MTP) as an optional auxiliary loss (Gloeckle et al. 2404.19737; DeepSeek-V3 section 2.2).

``mtp_depth = D`` (0 = off, nothing is built) adds D small heads.  Head k (1-based) sees, at position i, the hidden state
of depth k-1 at i (depth 0 = the trunk's final hidden state) and the embedding of token t_{i+k}, and predicts
t_{i+k+1}:

    h_k = RMSNorm_out( Block( proj( [ RMSNorm(h_{k-1}) ; RMSNorm(Emb(t_{i+k})) ] ) ) )    Block = causal attention + dense SwiGLU

The embedding and the output projection are the trunk's own (tied), as in DeepSeek-V3.  The trunk applies ``ln_f`` before
the tied matrix; each head has its own final RMSNorm (``norm_out``) for the same reason, so the raw residual stream never
meets the output matrix.  ``h_k`` (normed) is what the next head receives and what is projected to the logits.  The training loss is

    L = L_main + aux + mtp_weight * (1/D) * sum_k L_mtp,k

The heads exist for training only.  They never enter ``GPT.forward`` (so the evaluation loss, the generation path and the
logged train loss are the main loss, bit for bit).  The head's block is always a plain dense block, whatever the trunk
uses (MoE routers, Mixture-of-Depths blocks), and the monitoring metrics (``monitoring.py``) do not observe it.  Their parameters are reported separately in ``counts()['mtp']`` and
their training cost in ``counts()['flops_per_token_train']`` (both only when ``mtp_depth > 0``).

Two things to know when reading a run.  The gradient norm that is logged (``gnorm``) and clipped is taken over ALL
parameters, so the MTP heads' gradients are in it and a head can change how much the trunk is clipped.  And the heads add
activation memory: each head's logits are one more ``batch x seq x vocab`` fp32 tensor unless ``ce_chunk`` is set.
"""
from __future__ import annotations

import dataclasses

import torch
import torch.nn as nn


def shift(targets, k: int):
    """Inputs and targets of depth ``k`` from the main targets ``y`` (y_i = t_{i+1}), both ``[B, T-k]``:
    the head embeds ``y[:, k-1:T-1]`` (= t_{i+k}) and predicts ``y[:, k:]`` (= t_{i+k+1})."""
    T = targets.size(1)
    if not 1 <= k < T:
        raise ValueError(f'depth {k} needs 1 <= depth < sequence length {T}')
    return targets[:, k - 1:T - 1], targets[:, k:]


def combine(main, losses, weight):
    """Total training loss: main + weight * mean of the per-depth MTP losses."""
    if not losses:
        return main
    return main + weight * torch.stack(list(losses)).mean()


class MTPHead(nn.Module):
    def __init__(s, cfg, rotary):
        super().__init__()
        from .model import Block
        C = cfg.width
        s.norm_h, s.norm_e = nn.RMSNorm(C), nn.RMSNorm(C)
        s.proj = nn.Linear(2 * C, C, bias=False)
        s.block = Block(dataclasses.replace(cfg, ffn='dense', mtp_depth=0, mod_capacity=0.0), rotary, 0)
        s.norm_out = nn.RMSNorm(C)

    def forward(s, h, emb):
        return s.norm_out(s.block(s.proj(torch.cat((s.norm_h(h), s.norm_e(emb)), dim=-1))))
