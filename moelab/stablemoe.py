"""StableMoE's second stage (freeze the router) and the routing-fluctuation metric (Dai et al., 2204.08396).

**Freeze.**  ``router_freeze_tokens = N`` (a training-run key, 0 = off): the router weights of every MoE layer are
updated for the first ``ceil(N / tokens_per_step)`` steps of the run and never again.  The switch is a Python-side
step counter (no device sync).  The router stops receiving a gradient (``requires_grad`` off, ``.grad`` None, so the
optimiser skips it and no weight decay or momentum touches it).  ``router_freeze_bias`` (default True) freezes the
selection-only bias / quantile thresholds with it, so the whole routing function is fixed; False keeps
auxiliary-loss-free balancing alive after the switch.

The frozen state (``requires_grad``, the bias freeze) is a property of the running process and is NOT written to
checkpoints: a checkpoint saved after the switch holds the frozen weights, but loading it gives an ordinary trainable
model, and resuming a frozen run needs ``router_freeze_tokens`` set again so the freeze re-applies at its first step.

What is NOT fixed: the router's *input* is the hidden state, which keeps changing while the trunk trains, so
the chosen experts can still move after the freeze (only the router's weights are frozen).  The paper gets a
fluctuation of exactly zero in stage 2 from a distilled router that reads the word embedding only; moe-lab does not
implement that distillation stage.  ``routing_fluctuation`` measures how much routing still moves.

**Fluctuation.**  For two probe batches routed at two checkpoints (``train.route_probe``: uint8 ``[layers, tokens, k]``):

    set  mode   share of tokens whose SET of k experts changed (order inside the top-k ignored)
    slot mode   mean over tokens of  1 - |A ∩ B| / k   (the share of a token's experts that were replaced)

For k = 1 the two coincide with the paper's "fraction of tokens whose target expert changed".
"""
from __future__ import annotations

import math

import numpy as np


def freeze_step(freeze_tokens: int, tokens_per_step: int):
    """First step (0-based) at which the router is frozen, or None when the feature is off."""
    if freeze_tokens <= 0:
        return None
    return math.ceil(freeze_tokens / tokens_per_step)


def freeze_routers(model, freeze_bias: bool = True) -> int:
    """Freeze the router of every MoE layer of ``model``; returns how many layers were frozen."""
    moes = model.moes()
    for m in moes:
        m.freeze_routing(freeze_bias=freeze_bias)
    return len(moes)


def routing_fluctuation(a, b, mode: str = 'set'):
    """Fraction of tokens whose routing differs between two probes.

    a, b: integer arrays ``[..., N, k]`` of chosen experts (same shape).  Returns a float for ``[N, k]`` input, or an
    array over the leading dimension for ``[L, N, k]`` input."""
    if mode not in ('set', 'slot'):
        raise ValueError(f"mode must be 'set' or 'slot', got {mode!r}")
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim < 2:
        raise ValueError(f'probes must have the same shape [..., tokens, k], got {a.shape} and {b.shape}')
    if mode == 'set':
        changed = (np.sort(a, -1) != np.sort(b, -1)).any(-1)                         # [..., N]
        out = changed.mean(-1)
    else:
        k = a.shape[-1]
        kept = (a[..., :, None] == b[..., None, :]).any(-1).sum(-1)                  # |A ∩ B| for distinct experts
        out = (1.0 - kept / k).mean(-1)
    return float(out) if out.ndim == 0 else out


def churn_from_trace(path, mode: str = 'set'):
    """``churn_series`` of a ``traces/<run>.npz`` written by a ``trace=True`` run (keys ``tokens``, ``idx``): returns
    ``(tokens[1:], [T-1, L] array)``.  Lets an existing run (for example the ``bal-bias`` control, same recipe and eval
    schedule as the arms) provide a fluctuation curve without a rerun."""
    z = np.load(path)
    return z['tokens'][1:], churn_series(z['idx'], mode)


def churn_series(idx, mode: str = 'set'):
    """Fluctuation between consecutive probes: ``idx`` is ``[T, L, N, k]``; returns ``[T-1, L]``."""
    idx = np.asarray(idx)
    if idx.shape[0] < 2:
        return np.zeros((0, idx.shape[1]))
    return np.stack([routing_fluctuation(idx[i], idx[i + 1], mode) for i in range(idx.shape[0] - 1)])
