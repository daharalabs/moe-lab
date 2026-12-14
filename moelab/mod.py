"""Mixture-of-Depths routing (2404.02258): a block processes only a fixed fraction of the tokens of each sequence.

A MoD block has a small linear *router* that gives every token a scalar score ``r``.  In training the top-k tokens of
each sequence (k = ``mod_k(T, capacity)``, capacity 12.5% -> 128 of 1,024) go through attention + FFN; the others are
copied through the residual stream unchanged.  The block's output for a processed token is added as ``r * f(x)``, which
is the only path along which the router receives gradient (the top-k itself is not differentiable).

**Causality.**  Choosing the top-k of a sequence needs the whole sequence, so a token's route depends on later tokens.
That is fine for training with teacher forcing but cannot be used to generate.  Section 3.5 of the paper gives two causal
substitutes, both implemented here and chosen with ``eval_mode``:

    'predictor'  a small MLP that sees the same input as the router (stop-gradient) and is trained with a binary
                 cross-entropy to predict "was this token in the top-k?"; at evaluation a token is processed when its
                 logit is > 0.  Every decision depends on that token's own hidden state only.
    'threshold'  a token is processed when its router score exceeds ``thr``, an EMA (over training steps) of the
                 boundary between the k-th and (k+1)-th largest score.  No extra parameters.
    'topk'       the training rule, kept as a NON-causal oracle: comparing it with the other two on the same tokens makes
                 the train/eval mismatch measurable (``read_stats``: precision / recall / fraction processed per layer).

**Loss bookkeeping.**  The predictor's BCE is returned through ``GPT.aux_loss()``, so the logged ``aux`` of a MoD run includes it
(summed over MoD blocks, next to any MoE balance loss) and the global gradient-norm clip sees the predictor's gradients too;
the BCE alone is logged as ``mod_bce`` / ``row['mod']``.  It cannot change any other weight (stop-gradient input).

Everything here is tensor arithmetic with no host synchronisation; ``read_stats`` is the one place that copies to the
host and is meant for log steps.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

EVAL_MODES = ('predictor', 'threshold', 'topk')


def mod_k(T: int, capacity: float) -> int:
    """Tokens a MoD block processes in a sequence of length T: floor(capacity * T), at least 1 and at most T."""
    return max(1, min(T, int(capacity * T + 1e-9)))


def select_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest scores per row of [B, T], in ascending POSITION order (so causal attention among the
    gathered tokens equals causal attention among those tokens in the original sequence)."""
    return scores.topk(k, dim=-1).indices.sort(dim=-1).values


def mask_of(idx: torch.Tensor, T: int) -> torch.Tensor:
    return torch.zeros(idx.shape[0], T, dtype=torch.bool, device=idx.device).scatter(1, idx, True)


class MoDRouting(nn.Module):
    """Router + causal predictor + threshold EMA + statistics of one MoD block."""

    N_STATS = 9      # n, bce, pred_acc, gate, pred_pos | eval: tokens, chosen, true positives, oracle chosen

    def __init__(s, C: int, capacity: float, eval_mode: str = 'predictor', layer: int = 0):
        super().__init__()
        s.capacity, s.eval_mode = capacity, eval_mode
        hid = max(8, C // 4)
        # The weights are drawn from a local generator seeded by (run seed, layer), and the global CPU RNG state is restored
        # after the modules are built: building a MoD block must not shift the random numbers every other weight of the model
        # receives, so a MoD run and its baseline share their initialisation.  (No manual_seed: that would reseed CUDA too.)
        g = torch.Generator().manual_seed(torch.initial_seed() + 1000 + layer)
        with torch.random.fork_rng(devices=[]):
            s.router = nn.Linear(C, 1, bias=False)                   # r = w . ln1(x)
            # named router_* so that Muon (which skips every tensor with 'router' in its name) leaves them to AdamW
            s.router_pred = nn.Sequential(nn.Linear(C, hid), nn.GELU(), nn.Linear(hid, 1))
        for m in (s.router, s.router_pred[0], s.router_pred[2]):
            nn.init.normal_(m.weight, std=0.02, generator=g)
        nn.init.zeros_(s.router_pred[0].bias)
        nn.init.zeros_(s.router_pred[2].bias)
        s.register_buffer('thr', torch.zeros(()))                    # EMA of the top-k boundary (persistent: eval needs it)
        s.register_buffer('thr_n', torch.zeros(()))
        s.register_buffer('stats', torch.zeros(s.N_STATS), persistent=False)
        s.aux = torch.zeros(())

    # ------------------------------------------------------------------ scores
    @staticmethod
    def _fp(m, h):
        """Run m in the parameters' own precision, outside autocast: a score is a ranking, not a bf16 matmul."""
        ctx = torch.autocast(h.device.type, enabled=False) if h.device.type in ('cpu', 'cuda') else contextlib.nullcontext()
        with ctx:
            return m(h.to(next(m.parameters()).dtype)).squeeze(-1)

    def score(s, h):
        return s._fp(s.router, h)

    def predict(s, h):
        return s._fp(s.router_pred, h)

    # ------------------------------------------------------------------ selection
    def select(s, h):
        """h: [B, T, C] (the block's normalised input).  Returns ``(scores [B, T], idx [B, k] or None, mask [B, T] or None)``;
        ``idx`` for the fixed-capacity paths (training, eval_mode 'topk'), ``mask`` for the per-token causal paths."""
        T = h.shape[1]
        k = mod_k(T, s.capacity)
        sc = s.score(h)
        if s.training:
            idx = select_topk(sc.detach(), k)
            s._train_update(h, sc, idx, k, T)
            return sc, idx, None
        if s.eval_mode == 'topk':
            return sc, select_topk(sc, k), None
        mask = s.predict(h) > 0 if s.eval_mode == 'predictor' else sc > s.thr.to(sc.dtype)
        s._eval_update(mask, sc, k)
        return sc, None, mask

    def _train_update(s, h, sc, idx, k, T):
        logit = s.predict(h.detach())                                # stop-gradient: the predictor never changes the model
        target = torch.zeros_like(logit).scatter(1, idx, 1.0)
        s.aux = F.binary_cross_entropy_with_logits(logit, target)
        with torch.no_grad():
            pos = logit > 0
            acc = (pos == (target > 0.5)).to(s.stats.dtype).mean()
            gate = sc.gather(1, idx).to(s.stats.dtype).mean()
            vals = sc.detach().topk(min(k + 1, T), dim=-1).values
            edge = (vals[:, k - 1] + vals[:, k]) / 2 if k < T else vals[:, k - 1]
            s.thr_n += 1
            s.thr += (edge.mean().to(s.thr.dtype) - s.thr) * torch.clamp(1.0 / s.thr_n, min=0.01)
            s.stats += torch.stack([torch.ones_like(acc), s.aux.detach().to(s.stats.dtype), acc, gate,
                                    pos.to(s.stats.dtype).mean(), *[torch.zeros_like(acc)] * 4])

    @torch.no_grad()
    def _eval_update(s, mask, sc, k):
        B, T = mask.shape
        oracle = mask_of(select_topk(sc, k), T)
        d = s.stats.dtype
        s.stats[5:] += torch.stack([torch.full((), B * T, dtype=d, device=mask.device), mask.sum().to(d),
                                    (mask & oracle).sum().to(d), oracle.sum().to(d)])

    # ------------------------------------------------------------------ reporting
    @torch.no_grad()
    def read_stats(s, reset=True, eval_only=False):
        """Host copy; call at log / evaluation steps only.  ``eval_only`` resets just the evaluation counters, so an
        evaluation in the middle of a logging window does not discard the training statistics gathered so far."""
        v = s.stats.tolist()
        n = max(v[0], 1.0)
        out = {'bce': v[1] / n, 'pred_acc': v[2] / n, 'gate': v[3] / n, 'pred_pos': v[4] / n, 'thr': float(s.thr),
               'eval_frac': v[6] / v[5] if v[5] else None,
               'eval_precision': v[7] / v[6] if v[6] else None,
               'eval_recall': v[7] / v[8] if v[8] else None}
        if reset:
            (s.stats[5:] if eval_only else s.stats).zero_()
        return out
