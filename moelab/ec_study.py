"""Expert choice: measuring the train/eval mismatch (issue #11).  Eval-only; nothing here changes training.

With ``router='expert_choice'`` the layer picks experts differently in the two modes:

    training   each expert takes its top-c tokens of the micro-batch: even load, ragged experts per token, NON-CAUSAL
    eval       token-choice top-k of the same scores with the same raw gate weights: causal, the path used when serving

The loss logged during training and every reported validation number use the eval path (the headline).  The functions below
quantify what that costs and what the leaky alternative would have shown, in the spirit of the Sinkhorn eval-path check:

    leak_fraction     share of past tokens whose experts change when only FUTURE tokens change (0 = causal)
    route_mismatch    overlap of the two selections, tokens with zero experts, the eval path's own balance, output difference
    leaky / loss_gap  validation loss on the eval path vs. with the training selection switched on (a footnote: it peeks at
                      the other tokens of the batch, so it is neither causal nor reproducible at batch size 1)
"""
from __future__ import annotations

import contextlib

import torch

from .moe import SENTINEL, MoE, assignments_to_padded, ec_capacity


def _sets(idx, width):
    """Per-token expert sets as sorted rows, padded with the sentinel to ``width`` columns."""
    out = torch.full((idx.shape[0], width), SENTINEL, dtype=torch.long, device=idx.device)
    out[:, :idx.shape[1]] = idx
    return out.sort(-1).values


def _route_sets(layer, xf):
    _, _, idx, _ = layer.route(xf)
    return idx


@torch.no_grad()
def leak_fraction(layer: MoE, x, t, seed=0):
    """Fraction of the positions <= t whose chosen expert set changes when the inputs at positions > t are perturbed.

    ``x`` is [B, T, C]; the layer is used in its current mode.  Expert choice in training mode leaks (the experts of an early
    token depend on how later tokens score); its eval path and every token-choice router give exactly 0."""
    B, T, C = x.shape
    g = torch.Generator().manual_seed(seed)
    x2 = x.clone()
    x2[:, t + 1:] = x[:, t + 1:] + 1 + torch.randn(x[:, t + 1:].shape, generator=g, dtype=x.dtype)
    a, b = _route_sets(layer, x.reshape(-1, C)), _route_sets(layer, x2.reshape(-1, C))
    width = max(a.shape[1], b.shape[1])
    a, b = _sets(a, width).view(B, T, width)[:, :t + 1], _sets(b, width).view(B, T, width)[:, :t + 1]
    return float((a != b).any(-1).double().mean())


@contextlib.contextmanager
def leaky(model):
    """Evaluate with the training (non-causal) expert-choice selection: every MoE layer of ``model`` gets ``ec_leaky``."""
    moes = model.moes()
    prev = [m.ec_leaky for m in moes]
    for m in moes:
        m.ec_leaky = True
    try:
        yield
    finally:
        for m, p in zip(moes, prev):
            m.ec_leaky = p


def _maxvio_dead(cnt):
    cnt = cnt.double()
    return float((cnt.max() - cnt.mean()) / cnt.mean().clamp_min(1e-9)), int((cnt == 0).sum())


@torch.no_grad()
def route_mismatch(layer: MoE, x):
    """How different are the training and the eval routing of an expert-choice layer on this batch?  ``x``: [B, T, C] or [N, C].

    n_tokens, capacity, train_assignments, eval_assignments   sizes (c tokens per expert; N*k eval assignments)
    jaccard                    |A and S| / |A or S| over (token, expert) pairs; A = expert-choice set, S = eval top-k set
    frac_train_in_eval         share of A that the eval path also picks;  frac_eval_in_train: share of S that A contains
    zero_expert_frac           share of tokens that get no expert in training (they are carried by the residual only)
    experts_per_token_mean/max, experts_per_token_hist   the ragged load per token in training (hist[i] = tokens with i experts)
    train_maxvio, train_dead   0 and 0 by construction
    eval_maxvio, eval_dead     the load the eval (serving) path actually has: the balance does not carry over by itself
    rel_output_diff            ||y_train_selection - y_eval_selection|| / ||y_train_selection|| for this layer
    The layer's mode and ``ec_leaky`` are restored."""
    if layer.c.router != 'expert_choice':
        raise ValueError("route_mismatch needs a layer with router='expert_choice'")
    was, leaky_was = layer.training, layer.ec_leaky
    c = layer.c
    E, k = c.n_experts, c.top_k
    x3 = x.unsqueeze(0) if x.dim() == 2 else x
    N = x3.shape[0] * x3.shape[1]
    xf = x3.reshape(N, -1)
    try:
        layer.eval()
        layer.ec_leaky = False
        _, scores = layer._router_scores(xf)
        tok, e, _ = layer.ec_assign(scores)                          # the training selection (direct: no mode switch needed)
        cap = ec_capacity(N, E, k, c.ec_capacity)
        _, _, idx_eval, _ = layer.route(xf)                          # eval mode: token choice
        A = set((tok * E + e).tolist())
        S = set((torch.arange(N).repeat_interleave(k) * E + idx_eval.reshape(-1)).tolist())
        inter = len(A & S)
        per_tok = torch.bincount(tok, minlength=N)
        hist = torch.bincount(per_tok).tolist()
        tr_vio, tr_dead = _maxvio_dead(torch.bincount(e, minlength=E))
        ev_vio, ev_dead = _maxvio_dead(torch.bincount(idx_eval.reshape(-1), minlength=E))
        y_eval = layer(x3)
        layer.ec_leaky = True
        y_train = layer(x3)
        den = float(y_train.norm())
        return {'n_tokens': N, 'capacity': cap, 'train_assignments': int(tok.numel()), 'eval_assignments': N * k,
                'jaccard': inter / len(A | S), 'frac_train_in_eval': inter / len(A), 'frac_eval_in_train': inter / len(S),
                'zero_expert_frac': float((per_tok == 0).double().mean()),
                'experts_per_token_mean': float(per_tok.double().mean()), 'experts_per_token_max': int(per_tok.max()),
                'experts_per_token_hist': hist, 'train_maxvio': tr_vio, 'train_dead': tr_dead,
                'eval_maxvio': ev_vio, 'eval_dead': ev_dead,
                'rel_output_diff': float((y_train - y_eval).norm()) / den if den > 0 else 0.0}
    finally:
        layer.ec_leaky = leaky_was
        layer.train(was)
        layer.read_stats(reset=True)
        layer.step_counts.zero_()


@torch.no_grad()
def loss_gap(model, x, y):
    """Loss of ``model`` on the eval path (the causal headline) and with the leaky training selection, on the same batch.

    Returns {'causal', 'leaky', 'gap' = leaky - causal}.  The leaky number depends on which other tokens share the batch;
    report it as a footnote.  The model's mode and the layers' running statistics are restored."""
    was = model.training
    try:
        model.eval()
        causal = float(model(x, y))
        with leaky(model):
            lk = float(model(x, y))
    finally:
        model.train(was)
        for m in model.moes():
            m.read_stats(reset=True)
            m.step_counts.zero_()
    return {'causal': causal, 'leaky': lk, 'gap': lk - causal}
