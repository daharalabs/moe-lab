"""Monitoring metrics (issue #23): pure functions, one formula each.

Every function here takes tensors or arrays and returns tensors, numbers or dicts.  Nothing reads a model, writes a
file or synchronises with the host, so each one is tested on a hand-computable float64 example
(``tests/unit/test_monitoring_metrics.py``).  ``moelab/monitoring.py`` collects them during training and
``docs/learn/monitoring-metrics.md`` explains how to read them.

Notation used in the docstrings.  A layer routes N tokens, each to k of E experts.
    c_e   = number of (token, expert) assignments that went to expert e        (sum_e c_e = N k)
    q_t   = the k selected gate weights of token t divided by their sum        (a distribution over k)
    mean  = N k / E, the load every expert would get under perfectly even routing

Items of issue #23 (handbook appendix A.1/A.2 and 3.x):  1 maxvio, maxvio_by_scope, summarize;  2 selected_weight_stats,
topk_mass;  3 param_norm, zero_fraction;  5 shared_routed_ratio;  6 topk_flip_rates;  7 segment_norm_sums,
expert_norm_ratios;  8 contiguous_placement, greedy_placement, rank_loads, rank_maxvio;  9 is_finite_scalar;  12 fanout;
13 uniform_reference, maxvio_noise_floor;  14 capacity_overflow.
"""
from __future__ import annotations

import math

import numpy as np
import torch

EPS = 1e-9


# ------------------------------------------------------------------ 1. load imbalance at three scopes
def maxvio(counts, eps=EPS):
    """MaxVio = (max_e c_e - mean_e c_e) / mean_e c_e, over the last dimension.

    0 means perfectly even; 1 means the busiest expert has twice the mean load; E - 1 means one expert took
    everything.  ``counts`` is [E] (one number) or [S, E] (one number per row, e.g. per sequence).  The denominator is
    clamped at ``eps`` so an empty layer returns 0 instead of nan."""
    c = counts.float() if not counts.dtype.is_floating_point else counts
    mean = c.mean(-1, keepdim=True)
    return ((c.max(-1, keepdim=True).values - mean) / mean.clamp_min(eps)).squeeze(-1)


def maxvio_by_scope(idx, B, T, E):
    """MaxVio of one forward call at two scopes.

    micro-batch: counts over all B*T tokens of the call          ->  one number, MaxVio(c)
    per sequence: counts over the T tokens of each sequence      ->  B numbers, MaxVio(c^(b)), b = 1..B
    ``idx`` is [B*T, k] (expert ids, sequences contiguous).  The per-sequence value is larger than the micro-batch
    value even for random routing because T k / E is small; compare against ``maxvio_noise_floor``."""
    k = idx.shape[-1]
    flat = idx.reshape(B, T * k)
    seq = torch.zeros(B, E, device=idx.device, dtype=torch.get_default_dtype())
    seq.scatter_add_(1, flat, torch.ones_like(flat, dtype=seq.dtype))
    return maxvio(seq.sum(0)), maxvio(seq)


def summarize(v):
    """(mean, p95, max) of a 1-D tensor.  p95 is the 95th percentile with linear interpolation between order
    statistics (``torch.quantile``): for the 11 values 0..10 it is 9.5."""
    v = v.reshape(-1)
    return v.mean(), torch.quantile(v.float() if not v.dtype.is_floating_point else v, 0.95), v.max()


# ------------------------------------------------------------------ 2. what the router weights look like
def selected_weight_stats(w, eps=1e-20):
    """Statistics of the k selected gate weights of each token, averaged over tokens.  w is [N, k], positive.

        q       = w / sum_j w_j                       (the weights as a distribution over the k chosen experts)
        max_q   = max_j q_j                           in [1/k, 1]; 1/k = even mix, 1 = one expert does everything
        ent_q   = -sum_j q_j ln q_j                   in [0, ln k]; ln k = even mix
        max1_max2 = q_(1) / q_(2)                     largest over second-largest weight; >= 1; None if k < 2
        rms     = sqrt(sum_j q_j^2)                   norm of the mixture weights, in [1/sqrt(k), 1].  The output of a
                                                      token mixes k expert outputs; if they were unit-norm and
                                                      uncorrelated its norm would be exactly this.
    Returns a dict of 0-d tensors (token means).  The weights are renormalised first, so ``route_scale`` and
    ``norm_topk`` do not change the result."""
    k = w.shape[-1]
    q = w / w.sum(-1, keepdim=True).clamp_min(eps)
    top = q.topk(min(k, 2), dim=-1).values
    return {
        'max_q': q.max(-1).values.mean(),
        'ent_q': -(q * q.clamp_min(eps).log()).sum(-1).mean(),
        'max1_max2': (top[:, 0] / top[:, 1].clamp_min(eps)).mean() if k > 1 else None,
        'rms': q.pow(2).sum(-1).sqrt().mean(),
    }


def topk_mass(Pn, idx):
    """Top-k mass = mean over tokens of sum_{e in TopK(t)} Pn[t, e], where Pn is the router distribution normalised to
    sum to 1 over all E experts (softmax scores as they are; sigmoid scores divided by their sum, the same
    normalisation as the logged router entropy).  1 means the k chosen experts hold all the probability, k/E means the
    router is uniform.  Pn is [N, E], idx [N, k]."""
    return Pn.gather(1, idx).sum(-1).mean()


# ------------------------------------------------------------------ 3. parameter and gradient health
def param_norm(tensors):
    """Global L2 norm of a list of tensors: sqrt(sum over tensors of sum of squares), in float32 or better."""
    if not tensors:
        return torch.zeros(())
    return torch.sqrt(torch.stack([t.detach().float().pow(2).sum() for t in tensors]).sum())


def zero_fraction(grads):
    """Fraction of gradient elements that are exactly 0: (number of zero elements) / (total elements).  A parameter
    with no gradient at all must be passed as a tensor of zeros.  An expert that received no tokens contributes an
    all-zero slice, so a dead expert raises the fraction by 1/E of that layer's expert gradient."""
    total = sum(g.numel() for g in grads)
    if total == 0:
        return torch.zeros(())
    return torch.stack([(g == 0).sum() for g in grads]).sum().float() / total


# ------------------------------------------------------------------ 5. shared versus routed branch
def shared_routed_ratio(shared, routed, eps=1e-12):
    """Per-token norm ratio of the always-on shared expert to the routed experts.

        r_t = ||shared_t|| / ||routed_t||            for tokens with ||routed_t|| > eps
    Returns SUMS (so the caller can accumulate over many calls on the device):
        sum_ratio   sum of r_t over valid tokens        n_valid    number of valid tokens
        n_zero      tokens with ||routed_t|| <= eps (zero denominator: all assignments dropped, or an all-zero mix)
        sum_shared  sum of ||shared_t|| over all tokens sum_routed sum of ||routed_t|| over all tokens
    mean ratio = sum_ratio / n_valid;  ratio of means = sum_shared / sum_routed (robust to a few tiny denominators).
    ``shared`` and ``routed`` are [..., C]."""
    sn = shared.float().norm(dim=-1).reshape(-1)
    rn = routed.float().norm(dim=-1).reshape(-1)
    valid = rn > eps
    ratio = torch.where(valid, sn / rn.clamp_min(eps), torch.zeros_like(sn))
    return {'sum_ratio': ratio.sum(), 'n_valid': valid.sum().float(), 'n_zero': (~valid).sum().float(),
            'sum_shared': sn.sum(), 'sum_routed': rn.sum()}


# ------------------------------------------------------------------ 6. precision flips of the router
def topk_flip_rates(idx_a, idx_b):
    """How often two routings of the same tokens (e.g. fp32 router versus bf16 router) disagree.  idx_* are [N, k].

        slot_flip  = 1 - mean_t |A_t ∩ B_t| / k      share of the k slots whose expert differs (set comparison)
        token_flip = mean_t [A_t != B_t as sets]     share of tokens with any change
    The order of the experts inside a token does not matter.  0 means identical routing."""
    N, k = idx_a.shape
    eq = (idx_a.unsqueeze(-1) == idx_b.unsqueeze(-2)).any(-1)          # [N, k]: is a's j-th expert also in b's set
    inter = eq.sum(-1).float()
    return {'slot_flip': (1 - inter / k).mean(), 'token_flip': (inter < k).float().mean()}


# ------------------------------------------------------------------ 7. per-expert output norms
def segment_norm_sums(o, counts):
    """Per-expert sum of the L2 norms of the expert outputs.  ``o`` is [M, C], rows grouped by expert in order
    (expert 0's rows first), ``counts`` [E] how many rows each expert owns (sum = M).  Works for every dispatch
    backend (loop, bmm, gmm) because they all return the rows in this order.  Returns [E]; divide by ``counts`` for
    the mean output norm of each expert (undefined, reported as 0, for an expert with no rows)."""
    E, M = counts.numel(), o.shape[0]
    eid = torch.repeat_interleave(torch.arange(E, device=o.device), counts, output_size=M)
    out = torch.zeros(E, device=o.device, dtype=torch.float32)
    return out.index_add_(0, eid, o.float().norm(dim=-1))


def expert_norm_ratios(mean_norm, counts):
    """Spread of the per-expert mean output norms over the experts that received tokens (counts > 0):

        max_over_median = max_e n_e / median_e n_e        large  -> a rogue expert (output blow-up)
        min_over_median = min_e n_e / median_e n_e        near 0 -> a dead or shrunken expert
    median = average of the two middle values for an even number of experts.  Returns floats (nan if no expert is
    active or the median is 0).  ``mean_norm`` and ``counts`` are [E] and live on the host: call this at log steps."""
    n = torch.as_tensor(mean_norm).double()
    act = torch.as_tensor(counts) > 0
    if not bool(act.any()):
        return {'max_over_median': float('nan'), 'min_over_median': float('nan')}
    v = n[act]
    med = torch.quantile(v, 0.5)
    if float(med) == 0.0:
        return {'max_over_median': float('nan'), 'min_over_median': float('nan')}
    return {'max_over_median': float(v.max() / med), 'min_over_median': float(v.min() / med)}


# ------------------------------------------------------------------ 8. simulated expert-parallel ranks
def contiguous_placement(E, ranks):
    """Expert e lives on rank e // (E / ranks): the default layout of expert parallelism (same as
    ``analysis.ep_sim``'s ``contiguous``).  Returns an int array [E].  E must be divisible by ranks."""
    if ranks < 1 or E % ranks:
        raise ValueError(f'{E} experts do not split over {ranks} ranks')
    return np.arange(E) // (E // ranks)


def greedy_placement(load, ranks):
    """EPLB-style balanced placement (the one ``analysis.ep_sim`` reports as ``balanced``): visit experts from the
    heaviest to the lightest and put each on the rank with the smallest load so far among the ranks that still have
    room (E / ranks experts per rank).  ``load`` is [E] (any numbers); returns an int array [E] of rank ids."""
    load = np.asarray(load)
    E = load.shape[0]
    per = E // ranks
    g_load, g_cnt, place = np.zeros(ranks), np.zeros(ranks), np.zeros(E, dtype=int)
    for e in np.argsort(load)[::-1]:
        ok = np.where(g_cnt < per)[0]
        j = ok[np.argmin(g_load[ok])]
        place[e], g_load[j], g_cnt[j] = j, g_load[j] + load[e], g_cnt[j] + 1
    return place


def rank_loads(counts, place, ranks):
    """Assignments handled by each rank: sum of ``counts[e]`` over the experts placed on it.  [E] -> [ranks]."""
    return np.bincount(np.asarray(place), weights=np.asarray(counts, dtype=float), minlength=ranks)


def rank_maxvio(loads):
    """MaxVio over ranks: (max - mean) / mean of the per-rank loads.  In expert parallelism the slowest rank sets
    the step time, so 1 + this is the slowdown relative to perfectly even ranks (all-to-all aside)."""
    loads = np.asarray(loads, dtype=float)
    mean = loads.mean()
    return float((loads.max() - mean) / max(mean, EPS))      # all-zero loads: 0, like ``maxvio`` (not -1)


# ------------------------------------------------------------------ 9. non-finite guard
def is_finite_scalar(x):
    """0-d bool tensor, True iff x is neither nan nor +-inf.  Stays on the device (no host read)."""
    return torch.isfinite(x)


# ------------------------------------------------------------------ 12. fan-out under a simulated placement
def fanout(idx, unit_of_expert, n_units):
    """Number of distinct units (ranks, or nodes) each token's k experts land on, averaged over tokens, and the
    maximum over tokens.  ``unit_of_expert`` is a [E] long tensor (rank or node of each expert), ``n_units`` how many units exist.  A token whose experts
    all share one unit scores 1; k experts on k different units scores k.  DeepSeek-V3's node-limited routing caps
    this number for nodes.  Returns (mean, max) as 0-d tensors."""
    u = unit_of_expert.to(idx.device)[idx]                               # [N, k]
    seen = torch.zeros(idx.shape[0], n_units, device=idx.device)
    seen.scatter_(1, u, 1.0)
    per_token = seen.sum(-1)
    return per_token.mean(), per_token.max()


# ------------------------------------------------------------------ 13. the forced-uniform control
def uniform_reference(E, k):
    """Closed-form values the monitoring metrics take when every token picks k of E experts uniformly at random with
    even gate weights (what ``force_even`` approximates), the yardstick for the comparison:

        max_q = 1/k      ent_q = ln k      max1_max2 = 1      rms = 1/sqrt(k)      router entropy (softmax) = ln E
        topk_mass = k/E  (a uniform router puts k/E of its mass on any k experts)
    Load imbalance is not zero under random routing: see ``maxvio_noise_floor``."""
    return {'max_q': 1 / k, 'ent_q': math.log(k), 'max1_max2': 1.0, 'rms': 1 / math.sqrt(k),
            'entropy': math.log(E), 'topk_mass': k / E}


def maxvio_noise_floor(n_tokens, E, k):
    """Approximate MaxVio of RANDOM uniform routing, the smallest value a balancer can be expected to reach by sampling
    alone.  Each expert's count is binomial(N, p) with p = k/E (a token never picks one expert twice); its relative
    standard deviation is s = sqrt((1 - p) / (N p)).  The maximum of E roughly Gaussian counts exceeds the mean by about
    sqrt(2 ln E) standard deviations, so

        floor ~ sqrt(2 ln E) * sqrt((1 - k/E) / (N k / E))

    A rough upper estimate, for judging whether a MaxVio is above chance, not a prediction: the Gaussian extreme-value step
    overstates the sampled maximum, by up to about 27% at a few hundred assignments per expert (N = 256, E = 16, k = 4:
    formula 0.255, simulated about 0.20) and by about 20% at N = 32,768 (E = 64, k = 8: 0.042 against about 0.035).  Use n_tokens = tokens per sequence for the per-sequence scope."""
    p = k / E
    if p >= 1:
        return 0.0
    return math.sqrt(2 * math.log(E)) * math.sqrt((1 - p) / (n_tokens * p))


# ------------------------------------------------------------------ 14. capacity and dropped assignments
def capacity_overflow(counts, cap):
    """What a capacity limit of ``cap`` assignments per expert does to the intended routing ``counts`` [E]:

        dropped      = sum_e max(c_e - cap, 0)                      assignments lost (the same number the layer drops)
        dropped_frac = dropped / sum_e c_e
        n_over       = number of experts with c_e > cap
        demand_over_cap = max_e c_e / cap                           intended demand of the busiest expert; > 1 means
                                                                     it overflows even if nothing else did
    ``counts`` are the INTENDED counts before dropping, so the demand is visible even when the drops hide it."""
    c = counts.float()
    dropped = (c - cap).clamp_min(0).sum()
    return {'dropped': dropped, 'dropped_frac': dropped / c.sum().clamp_min(1.0),
            'n_over': (c > cap).sum().float(), 'demand_over_cap': c.max() / max(cap, 1)}
