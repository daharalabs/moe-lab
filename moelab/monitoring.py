"""Training-time and eval-time collection of the monitoring metrics of issue #23.

``moelab/metrics.py`` holds the formulas (pure functions).  This module decides WHEN they run:

  LayerMonitor    one per MoE layer, switched on with ``enable_monitor(model)`` (config ``monitor=True``).  The layer's
                  forward hands it the routing of every TRAINING forward call; it accumulates on the device (sums,
                  maxima, short lists of 0-d / [B] tensors) and never reads a value back.  ``read`` is called by the
                  training loop at a log step and is the only place that synchronises, exactly like ``MoE.read_stats``.
  grad_health     parameter norm and the fraction of zero gradients, computed at log steps only (device tensors out).
  router_flip_probe, uniform_control_probe
                  eval-time probes on a fixed validation batch: fp32-versus-bf16 router flips (item 6) and the
                  actual-versus-forced-uniform routing comparison (item 13).

Logging is opt-in.  With ``monitor=False`` (the default) ``MoE.mon`` is None, no branch of the layer or the loop changes,
and a run is bit-identical to one made before this module existed (tested).  With it on, training is still
bit-identical: the monitor only reads tensors that already exist, draws no random numbers and adds no host
synchronisation to the step (``tests/unit/test_monitoring.py`` checks both).
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from . import metrics as M


def enable_monitor(model, ranks=8, nodes=0):
    """Attach a LayerMonitor to every MoE layer.  ``ranks``: simulated expert-parallel ranks (contiguous placement,
    ``analysis.ep_sim``'s layout); ``nodes`` > 0 also reports fan-out over that many simulated nodes (ranks are split
    evenly over nodes).  ``ranks=0`` turns the rank metrics off; a rank count that does not divide the expert count, or a node
    count that does not divide the rank count, raises ValueError (it would otherwise silently drop the metrics)."""
    if model.mods() and model.moes():
        raise ValueError('monitoring does not support Mixture-of-Depths models: a MoD block\'s MoE layer sees only the chosen '
                         'tokens (a different count per layer, ragged at evaluation), which the metrics and eval probes do '
                         'not account for (the MoD arms log their own mod_acc / mod_bce / evals["mod"])')
    for m in model.moes():
        if m.c.router == 'relu':
            raise ValueError("monitoring does not support router='relu': the metrics and eval probes assume a fixed top-k "
                             "per token (use the sparsity / active_mean / maxvio curve keys of the ReLU arms)")
        E = m.c.n_experts
        if ranks and E % ranks:
            raise ValueError(f'monitor_ranks={ranks} does not divide n_experts={E}; use a divisor or monitor_ranks=0')
        if nodes and (not ranks or ranks % nodes):
            raise ValueError(f'monitor_nodes={nodes} needs monitor_ranks to be a positive multiple of it (got {ranks})')
        m.mon = LayerMonitor(E, m.c.top_k, ranks, nodes)
    return model


def disable_monitor(model):
    for m in model.moes():
        m.mon = None
    return model


class LayerMonitor:
    """Device-side accumulators for one MoE layer over one logging window (reset by ``read``)."""

    def __init__(s, E, k, ranks=0, nodes=0):
        s.E, s.k, s.ranks, s.nodes = E, k, ranks, nodes
        s._reset()
        s._units = None

    def _reset(s):
        s.mb, s.seq = [], []                 # per-call micro-batch MaxVio (0-d) and per-sequence MaxVio ([B])
        s.acc = {}                           # name -> device scalar sum (or max)
        s.n = 0                              # forward calls observed (a python int: no device read)
        s.en_sum = s.en_n = None             # per-expert sum of output norms and row counts, [E]

    def _add(s, name, v):
        v = v.detach()
        if name in s.acc:
            s.acc[name] = s.acc[name] + v
        else:
            s.acc[name] = v

    def _max(s, name, v):
        v = v.detach()
        s.acc[name] = torch.maximum(s.acc[name], v) if name in s.acc else v

    @torch.no_grad()
    def observe(s, idx, w, Pn, counts, B, T, aux, routed, shared, cap=None):
        """One TRAINING forward call.  idx, w: [N, k] chosen experts and gate weights; Pn: [N, E] normalised router
        distribution (None for hash routing); counts: [E] INTENDED assignments (before any capacity drop); aux: the
        layer's auxiliary loss for this call; routed, shared: [B, T, C] branch outputs (shared None if there is none);
        cap: per-expert capacity (None = dropless).  Pure device work, no host read.

        Expert-choice training has no per-token top-k: pass ``idx=None`` (and w, Pn None) and every token-choice-only metric
        (micro-batch / per-sequence MaxVio, selected-weight statistics, top-k mass, fan-out, capacity demand) is skipped and
        reported as None; aux loss, shared/routed ratio, expert output norms and rank loads (counts are c per expert) remain."""
        s.n += 1
        s._add('aux', aux)
        if idx is not None:
            mb, seq = M.maxvio_by_scope(idx, B, T, s.E)
            s.mb.append(mb)
            s.seq.append(seq)
            for name, v in M.selected_weight_stats(w).items():
                if v is not None:
                    s._add('q_' + name, v)
            if Pn is not None:
                s._add('topk_mass', M.topk_mass(Pn, idx))
        if shared is not None:
            for name, v in M.shared_routed_ratio(shared, routed).items():
                s._add('sh_' + name, v)
        if s.ranks and idx is not None:
            if s._units is None:
                rank_of = torch.as_tensor(M.contiguous_placement(s.E, s.ranks), device=idx.device)
                s._units = (rank_of, rank_of // (s.ranks // s.nodes) if s.nodes else None)
            mean, mx = M.fanout(idx, s._units[0], s.ranks)
            s._add('fan_rank_mean', mean)
            s._max('fan_rank_max', mx)
            if s._units[1] is not None:
                mean, mx = M.fanout(idx, s._units[1], s.nodes)
                s._add('fan_node_mean', mean)
                s._max('fan_node_max', mx)
        if cap is not None and idx is not None:
            o = M.capacity_overflow(counts, cap)
            s._add('cap_n_over', o['n_over'])
            s._max('cap_demand', o['demand_over_cap'])

    @torch.no_grad()
    def observe_experts(s, ys, kept_counts):
        """Per-expert output norms of the rows the experts produced (before the gate weight multiplies them)."""
        sums = M.segment_norm_sums(ys, kept_counts)
        n = kept_counts.float()
        if s.en_sum is None:
            s.en_sum, s.en_n = sums, n
        else:
            s.en_sum, s.en_n = s.en_sum + sums, s.en_n + n

    @torch.no_grad()
    def read(s, window_counts, reset=True):
        """The window's metrics as plain floats/lists (this is the synchronising step; call it at log steps only).
        ``window_counts``: the [E] assignment counts of the same window (``MoE.read_stats()['counts']``), from which the
        simulated per-rank loads are derived on the host."""
        if s.n == 0:
            return {}
        n = float(s.n)
        out = {'calls': s.n}
        if s.mb:
            for tag, v in (('mb', torch.stack(s.mb)), ('seq', torch.cat(s.seq))):
                mean, p95, mx = M.summarize(v)
                out[f'mv_{tag}_mean'], out[f'mv_{tag}_p95'], out[f'mv_{tag}_max'] = float(mean), float(p95), float(mx)
        else:                                  # expert choice: no per-token choice to measure
            for tag in ('mb', 'seq'):
                out[f'mv_{tag}_mean'] = out[f'mv_{tag}_p95'] = out[f'mv_{tag}_max'] = None
        a = {k: float(v) for k, v in s.acc.items()}
        for key, src in (('q_max', 'q_max_q'), ('q_ent', 'q_ent_q'), ('q_max1_max2', 'q_max1_max2'), ('q_rms', 'q_rms'),
                         ('topk_mass', 'topk_mass'), ('aux', 'aux')):
            out[key] = a[src] / n if src in a else None
        if 'sh_n_valid' in a:
            out['shared_ratio'] = a['sh_sum_ratio'] / a['sh_n_valid'] if a['sh_n_valid'] else None
            out['shared_ratio_of_means'] = a['sh_sum_shared'] / a['sh_sum_routed'] if a['sh_sum_routed'] else None
            out['shared_zero_den'] = int(a['sh_n_zero'])
        if s.en_sum is not None:
            cnt = s.en_n.cpu()
            mean_norm = (s.en_sum.cpu() / cnt.clamp_min(1.0)) * (cnt > 0)
            out['expert_norm'] = [round(float(x), 5) for x in mean_norm]
            r = M.expert_norm_ratios(mean_norm, cnt)
            out['en_max_med'], out['en_min_med'] = r['max_over_median'], r['min_over_median']
        if s.ranks:
            place = M.contiguous_placement(s.E, s.ranks)
            cnt_np = np.asarray(window_counts, dtype=float)
            loads = M.rank_loads(cnt_np, place, s.ranks)
            out['rank_load'] = [int(x) for x in loads]
            out['rank_maxvio'] = M.rank_maxvio(loads)
            out['rank_maxvio_greedy'] = M.rank_maxvio(M.rank_loads(cnt_np, M.greedy_placement(cnt_np, s.ranks), s.ranks))
            if 'fan_rank_mean' in a:
                out['fan_rank_mean'], out['fan_rank_max'] = a['fan_rank_mean'] / n, a['fan_rank_max']
            if 'fan_node_mean' in a:
                out['fan_node_mean'], out['fan_node_max'] = a['fan_node_mean'] / n, a['fan_node_max']
        if 'cap_n_over' in a:
            out['cap_overflow_experts'] = a['cap_n_over'] / n
            out['cap_demand_over_cap'] = a['cap_demand']
        if reset:
            s._reset()
        return out


# ------------------------------------------------------------------ item 3: parameter and gradient health
@torch.no_grad()
def grad_health(model):
    """Device scalars: global parameter norm, fraction of exactly-zero gradient elements, and the same two restricted to the
    expert weights (w_gu, w_d of every MoE layer).  Call after backward and before the gradients are cleared, at log
    steps only; read the tensors afterwards.  A parameter with no gradient counts as all zeros."""
    def grads(ps):
        return [p.grad if p.grad is not None else torch.zeros_like(p) for p in ps]
    allp = [p for n, p in model.named_parameters() if not n.startswith('mtp.')]     # the trunk; MTP heads are not observed
    ex = [p for m in model.moes() for p in (m.w_gu, m.w_d)]
    out = {'param_norm': M.param_norm(allp), 'grad_zero': M.zero_fraction(grads(allp))}
    if ex:
        out['expert_param_norm'] = M.param_norm(ex)
        out['expert_grad_zero'] = M.zero_fraction(grads(ex))
    return out


# ------------------------------------------------------------------ item 6: fp32 versus bf16 router
@torch.no_grad()
def router_flip_probe(model, x, ctx=contextlib.nullcontext):
    """For each MoE layer with a learned router, route the SAME layer inputs once with the fp32 router and once with the
    bf16 router (``router_fp32`` toggled, restored afterwards) and report ``metrics.topk_flip_rates`` between the two
    selections, using the fp32 selection as the reference.  Eval mode, no gradient, no state change (the layers'
    statistics are reset afterwards).  Returns one dict per layer (None for hash or force_even layers)."""
    moes = model.moes()
    seen, hooks = {}, []
    for i, m in enumerate(moes):
        hooks.append(m.register_forward_pre_hook(lambda mod, args, i=i: seen.__setitem__(i, args[0].detach())))
    was = model.training
    model.eval()
    out = []
    try:
        try:
            with torch.random.fork_rng(), ctx():          # force_even layers draw random logits: keep the global RNG untouched
                model(x)
        finally:
            for h in hooks:
                h.remove()
        for i, m in enumerate(moes):
            m.read_stats(reset=True)                       # the probe forward must leave no statistics behind
            m.step_counts.zero_()
            if m.c.router == 'hash' or m.c.force_even:
                out.append(None)
                continue
            xf = seen[i].reshape(-1, seen[i].shape[-1])
            prev = m.c.router_fp32
            try:
                m.c.router_fp32 = True
                ia = m.route(xf)[2]
                m.c.router_fp32 = False
                ib = m.route(xf)[2]
            finally:
                m.c.router_fp32 = prev
            r = M.topk_flip_rates(ia, ib)
            out.append({'slot_flip': float(r['slot_flip']), 'token_flip': float(r['token_flip'])})
    finally:
        model.train(was)
    return out


# ------------------------------------------------------------------ item 13: forced-uniform control
@torch.no_grad()
def routing_snapshot(model, x, ctx=contextlib.nullcontext, force_even=False):
    """Routing metrics of one eval forward over the token batch ``x`` [B, T]: per MoE layer the micro-batch MaxVio, the
    per-sequence MaxVio (mean / p95 / max) and the selected-weight statistics.  ``force_even=True`` replaces every learned
    router by random logits (the layers' existing ``force_even`` switch; the selection bias is zeroed meanwhile because it
    is added to the random scores; switch, bias and the global random state are all restored afterwards), which is the
    forced-uniform control.  ``force_even=False`` keeps each layer's own setting, so a run trained with ``force_even=True``
    is still snapshotted as trained (random routing), not with an untrained learned router."""
    moes = model.moes()
    was = model.training
    model.eval()
    prev = [m.c.force_even for m in moes]
    bias = [m.bias.clone() for m in moes]
    for m, p in zip(moes, prev):
        m.capture = []
        if m.c.router != 'hash':
            m.c.force_even = p or force_even
            if force_even:
                m.bias.zero_()          # the selection bias is added to the random scores too: a trained bias would tilt the control
    try:
        with torch.random.fork_rng(), ctx():
            model(x)
    finally:
        for m, p, b in zip(moes, prev, bias):
            m.c.force_even = p
            m.bias.copy_(b)
        model.train(was)
    B, T = x.shape
    out = []
    for m in moes:
        idx, w = m.capture[0]
        m.capture = None
        m.read_stats(reset=True)
        m.step_counts.zero_()
        if m.c.router == 'hash' or m._ec_active():            # hash: no scores; leaky expert choice: ragged, not top-k
            out.append(None)
            continue
        mb, seq = M.maxvio_by_scope(idx.long(), B, T, m.c.n_experts)
        mean, p95, mx = M.summarize(seq)
        st = M.selected_weight_stats(w.double())
        out.append({'mv_mb': float(mb), 'mv_seq_mean': float(mean), 'mv_seq_p95': float(p95), 'mv_seq_max': float(mx),
                    'q_max': float(st['max_q']), 'q_ent': float(st['ent_q']), 'q_rms': float(st['rms']),
                    'q_max1_max2': None if st['max1_max2'] is None else float(st['max1_max2'])})
    return out


def uniform_control_probe(model, x, ctx=contextlib.nullcontext):
    """Actual routing versus forced-uniform routing on the same batch, plus the closed-form references.

    ``actual`` / ``uniform``: ``routing_snapshot`` per layer.  ``reference``: ``metrics.uniform_reference(E, k)``.
    ``floor_mb`` / ``floor_seq``: ``metrics.maxvio_noise_floor`` for the micro-batch and per-sequence scopes (a rough upper estimate of what
    random routing reaches by sampling noise alone).  A trained router is reading as healthy when its MaxVio is near the floor
    and its selected-weight statistics are NOT those of the uniform reference (a router that has learned nothing looks
    uniform)."""
    moes = model.moes()
    if not moes:
        return None
    B, T = x.shape
    E, k = moes[0].c.n_experts, moes[0].c.top_k
    return {'actual': routing_snapshot(model, x, ctx, False), 'uniform': routing_snapshot(model, x, ctx, True),
            'reference': M.uniform_reference(E, k), 'floor_mb': M.maxvio_noise_floor(B * T, E, k),
            'floor_seq': M.maxvio_noise_floor(T, E, k)}


def eval_probe(model, val, dev, ctx=contextlib.nullcontext, n_seq=4):
    """Both eval-time probes on the first ``n_seq`` validation windows."""
    if not model.moes():
        return None
    x, _ = val.get(0, n_seq, dev)
    return {'flip': router_flip_probe(model, x, ctx), 'uniform': uniform_control_probe(model, x, ctx)}


# ------------------------------------------------------------------ curve summaries
SUMMARY_KEYS = {  # curve key -> (layer key, how to combine over layers)
    'mon_mv_mb_mean': ('mv_mb_mean', 'mean'), 'mon_mv_mb_p95': ('mv_mb_p95', 'mean'), 'mon_mv_mb_max': ('mv_mb_max', 'max'),
    'mon_mv_seq_mean': ('mv_seq_mean', 'mean'), 'mon_mv_seq_p95': ('mv_seq_p95', 'mean'),
    'mon_mv_seq_max': ('mv_seq_max', 'max'),
    'mon_q_max': ('q_max', 'mean'), 'mon_q_ent': ('q_ent', 'mean'), 'mon_q_max1_max2': ('q_max1_max2', 'mean'),
    'mon_q_rms': ('q_rms', 'mean'), 'mon_topk_mass': ('topk_mass', 'mean'), 'mon_aux': ('aux', 'mean'),
    'mon_shared_ratio': ('shared_ratio', 'mean'), 'mon_shared_zero_den': ('shared_zero_den', 'sum'),
    'mon_en_max_med': ('en_max_med', 'max'), 'mon_en_min_med': ('en_min_med', 'min'),
    'mon_rank_maxvio': ('rank_maxvio', 'mean'), 'mon_rank_maxvio_greedy': ('rank_maxvio_greedy', 'mean'),
    'mon_fan_rank_mean': ('fan_rank_mean', 'mean'), 'mon_cap_demand': ('cap_demand_over_cap', 'max'),
}
GLOBAL_KEYS = ('param_norm', 'grad_zero', 'expert_param_norm', 'expert_grad_zero')


def summarise_layers(layers):
    """Curve scalars from the per-layer ``mon`` dicts of one log row (None where no layer reports the key).  A key is
    skipped entirely when a layer lacks it, so a metric that needs a shared expert never reports a partial mean."""
    out = {}
    for ck, (lk, how) in SUMMARY_KEYS.items():
        vals = [l.get(lk) for l in layers if l]
        if not vals or any(v is None or (isinstance(v, float) and v != v) for v in vals):
            out[ck] = None
            continue
        out[ck] = {'mean': float(np.mean(vals)), 'max': float(np.max(vals)), 'min': float(np.min(vals)),
                   'sum': float(np.sum(vals))}[how]
    return out
