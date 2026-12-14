"""Single-GPU benchmark of the dispatch backends (loop / bmm / gmm), routing regimes, capacity factors and
recompute, on one MoE layer at the training batch (32 x 1,024 tokens).

Routing regimes (all set without touching ``moe.py``):
    balanced    the layer as built: a near-uniform random router, imbalance only from sampling noise
    collapsed   a Zipf-like selection bias, so a few low-index experts take most assignments
    even        forced round-robin assignment: expert (t*k + j) mod E for slot j of token t, load exactly N*k/E

Reported per configuration: tokens/s, step ms (forward + backward), peak GiB, dropped share, MaxVio, padding factor of
the padded-bmm layout, model TFLOP/s on kept assignments (6 * kept * 3 * C * d_expert / step time: the recompute
forward is NOT counted, so recompute rows show lower TFLOP/s for the same work), the path that actually ran
(`effective`: loop / bmm / gmm) and, on a profiled subset, the share of GPU kernel time in permute/gather/scatter.

The collapsed regime is a fixed selection bias (-0.02 * log(1 + expert index)) added to the router scores.  Whether a
given bias gap collapses routing depends on the spread of the scores, which changes with E, so the *degree* of collapse
is not comparable across E by construction.  The measured MaxVio (E/8 - 1 = complete collapse onto 8 experts) is the
quantity to compare, not the bias.
"""
from __future__ import annotations

import json
import math
import statistics
import time

import torch

from .moe import MoE, MoECfg, grouped_mm_ok
from .theory import maxvio

ROUTINGS = ('balanced', 'collapsed', 'even')
BACKENDS = ('loop', 'bmm', 'gmm')
EXPERTS = (16, 64, 256)
CFS = (0.0, 2.0, 1.5, 1.25, 1.0)          # 0 = dropless
N_TOKENS = 32 * 1024
WIDTH, TOP_K, D_EXPERT = 384, 8, 128      # matched active width k * d_expert = 1,024 for every E


def make_layer(E, k=TOP_K, d_expert=D_EXPERT, C=WIDTH, backend='bmm', cf=0.0, recompute=False):
    c = MoECfg(n_experts=E, top_k=k, d_expert=d_expert, backend=backend, capacity_factor=cf, recompute=recompute,
               balance='none', seq_aux=0.0)
    return MoE(C, c, 1)


def set_routing(m, mode):
    if mode not in ROUTINGS:
        raise ValueError(mode)
    E, k = m.c.n_experts, m.c.top_k
    m.bias.zero_()
    m.__dict__.pop('route', None)
    if mode == 'collapsed':
        m.bias.copy_(-0.02 * torch.log1p(torch.arange(E, dtype=m.bias.dtype)))
    elif mode == 'even':
        orig = MoE.route

        def route(xf, tokens=None):
            logits, scores, _, _ = orig(m, xf, tokens)
            N = xf.shape[0]
            t = torch.arange(N, device=xf.device)[:, None] * k + torch.arange(k, device=xf.device)[None]
            idx = t % E
            w = scores.gather(1, idx)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-20) * m.c.route_scale
            return logits, scores, idx, w
        m.route = route
    return m


@torch.no_grad()
def measure_balance(m, x):
    """One forward: MaxVio of the pre-drop load, dropped share of assignments, per-expert kept counts."""
    m.log_dropped.zero_()
    m.log_assign.zero_()
    m.log_counts.zero_()
    m(x)
    load = m.log_counts.double().tolist()
    N, k = x.shape[0] * x.shape[1], m.c.top_k
    dropped = float(m.log_dropped)
    cap = math.ceil(N * k / m.c.n_experts * m.c.capacity_factor) if m.c.capacity_factor > 0 else None
    kept = [min(n, cap) if cap is not None else n for n in load]
    return {'maxvio': maxvio(load), 'dropped_share': dropped / (N * k), 'load': load, 'kept': kept}


def bmm_effective(counts):
    """Which layout the bmm backend actually runs: it falls back to the per-expert loop when padding would
    exceed 6x the rows (same rule as MoE.experts)."""
    M, E = sum(counts), len(counts)
    cpad = max(64, -(-max(counts) // 256) * 256) if counts else 64
    return 'bmm' if E * cpad <= 6 * max(M, 1) else 'loop'


def padding_factor(counts, backend):
    """Rows the expert matmuls process / kept rows.  Only the bmm layout pads (and only when it does not fall back)."""
    M = sum(counts)
    if backend != 'bmm' or M == 0 or bmm_effective(counts) == 'loop':
        return 1.0
    cpad = max(64, -(-max(counts) // 256) * 256)
    return len(counts) * cpad / M


# ---------------------------------------------------------------- stats
def spread(vals):
    v = [float(a) for a in vals]
    med = statistics.median(v)
    return {'median': med, 'min': min(v), 'max': max(v), 'rel_spread': (max(v) - min(v)) / med if med else 0.0,
            'n': len(v)}


def within_noise(a, b):
    """Two sets of repeats are indistinguishable when their [min, max] ranges overlap."""
    return min(a) <= max(b) and min(b) <= max(a)


# ---------------------------------------------------------------- profiler classification
PERMUTE = ('index', 'gather', 'scatter', 'sort', 'radixsort', 'repeat_interleave', 'cumsum', 'scan', 'catarray',
           'bincount', 'histogram')
GEMM = ('gemm', 'cutlass', 'cublas', 'xmma', 'grouped', 'nvjet', 'sgemm', 'bmm')


def classify_kernel(name):
    n = name.lower()
    if any(g in n for g in GEMM):
        return 'gemm'
    if any(p in n for p in PERMUTE):
        return 'permute'
    return 'other'


def profile_shares(step, n=2):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            step()
        torch.cuda.synchronize()
    tot = {'gemm': 0.0, 'permute': 0.0, 'other': 0.0}
    for e in prof.key_averages():
        t = getattr(e, 'self_device_time_total', None)
        if t is None:
            t = getattr(e, 'self_cuda_time_total', 0)
        if t and e.device_type == torch.autograd.DeviceType.CUDA:
            tot[classify_kernel(e.key)] += t
    s = sum(tot.values()) or 1.0
    return {k: v / s for k, v in tot.items()}


# ---------------------------------------------------------------- one configuration
def effective_backend(m, backend, kept):
    """The path that actually ran: gmm only if torch._grouped_mm passed its probe in this layer (m._gmm), bmm only
    if it did not fall back to the loop, else loop."""
    if backend == 'gmm':
        return 'gmm' if m._gmm else 'loop'
    if backend == 'bmm':
        return bmm_effective(kept)
    return 'loop'


class _NoGuard:
    def __call__(self, label):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def run_config(E, backend, routing, cf, recompute, steps=10, warm=3, N=N_TOKENS, profile=False, device='cuda',
               guard=None):
    """`guard(label)` is a context manager (the sweep's watchdog) entered around the warmup and around the timed steps
    only: model build, balance measurement and profiling are outside it."""
    guard = guard or _NoGuard()
    dev = torch.device(device)
    torch.manual_seed(0)
    m = make_layer(E, backend=backend, cf=cf, recompute=recompute).to(dev)
    set_routing(m, routing)
    x = torch.randn(1, N, WIDTH, device=dev, requires_grad=True)
    bal = measure_balance(m, x.detach())
    k, h, C = m.c.top_k, m.c.d_expert, WIDTH
    kept = sum(bal['kept'])

    def step():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = m(x)  # noqa: F821
        y.float().square().mean().backward()
        x.grad = None  # noqa: F821
        m.zero_grad(set_to_none=True)  # noqa: F821
    with guard('warmup'):
        for _ in range(warm):
            step()
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ts = []
    with guard('timed'):
        for _ in range(steps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            step()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) / 1000)
    dt = sorted(ts)[len(ts) // 2]
    eff = effective_backend(m, backend, bal['kept'])
    out = {'E': E, 'backend': backend, 'effective': eff, 'routing': routing, 'cf': cf, 'recompute': recompute,
           'step_ms': dt * 1e3, 'tok_per_s': N / dt, 'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
           'peak_over_resident_gib': (torch.cuda.max_memory_allocated() - base) / 2**30,
           'dropped_share': bal['dropped_share'], 'maxvio': bal['maxvio'],
           'padding_factor': padding_factor(bal['kept'], backend), 'bmm_layout': bmm_effective(bal['kept'])
           if backend == 'bmm' else None,
           'tflops': 6 * kept * 3 * C * h / dt / 1e12}      # model FLOPs: excludes the recompute forward
    if profile:
        out['shares'] = profile_shares(step)               # fractions of GPU kernel time, profiled outside the guard
    del m, x
    torch.cuda.empty_cache()
    return out


def configs():
    """Base grid, capacity sweep, recompute: (E, backend, routing, cf, recompute), no duplicates."""
    out = []
    for r in ROUTINGS:
        for E in EXPERTS:
            for b in BACKENDS:
                for cf in CFS:
                    out.append((E, b, r, cf, False))
                out.append((E, b, r, 0.0, True))
    return out


def gmm_compare(device='cuda', E=64, N=N_TOKENS):
    """On GPU: run the same layer with backend 'loop' and 'gmm' (bf16 autocast) and compare the outputs.  Returns
    {'gmm_ran': bool (the grouped-mm path was used, not the loop fallback), 'rel_err': max|gmm - loop| / max|loop|,
    'ok': gmm_ran and rel_err < 2e-2}.  Run in a subprocess with a timeout by the caller (torch._grouped_mm hung
    once in the EP benchmark)."""
    ys, ran = {}, False
    x = torch.randn(1, N, WIDTH, device=device, generator=torch.Generator(device).manual_seed(0))
    for b in ('loop', 'gmm'):
        torch.manual_seed(0)
        m = make_layer(E, backend=b).to(device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            ys[b] = m(x).float()
        torch.cuda.synchronize()
        if b == 'gmm':
            ran = bool(m._gmm)
    rel = float((ys['gmm'] - ys['loop']).abs().max() / ys['loop'].abs().max().clamp_min(1e-20))
    return {'gmm_ran': ran, 'rel_err': rel, 'ok': ran and rel < 2e-2}


def gmm_probe(device='cuda'):
    """True only if grouped-mm actually ran and matches the per-expert loop output."""
    return gmm_compare(device)['ok']


def _key(r):
    return (r['E'], r['backend'], r['routing'], r['cf'], r['recompute'])


TERMINAL = ('ok', 'oom', 'hang', 'unavailable', 'unavailable_hang', 'gmm_fallback')


def pending(cfgs, lines, repeats):
    """Configurations still to run, given the JSON lines already written.  Per configuration: 'ok' repeats are
    counted; a 'hang', 'oom', 'unavailable', 'unavailable_hang' or 'gmm_fallback' line is terminal for that exact
    configuration (never retried on resume, whatever the backend); 'skipped_budget' is retried.  A hang no longer
    marks the other configurations of the (E, routing) cell.  Returns (todo, skipped=[]), kept for the old signature."""
    done = {}
    for r in lines:
        if 'E' not in r:
            continue
        k = _key(r)
        if r['status'] == 'ok':
            done[k] = done.get(k, 0) + 1
        elif r['status'] in TERMINAL:
            done[k] = repeats
    return [c for c in cfgs if done.get(c, 0) < repeats], []


def sweep(path, repeats=3, budget_s=900, gmm=True, steps=10, warm=3, profile_balanced=True, hang_s=40):
    """Run every configuration `repeats` times, appending one JSON line per measurement (flushed immediately).
    Resumable: finished configurations are skipped.  A watchdog around the warmup and the timed steps only (not the
    build or the profiler) writes a 'hang' line for that configuration and exits the process (code 3) when it exceeds
    `hang_s` seconds; the hang is terminal for that configuration, so a resume moves on to the next one."""
    import os
    import threading
    t0 = time.time()
    try:
        lines = [json.loads(x) for x in open(path)]
    except FileNotFoundError:
        lines = []
    todo, _ = pending(configs(), lines, repeats)
    f = open(path, 'a')

    def write(d):
        f.write(json.dumps(d) + '\n')
        f.flush()
        os.fsync(f.fileno())
    for cfg in todo:
        E, b, r, cf, rc = cfg
        row = {'E': E, 'backend': b, 'routing': r, 'cf': cf, 'recompute': rc}
        if b == 'gmm' and not gmm:
            write(dict(row, status='unavailable'))
            continue
        if time.time() - t0 > budget_s:
            write(dict(row, status='skipped_budget'))
            continue
        have = sum(1 for x in lines if x.get('status') == 'ok' and _key(x) == cfg)
        for rep in range(have, repeats):
            prof = profile_balanced and rep == 0 and cf == 0.0 and not rc and r != 'even'

            class Guard:
                def __init__(self, label):
                    self.label = label

                def __enter__(self):
                    def die():
                        write(dict(row, status='hang', rep=rep, phase=self.label, hang_s=hang_s))
                        os._exit(3)
                    self.t = threading.Timer(hang_s, die)
                    self.t.start()

                def __exit__(self, *a):
                    self.t.cancel()
                    return False
            try:
                res = run_config(E, b, r, cf, rc, steps=steps, warm=warm, profile=prof, guard=Guard)
                res.update(status='ok', rep=rep)
                if b == 'gmm' and res['effective'] != 'gmm':
                    res = dict(res, status='gmm_fallback')        # never labelled gmm: the loop ran
            except torch.OutOfMemoryError:
                res = dict(row, rep=rep, status='oom')
                torch.cuda.empty_cache()
            write(res)
            if res['status'] != 'ok':
                break
    f.close()
    return len(todo)
