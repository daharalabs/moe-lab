"""Eval-only serving studies on saved checkpoints (no training, no change to moe.py).

(a) k at serving      serve a model trained with top-k = K using k' < K experts, three weight denominators
(b) low-bit experts   fake-quantise only expert weights (or experts + attention) to int8 / int4 / MXFP4-style groups
(c) routing flips     fraction of tokens whose top-k set changes with router precision, batch size, backend;
                      with routing replay (forced indices) the loss change is what remains once routing is pinned

The router is re-implemented here as ``serve_route`` and attached to each MoE *instance* (``patched``), so the
training code path is untouched.  With k' = K, 'renorm', fp32 router and no replay it is the original ``MoE.route``.

Weight denominators for k' < K (g_i = router score, S_K = sum of the original top-K scores):
    renorm      w_i = g_i / sum_{j in top-k'} g_j               (what ``top_k`` changed at inference does today)
    orig_mass   w_i = g_i / S_K                                 (dropped experts' mass is simply lost)
    none        w_i = g_i                                       (no normalisation at all)
all multiplied by ``route_scale`` like the original.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch
import torch.nn.functional as F

DENOMS = ('renorm', 'orig_mass', 'none')


# ------------------------------------------------------------------ router
class Replay:
    """Per-layer queues of forced expert indices [N_total, K]; each routed batch consumes the next N rows."""

    def __init__(self, idx_per_layer):
        self.idx = idx_per_layer
        self.pos = [0] * len(idx_per_layer)

    def next(self, layer, n, device):
        a = self.idx[layer][self.pos[layer]:self.pos[layer] + n]
        self.pos[layer] += n
        assert len(a) == n, 'replay exhausted'
        return a.to(device).long()


def serve_route(m, xf, k_serve=None, denom='renorm', router_fp32=None, replay=None, layer=0, record=None):
    """Same as MoE.route plus (k', denominator, router precision, replay).  Returns logits, scores, idx, w."""
    assert m.keep is None, 'serve_route does not support the pruning mask m.keep'
    c = m.c
    if c.router == 'expert_choice':
        raise ValueError("serve_route renormalises the gate weights; an expert-choice model serves with raw gates "
                         "(MoE.route in eval mode), so use that path instead")
    if c.router == 'relu':
        raise ValueError("serve_route does not support router='relu': it re-implements the top-k route")
    assert not (c.router_softcap or c.logit_norm or c.router_in_norm), 'serve_route does not implement the router-numerics options'
    K = c.top_k
    k_serve = K if k_serve is None else k_serve
    fp32 = c.router_fp32 if router_fp32 is None else router_fp32
    dt = xf.device.type
    if fp32:
        with torch.autocast(dt, enabled=False):
            wt = torch.float64 if xf.dtype == torch.float64 else torch.float32
            logits = F.linear(xf.to(wt), m.router.to(wt))
            scores = logits.softmax(-1) if c.score == 'softmax' else torch.sigmoid(logits)
    else:
        with torch.autocast(dt, enabled=False):
            lb = F.linear(xf.bfloat16(), m.router.bfloat16())
            sb = lb.softmax(-1) if c.score == 'softmax' else torch.sigmoid(lb)
        logits, scores = lb.float(), sb.float()
    sel = scores.detach() + m.bias.to(scores.dtype)
    if replay is not None:
        full = replay.next(layer, xf.shape[0], xf.device)               # [N, K] original top-K, in rank order
    else:
        full = sel.topk(K, dim=-1).indices
    if record is not None:                                             # (indices actually used, router's own top-K)
        own = full if replay is None else sel.topk(K, dim=-1).indices
        record.append((full.detach().cpu(), own.detach().cpu()))
    idx = full[:, :k_serve]
    g = scores.gather(1, idx)
    if denom == 'renorm':
        w = g / g.sum(-1, keepdim=True).clamp_min(1e-20) if c.norm_topk else g
    elif denom == 'orig_mass':
        w = g / scores.gather(1, full).sum(-1, keepdim=True).clamp_min(1e-20)
    elif denom == 'none':
        w = g
    else:
        raise ValueError(denom)
    return logits, scores, idx, w * c.route_scale


@contextlib.contextmanager
def patched(model, **kw):
    """Attach serve_route (with kwargs) to every MoE in the model; restore on exit.  ``replay`` is shared."""
    moes = model.moes()
    if any(m.c.router == 'relu' for m in moes):
        raise ValueError("serving_study.patched does not support router='relu': it replaces the top-k route")
    kw = dict(kw)
    for l, m in enumerate(moes):
        m.route = (lambda xf, m=m, l=l: serve_route(m, xf, layer=l, **kw))
    try:
        yield
    finally:
        for m in moes:
            if 'route' in m.__dict__:
                del m.__dict__['route']


# ------------------------------------------------------------------ quantisation
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _groups(w, dim, group):
    w = w.movedim(dim, -1)
    assert w.shape[-1] % group == 0, 'group must divide the quantised dimension'
    return w.reshape(*w.shape[:-1], w.shape[-1] // group, group)


def _ungroup(g, shape, dim):
    moved = list(shape)
    moved.append(moved.pop(dim))
    return g.reshape(moved).movedim(-1, dim)


def fake_quant(w, scheme, dim=-1, group=32):
    """Quantise-dequantise ``w`` with groups of ``group`` consecutive entries along ``dim``.
    int8 / int4: symmetric, scale = absmax / 127 (or / 7).   mxfp4: E2M1 values with a shared power-of-two scale
    2^(floor(log2 absmax) - 2) per group (OCP microscaling), so the largest value maps into [4, 8) and is clamped to 6."""
    dim = dim % w.dim()
    x = w.float()
    g = _groups(x, dim, group)
    amax = g.abs().amax(-1, keepdim=True)
    if scheme in ('int8', 'int4'):
        qmax = 127.0 if scheme == 'int8' else 7.0
        s = (amax / qmax).clamp_min(1e-30)
        q = (g / s).round().clamp(-qmax - (1 if scheme == 'int4' else 0), qmax) * s
    elif scheme == 'mxfp4':
        e = torch.floor(torch.log2(amax.clamp_min(1e-30))) - 2
        s = torch.exp2(e)
        a = (g.abs() / s).clamp(max=6.0)
        grid = FP4_GRID.to(a.device)
        # nearest grid point; an exact tie goes to the smaller magnitude (argmin returns the first minimum)
        nearest = (a.unsqueeze(-1) - grid).abs().argmin(-1)
        q = torch.sign(g) * grid[nearest] * s
        q = torch.where(amax > 0, q, torch.zeros_like(q))
    else:
        raise ValueError(scheme)
    return _ungroup(q, x.shape, dim).to(w.dtype)


def bound(scheme, amax):
    """Worst-case absolute error of fake_quant inside a group whose absolute maximum is ``amax``."""
    if scheme == 'int8':
        return amax / 254.0 * 1.000001
    if scheme == 'int4':
        return amax / 14.0 * 1.000001                       # half a step; the -8 level is unused by the symmetric scale
    if scheme == 'mxfp4':
        s = 2.0 ** (np.floor(np.log2(amax)) - 2)
        return max(s * 1.0, amax - 6.0 * s) * 1.000001      # widest grid gap is 2 (between 4 and 6) -> half = 1 step; clipping past 6
    raise ValueError(scheme)


def quantise_model(model, scheme, attention=False, group=32):
    """In place: expert weights (w_gu, w_d; groups along the input dimension).  attention=True also qkv/proj.
    Router, shared expert, embeddings, norms stay in full precision.  Returns the list of changed tensors' names."""
    done = []
    with torch.no_grad():
        for l, m in enumerate(model.moes()):
            m.w_gu.copy_(fake_quant(m.w_gu, scheme, dim=1, group=group))        # [E, C, 2h]: input dim C
            m.w_d.copy_(fake_quant(m.w_d, scheme, dim=1, group=group))          # [E, h, C]: input dim h
            done += [f'moe{l}.w_gu', f'moe{l}.w_d']
        if attention:
            for i, b in enumerate(model.blocks):
                for n in ('qkv', 'proj'):
                    lin = getattr(b, n)
                    lin.weight.copy_(fake_quant(lin.weight, scheme, dim=1, group=group))   # [out, in]
                    done.append(f'block{i}.{n}')
    return done


# ------------------------------------------------------------------ flips
def flip_fraction(a, b):
    """Fraction of rows whose top-k *set* differs.  a, b: [N, k] integer tensors."""
    sa, sb = a.sort(-1).values, b.sort(-1).values
    return float((sa != sb).any(-1).float().mean())


def mean_set_overlap(a, b):
    sa, sb = a.sort(-1).values, b.sort(-1).values
    return float((sa == sb).float().mean())


# ------------------------------------------------------------------ evaluation (GPU)
@torch.no_grad()
def eval_loss(model, val, dev, n_seq=2048, batch=16, **patch):
    """Held-out loss exactly as train.evaluate computes it (same windows, same batching, same autocast) with an
    optional routing patch.  Callers pass n_seq = final_eval_tokens // seq and batch = c['eval_batch'] (see ``_eval_args``)
    so that k'=K reproduces the stored ``final_val``."""
    from .train import autocast
    model.eval()
    k = patch.pop('k_serve', None)
    tot, n = 0.0, 0
    ctx = patched(model, k_serve=k, **patch) if (patch or k is not None) else contextlib.nullcontext()
    with ctx:
        for o in range(0, n_seq, batch):
            x, y = val.get(o, min(batch, n_seq - o), dev)
            with autocast(dev):
                tot += model(x, y).item() * x.size(0)
            n += x.size(0)
    for m in model.moes():
        m.read_stats(reset=True)
        m.step_counts.zero_()
    return tot / n


# ------------------------------------------------------------------ the three studies (GPU, Modal)
def _load(name):
    from .train import device, load_ckpt
    dev = device()
    model, c = load_ckpt(name, dev)
    model.eval()
    return model, c, dev


def _eval_args(c):
    """(n_seq, batch) exactly as train.evaluate derives them for the final evaluation."""
    B = c['eval_batch']
    return max(B, c['final_eval_tokens'] // c['seq']), B


def _val(c):
    from .data import Windows, data_dir
    return Windows(data_dir() / 'val.bin', c['seq'], seed=99)


def study_k(name):
    """Val loss for k' in {K, 6, 4, 2} (K=8 here) x three denominators, plus the unpatched baseline."""
    model, c, dev = _load(name)
    val = _val(c)
    n_seq, B = _eval_args(c)
    K = model.moes()[0].c.top_k
    base = eval_loss(model, val, dev, n_seq, B)
    out = {'name': name, 'K': K, 'n_seq': n_seq, 'eval_batch': B, 'baseline_unpatched': base,
           'stored_final_val': _stored(name), 'grid': {}}
    ks = [K] + [k for k in (6, 4, 2) if k < K]
    for d in DENOMS:
        out['grid'][d] = {str(k): eval_loss(model, val, dev, n_seq, B, k_serve=k, denom=d) for k in ks}
    return out


def _stored(name):
    import json

    from . import store
    p = store.path(f'run_{name}')
    return json.loads(p.read_text())['final_val'] if p.exists() else None


def _rank(a):
    """Ranks 0..n-1 with tied values given their average rank."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind='stable')
    r = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def _spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def expert_quant_error(model, dev, val, c, schemes=('int8', 'int4', 'mxfp4'), n_seq=16):
    """Per (layer, expert): relative output error of the quantised expert on the tokens it really receives,
    relative weight error, and the token count.  Returns arrays [L, E]."""
    from .train import autocast
    moes = model.moes()
    xin = [None] * len(moes)
    hooks = [m.register_forward_pre_hook(lambda mod, a, l=l: xin.__setitem__(l, a[0].detach().float().reshape(-1, a[0].shape[-1])))
             for l, m in enumerate(moes)]
    caps = []
    for m in moes:
        m.capture = []
    x, y = val.get(0, n_seq, dev)
    with autocast(dev):
        model(x, y)
    for m in moes:
        caps.append(torch.cat([a for a, _ in m.capture]).long().to(dev))
        m.capture = None
        m.read_stats(reset=True)
    for h in hooks:
        h.remove()
    L, E, h = len(moes), moes[0].c.n_experts, moes[0].c.d_expert
    res = {s: {'out_rel': np.zeros((L, E)), 'w_rel': np.zeros((L, E))} for s in schemes}
    counts = np.zeros((L, E))
    for l, m in enumerate(moes):
        flat = caps[l].reshape(-1)
        tok = torch.arange(caps[l].shape[0], device=dev).repeat_interleave(caps[l].shape[1])
        wgu, wd = m.w_gu.float(), m.w_d.float()
        q = {s: (fake_quant(wgu, s, dim=1), fake_quant(wd, s, dim=1)) for s in schemes}

        def fwd(xe, g, d):
            hh = xe @ g
            return (F.silu(hh[:, :h]) * hh[:, h:]) @ d
        for e in range(E):
            sel = tok[flat == e]
            counts[l, e] = len(sel)
            wn = torch.cat([wgu[e].flatten(), wd[e].flatten()]).norm()
            if len(sel) == 0:
                for s in schemes:
                    res[s]['out_rel'][l, e] = np.nan
                    res[s]['w_rel'][l, e] = float(torch.cat([(q[s][0][e] - wgu[e]).flatten(), (q[s][1][e] - wd[e]).flatten()]).norm() / wn)
                continue
            xe = xin[l][sel]
            ref = fwd(xe, wgu[e], wd[e])
            for s in schemes:
                o = fwd(xe, q[s][0][e], q[s][1][e])
                res[s]['out_rel'][l, e] = float((o - ref).norm() / ref.norm().clamp_min(1e-12))
                res[s]['w_rel'][l, e] = float(torch.cat([(q[s][0][e] - wgu[e]).flatten(), (q[s][1][e] - wd[e]).flatten()]).norm() / wn)
    out = {'tokens_per_expert': counts.tolist()}
    ok = counts > 0
    for s in schemes:
        out[s] = {'out_rel_mean': float(np.nanmean(res[s]['out_rel'])), 'w_rel_mean': float(res[s]['w_rel'].mean()),
                  'spearman_out_vs_tokens': _spearman(res[s]['out_rel'][ok], counts[ok]),
                  'spearman_w_vs_tokens': _spearman(res[s]['w_rel'].reshape(-1), counts.reshape(-1)),
                  'out_rel': np.nan_to_num(res[s]['out_rel'], nan=-1).tolist()}
    return out


def study_quant(name):
    model, c, dev = _load(name)
    val = _val(c)
    n_seq, B = _eval_args(c)
    out = {'name': name, 'n_seq': n_seq, 'eval_batch': B, 'baseline': eval_loss(model, val, dev, n_seq, B), 'stored_final_val': _stored(name),
           'loss': {}}
    out['per_expert'] = expert_quant_error(model, dev, val, c)
    for scheme in ('int8', 'int4', 'mxfp4'):
        for attn in (False, True):
            model, _, _ = _load(name)
            quantise_model(model, scheme, attention=attn)
            out['loss'][f'{scheme}/{"experts+attention" if attn else "experts"}'] = eval_loss(model, val, dev, n_seq, B)
    return out


@torch.no_grad()
def study_flips(name, n_seq=128, batch=16):
    """Routing flips against a reference (fp32 router, batch 16, the trained backend): bf16 router, batch 1 and 4,
    the other dispatch backend; end to end (flips cascade through depth) and isolated (same layer inputs, one router
    swapped).  Each variant is run free and with replay of the reference indices."""
    model, c, dev = _load(name)
    val = _val(c)
    moes = model.moes()
    L = len(moes)

    def run(bs=batch, replay=None, backend=None, **kw):
        rec = [[] for _ in range(L)]
        old = moes[0].c.backend
        if backend:
            for m in moes:
                m.c.backend = backend
        for l, m in enumerate(moes):
            m.route = (lambda xf, m=m, l=l: serve_route(m, xf, layer=l, replay=replay, record=rec[l], **kw))
        try:
            loss = _loss_bs(model, val, dev, n_seq, bs)
        finally:
            for m in moes:
                m.__dict__.pop('route', None)
                m.c.backend = old
        used = [torch.cat([u for u, _ in r]) for r in rec]
        own = [torch.cat([o for _, o in r]) for r in rec]
        return loss, used, own

    ref_loss, ref_used, _ = run()
    out = {'name': name, 'n_seq': n_seq, 'tokens': n_seq * c['seq'], 'ref_loss': ref_loss, 'variants': {}}
    other = 'loop' if moes[0].c.backend != 'loop' else 'bmm'            # the dispatch backend that is NOT the trained one
    variants = {'bf16_router': {'router_fp32': False}, 'batch1': {'bs': 1}, 'batch4': {'bs': 4},
                f'backend_{other}': {'backend': other}}
    out['trained_backend'] = moes[0].c.backend
    for vn, kw in variants.items():
        loss, used, _ = run(**kw)
        flips = [flip_fraction(ref_used[l], used[l]) for l in range(L)]
        r_loss, r_used, r_own = run(replay=Replay(ref_used), **kw)
        replay_flips = [flip_fraction(ref_used[l], r_used[l]) for l in range(L)]
        own_vs_forced = [flip_fraction(r_own[l], r_used[l]) for l in range(L)]
        # replay_flip_max compares forced indices with themselves (0 by construction, kept only as a plumbing check);
        # the result is replay_loss_delta (what is left once routing is pinned) and own_topk_would_differ_mean
        out['variants'][vn] = {'flip_mean': float(np.mean(flips)), 'flip_layers': flips, 'loss': loss,
                               'loss_delta': loss - ref_loss, 'replay_flip_max': float(np.max(replay_flips)),
                               'replay_own_topk_would_differ_mean': float(np.mean(own_vs_forced)),
                               'replay_loss': r_loss, 'replay_loss_delta': r_loss - ref_loss}
    # isolated router precision: identical layer inputs, fp32 router vs bf16 router
    xin = [[] for _ in range(L)]
    hooks = [m.register_forward_pre_hook(lambda mod, a, l=l: xin[l].append(a[0].detach().reshape(-1, a[0].shape[-1])))
             for l, m in enumerate(moes)]
    _loss_bs(model, val, dev, min(n_seq, 32), batch)
    for h in hooks:
        h.remove()
    iso = []
    for l, m in enumerate(moes):
        xf = torch.cat(xin[l])
        a = serve_route(m, xf, router_fp32=True)[2]
        b = serve_route(m, xf, router_fp32=False)[2]
        iso.append(flip_fraction(a, b))
    out['isolated_router_precision'] = {'flip_layers': iso, 'flip_mean': float(np.mean(iso))}
    return out


def _loss_bs(model, val, dev, n_seq, bs):
    from .train import autocast
    model.eval()
    tot, n = 0.0, 0
    for o in range(0, n_seq, bs):
        x, y = val.get(o, min(bs, n_seq - o), dev)
        with autocast(dev):
            tot += model(x, y).item() * x.size(0)
        n += x.size(0)
    for m in model.moes():
        m.read_stats(reset=True)
        m.step_counts.zero_()
    return tot / n
