"""Real expert parallelism: experts sharded over the ranks of an EP group, tokens moved with all-to-all.

    rank r of EP owns experts [r*E/EP, (r+1)*E/EP).  Every rank holds its own tokens (data parallel), the router
    is replicated.  One MoE layer, per rank:

        route (local)  ->  sort the N*k (token, expert) rows by destination rank (= sort by expert)
        exchange the per-expert row counts (all-to-all of E ints)
        dispatch rows   (all_to_all_single)     [rows sorted by source rank, then expert]
        regroup by local expert, run the expert code of moe.py on contiguous blocks
        combine rows    (all_to_all_single, reverse splits)
        multiply by the routing weight on the SOURCE rank, scatter-add to the tokens

Both all-to-alls are one autograd function whose backward is the all-to-all with the splits swapped, so the
gradient of a token travels the same road back.  Because the expert output is weighted on the source rank, the
router gradient (through the weights) needs no extra communication.

Gradients (loss = mean over the local tokens of each rank, global loss = mean over ranks).  NOTE: that is a mean
of per-rank means; it equals the global token mean only when every rank holds the same number of tokens.  Likewise
``aux_scope=0`` (load counted over the whole batch) becomes per-rank here: each rank balances its own tokens.
The selection-bias update is global: ``update_bias`` all-reduces the expert counts before the sign step.
    expert parameters   each shard already received the gradient of every rank's tokens through the combine
                        all-to-all: that is ``world`` x the global-mean gradient, so it is divided by the EP size
                        and, with a DP x EP grid, averaged over the DP replicas of the shard.  NOT all-reduced over EP.
    replicated params   router, attention, norms, embedding, shared expert: averaged over every rank.
``sync_replicated_grads`` does both.

Capacity factor: drop decisions equal the single-device layer's, because the position of an assignment inside its
expert queue is computed from the gathered per-(rank, k-slot, expert) counts, i.e. in the same k-major global
order the single device uses.

Overlap (``overlap=True``): the local tokens are split into two micro-batches and the dispatch / combine of one is
issued on a side CUDA stream while the other computes.  Each all-to-all records its own event and only the stage
that needs its result waits on it (compute of A waits for dispatch A only, not for B's).  The split is by
``N // 2`` and every rank issues the same collectives whatever its N (0 and 1 included).  Sizes still come to the
host once per micro-batch (the split sizes of an all-to-all must be known on the host).  On CPU the stages run in
sequence (same result).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from .moe import MoE, MoECfg


# ---------------------------------------------------------------------------------------------- process groups
def init_process_group(rank, world, backend=None, port=29511, host='127.0.0.1', device=None, timeout_s=600):
    """gloo on CPU, nccl on GPU.  Reads nothing from the environment unless rank/world are None (torchrun)."""
    backend = backend or ('nccl' if torch.cuda.is_available() else 'gloo')
    if rank is None:
        rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
        dist.init_process_group(backend)
    else:
        import datetime
        if backend == 'nccl':
            torch.cuda.set_device(rank if device is None else device)
        dist.init_process_group(backend, init_method=f'tcp://{host}:{port}', rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=timeout_s))
    if backend == 'nccl':
        torch.cuda.set_device(rank if device is None else device)
    return rank, world


@dataclass
class Grid:
    """DP x EP grid: ep_group = consecutive ranks (in-node), dp_group = ranks holding the same expert shard."""
    ep: int
    dp: int
    ep_group: object
    dp_group: object
    ep_rank: int
    dp_rank: int


def make_grid(ep_size):
    world, rank = dist.get_world_size(), dist.get_rank()
    assert world % ep_size == 0
    dp = world // ep_size
    ep_group = dp_group = None
    for d in range(dp):                                           # every rank must create every group
        g = dist.new_group(list(range(d * ep_size, (d + 1) * ep_size)))
        if rank // ep_size == d:
            ep_group = g
    for e in range(ep_size):
        g = dist.new_group(list(range(e, world, ep_size)))
        if rank % ep_size == e:
            dp_group = g
    return Grid(ep_size, dp, ep_group, dp_group, rank % ep_size, rank // ep_size)


def expert_owner(e, n_experts, ep_size):
    return e // (n_experts // ep_size)


def split_sizes(counts, ep_size):
    """Rows per destination rank from per-expert counts (experts are contiguous per rank)."""
    per = len(counts) // ep_size
    return [int(sum(counts[r * per:(r + 1) * per])) for r in range(ep_size)]


# ---------------------------------------------------------------------------------------------- stage timer
class StageTimer:
    """CUDA-event (or wall-clock on CPU) accumulator: ``with timer('name'):``; ``summary()`` syncs once."""

    def __init__(s, cuda=None):
        s.cuda = torch.cuda.is_available() if cuda is None else cuda
        s.ev, s.t = [], {}

    def reset(s):
        s.ev, s.t = [], {}

    def __call__(s, name):
        return _Stage(s, name)

    def add(s, name, a, b):
        s.ev.append((name, a, b))

    def summary(s):
        if s.cuda:
            torch.cuda.synchronize()
        out = dict(s.t)
        for n, a, b in s.ev:
            out[n] = out.get(n, 0.0) + (a.elapsed_time(b) / 1e3 if s.cuda else b - a)
        return out


class _Stage:
    def __init__(s, t, name):
        s.t, s.name = t, name

    def __enter__(s):
        if s.t.cuda:
            s.a = torch.cuda.Event(enable_timing=True)
            s.a.record()
        else:
            s.a = time.perf_counter()

    def __exit__(s, *a):
        if s.t.cuda:
            b = torch.cuda.Event(enable_timing=True)
            b.record()
        else:
            b = time.perf_counter()
        s.t.add(s.name, s.a, b)


_TIMER = [None]


def set_timer(t):
    _TIMER[0] = t


def _stage(name):
    t = _TIMER[0]
    return t(name) if t is not None else _Null()


class _Null:
    def __enter__(s):
        pass

    def __exit__(s, *a):
        pass


# ---------------------------------------------------------------------------------------------- all-to-all
class _A2A(torch.autograd.Function):
    """rows sorted by destination rank -> rows sorted by source rank.  Backward = the same call, splits swapped."""

    @staticmethod
    def forward(ctx, x, in_splits, out_splits, group, side):
        ctx.splits, ctx.group, ctx.side = (in_splits, out_splits), group, side
        return _a2a(x, in_splits, out_splits, group, side, 'a2a_fwd')

    @staticmethod
    def backward(ctx, g):
        in_splits, out_splits = ctx.splits
        return _a2a(g, out_splits, in_splits, ctx.group, None, 'a2a_bwd'), None, None, None, None


def _a2a(x, in_splits, out_splits, group, side, name):
    x = x.contiguous()
    out = x.new_empty(sum(out_splits), x.shape[1])
    with _stage(name):
        if side is not None and x.is_cuda:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                x.record_stream(side)
                dist.all_to_all_single(out, x, out_splits, in_splits, group=group)
                ev = torch.cuda.Event()
                ev.record(side)
                _LAST_EV[0] = ev
        else:
            dist.all_to_all_single(out, x, out_splits, in_splits, group=group)
    return out


_LAST_EV = [None]     # event of the most recent side-stream all-to-all (read right after the call)


def _wait(side, ev, *tensors):
    """Make the current stream wait for ONE all-to-all (its event), not for everything on the side stream."""
    if side is not None and ev is not None and tensors[0].is_cuda:
        cur = torch.cuda.current_stream()
        cur.wait_event(ev)
        for t in tensors:
            t.record_stream(cur)


def _bcast(tensors):
    """Broadcast tensors from rank 0 of the world (init-time; makes replicated parameters identical on every rank
    without relying on equal seeds).  Tensors whose device does not match the backend are left alone."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return
    nccl = dist.get_backend() == 'nccl'
    for t in tensors:
        if t.is_cuda == nccl:
            dist.broadcast(t.data if isinstance(t, nn.Parameter) else t, src=0)


def broadcast_replicated(module):
    """Rank 0's value of every replicated parameter and buffer (expert shards are skipped)."""
    _bcast([p for p in module.parameters() if not getattr(p, '_ep_sharded', False)] + list(module.buffers()))


# ---------------------------------------------------------------------------------------------- the layer
class EPMoE(MoE):
    """MoE layer with experts sharded over ``group``.  Router, bias, shared expert are replicated."""

    def __init__(s, C, c: MoECfg, n_layer=12, group=None, overlap=False):
        if c.router == 'expert_choice':
            raise ValueError("EPMoE does not support router='expert_choice' (its selection is global over the micro-batch)")
        if c.router == 'relu':
            raise ValueError("EPMoE does not support router='relu': its dispatch is top-k (fixed k experts per token)")
        super().__init__(C, c, n_layer)
        s.group = group
        s.world = dist.get_world_size(group) if dist.is_initialized() else 1
        s.rank = dist.get_rank(group) if dist.is_initialized() else 0
        assert c.n_experts % s.world == 0, 'experts must divide evenly over the EP group'
        assert not c.recompute, 'EPMoE does not support recompute'
        s.El = c.n_experts // s.world
        _bcast([s.w_gu, s.w_d])                                  # full experts identical on every rank before slicing
        sl = slice(s.rank * s.El, (s.rank + 1) * s.El)
        s.w_gu = nn.Parameter(s.w_gu.data[sl].clone())
        s.w_d = nn.Parameter(s.w_d.data[sl].clone())
        s.w_gu._ep_sharded = s.w_d._ep_sharded = True
        s.overlap = overlap and c.capacity_factor <= 0
        s.side = None
        s.count_group = None                                     # group the bias-update counts are summed over (world)
        broadcast_replicated(s)

    @classmethod
    def from_moe(cls, ref: MoE, group=None, overlap=False):
        """Shard an existing layer: same router, bias, shared expert; the local slice of the experts."""
        if ref.c.router == 'expert_choice':
            raise ValueError("EPMoE does not support router='expert_choice' (its selection is global over the micro-batch)")
        if ref.c.router == 'relu':
            raise ValueError("EPMoE does not support router='relu': its dispatch is top-k (fixed k experts per token)")
        e = cls.__new__(cls)
        nn.Module.__init__(e)
        e.__dict__.update({k: v for k, v in ref.__dict__.items() if k not in ('_parameters', '_buffers', '_modules')})
        e._parameters, e._buffers, e._modules = ({k: v for k, v in d.items()} for d in
                                                 (ref._parameters, ref._buffers, ref._modules))
        assert ref.track is None and ref.capture is None and not ref.c.recompute, \
            'EPMoE ignores track / capture / recompute: unset them before sharding'
        e.group = group
        e.world = dist.get_world_size(group) if dist.is_initialized() else 1
        e.rank = dist.get_rank(group) if dist.is_initialized() else 0
        assert ref.c.n_experts % e.world == 0
        e.El = ref.c.n_experts // e.world
        _bcast([ref.w_gu, ref.w_d])
        sl = slice(e.rank * e.El, (e.rank + 1) * e.El)
        e.w_gu = nn.Parameter(ref.w_gu.data[sl].clone())
        e.w_d = nn.Parameter(ref.w_d.data[sl].clone())
        e.w_gu._ep_sharded = e.w_d._ep_sharded = True
        for n in ('router',):
            setattr(e, n, nn.Parameter(ref._parameters[n].data.clone()))
        e._buffers = {k: v.clone() for k, v in ref._buffers.items()}
        if ref.shared is not None:
            import copy
            e.shared = copy.deepcopy(ref.shared)
        e.overlap = overlap and ref.c.capacity_factor <= 0
        e.side = None
        e.keep = ref.keep
        e.count_group = None
        broadcast_replicated(e)
        return e

    @torch.no_grad()
    def update_bias(s):
        """Selection-bias step on the GLOBAL expert counts (sum over all ranks), so the replicated bias stays equal
        on every rank and equal to the single-device bias.  Collective: every rank must call it."""
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(s.step_counts, group=s.count_group)
        super().update_bias()

    # -------------------------------------------------------------- stages
    def _positions_keep(s, flat_e, N):
        """Capacity: keep an assignment iff its global queue position < cap (single-device k-major order)."""
        c = s.c
        E, k = c.n_experts, c.top_k
        j = torch.arange(k, device=flat_e.device).repeat_interleave(N)               # k-slot of each flat entry
        key = j * E + flat_e                                                         # [N*k]
        cnt = torch.bincount(key, minlength=k * E).to(torch.int64)                   # local counts [k*E]
        allc = [torch.zeros_like(cnt) for _ in range(s.world)]
        dist.all_gather(allc, cnt, group=s.group)
        allc = torch.stack(allc).view(s.world, k, E)                                 # [rank, j, e]
        tot_j = allc.sum(0)                                                          # [j, e]
        before_j = torch.cumsum(tot_j, 0) - tot_j                                    # sum over earlier slots
        before_r = (torch.cumsum(allc, 0) - allc)[s.rank]                            # earlier ranks, same slot
        off = (before_j + before_r).reshape(-1)                                      # [k*E]
        o = torch.argsort(key, stable=True)
        starts = torch.cumsum(cnt, 0) - cnt
        local_pos = torch.empty_like(key)
        local_pos[o] = torch.arange(key.numel(), device=key.device) - starts[key[o]]
        gpos = off[key] + local_pos
        cap = math.ceil(int(allc.sum()) / E * c.capacity_factor)       # global assignments, N may differ per rank
        return gpos < cap

    def _send_plan(s, flat_e, keep_mask=None):
        """Sorted-by-expert rows (and so by destination rank) and the split plan."""
        E = s.c.n_experts
        order = torch.argsort(flat_e, stable=True)
        if keep_mask is not None:
            order = order[keep_mask[order]]
        send_e = torch.bincount(flat_e[order], minlength=E)                           # [E] rows per expert sent
        return order, send_e

    def _exchange_counts(s, send_e):
        recv = torch.empty_like(send_e)
        dist.all_to_all_single(recv, send_e.contiguous(), group=s.group)              # [world * El]
        return recv.view(s.world, s.El)

    stat_rows = 0          # rows received / sent to other ranks since the last reset (benchmark bookkeeping)
    stat_off = 0

    def _dispatch_prep(s, xc, tok, order, wsel, send_e):
        send_l = send_e.tolist()                                       # host sync 1: split sizes of the all-to-all
        send_split = [sum(send_l[r * s.El:(r + 1) * s.El]) for r in range(s.world)]
        recv_cnt = s._exchange_counts(send_e)
        recv_l = recv_cnt.tolist()                                     # host sync 2: what arrives from every rank
        recv_split = [sum(r) for r in recv_l]
        s.stat_rows += sum(recv_split)
        s.stat_off += sum(send_split) - send_split[s.rank]
        n_in = sum(recv_split)
        eid = torch.arange(s.El, device=xc.device).repeat(s.world).repeat_interleave(
            recv_cnt.reshape(-1), output_size=n_in)                    # local expert of each received row
        perm = torch.argsort(eid, stable=True)
        xrows = xc[tok]
        if not xrows.requires_grad and torch.is_grad_enabled():        # a rank with no rows must still join the backward
            xrows = xrows + s.router.sum() * 0.0
        return dict(tok=tok, wsel=wsel, send_split=send_split, recv_split=recv_split, perm=perm,
                    counts=recv_cnt.sum(0), counts_l=[sum(c) for c in zip(*recv_l)], xrows=xrows)

    def _mb_dispatch(s, st):
        st['recv'] = _A2A.apply(st['xrows'], st['send_split'], st['recv_split'], s.group, s.side)
        st['ev'] = _LAST_EV[0] if s.side is not None else None

    def _mb_compute(s, st):
        recv = st['recv']
        _wait(s.side, st['ev'], recv)
        xs = recv[st['perm']]
        counts, cl = st['counts'], st['counts_l']
        with _stage('expert'):
            out = s.experts(xs, cl, counts)
            if not any(cl) and torch.is_grad_enabled():      # keep the autograd graph (and the collective in backward)
                out = out + (recv.sum() + s.w_gu.sum() + s.w_d.sum()) * 0.0     # alive on a rank that got no rows
        st['out'] = torch.empty_like(out).index_copy(0, st['perm'], out)

    def _mb_combine(s, st):
        st['back'] = _A2A.apply(st['out'], st['recv_split'], st['send_split'], s.group, s.side)
        st['ev'] = _LAST_EV[0] if s.side is not None else None

    def _mb_finish(s, st, y):
        back = st['back']
        _wait(s.side, st['ev'], back)
        ys = back * st['wsel'].to(back.dtype).unsqueeze(-1)
        return y.index_add_(0, st['tok'], ys.to(y.dtype))

    # -------------------------------------------------------------- forward
    def forward(s, x):
        c = s.c
        B, T, C = x.shape
        N, E, k = B * T, c.n_experts, c.top_k
        xf = x.reshape(N, C)
        with _stage('router'):
            logits, scores, idx, w = s.route(xf)
        with torch.no_grad():
            counts = torch.bincount(idx.reshape(-1), minlength=E).to(s.step_counts.dtype)
            s.step_counts += counts
            s.log_counts += counts
            Pn = scores if c.score == 'softmax' else scores / scores.sum(-1, keepdim=True).clamp_min(1e-20)
            s.log_entropy += -(Pn * Pn.clamp_min(1e-20).log()).sum(-1).mean().to(s.log_entropy.dtype)
            s.log_z += torch.logsumexp(logits.float(), -1).pow(2).mean().to(s.log_z.dtype)
            s.log_n += 1
            s.log_assign += N * k
        s.last_counts = counts
        s.aux = s.balance_loss(logits, scores, idx, B, T) if s.training else logits.new_zeros(())
        xc = xf.to(torch.get_autocast_dtype(x.device.type)) if torch.is_autocast_enabled(x.device.type) else xf
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        y = torch.zeros(N, C, device=x.device, dtype=acc)

        if s.overlap and s.world > 1:                  # same on every rank, whatever its N
            y = s._forward_overlap(xc, idx, w, y)
        else:
            with _stage('permute'):
                flat_e = idx.t().reshape(-1)
                flat_w = w.t().reshape(-1)
                keep = None
                if c.capacity_factor > 0:
                    keep = s._positions_keep(flat_e, N)
                order, send_e = s._send_plan(flat_e, keep)
                if c.capacity_factor > 0:
                    with torch.no_grad():
                        s.log_dropped += (N * k - order.numel())
                st = s._dispatch_prep(xc, order % N, order, flat_w[order], send_e)
            s.side = None
            s._mb_dispatch(st)
            s._mb_compute(st)
            s._mb_combine(st)
            with _stage('combine'):
                y = s._mb_finish(st, y)
        y = y.view(B, T, C)
        if s.shared is not None:
            y = y + s.shared(x)
        return y

    def _forward_overlap(s, xc, idx, w, y):
        N = xc.shape[0]
        if s.side is None and xc.is_cuda:
            s.side = torch.cuda.Stream()
        h = N // 2
        sts = []
        for a, b in ((0, h), (h, N)):
            fe = idx[a:b].t().reshape(-1)
            fw = w[a:b].t().reshape(-1)
            with _stage('permute'):
                order, send_e = s._send_plan(fe)
                st = s._dispatch_prep(xc[a:b], (order % (b - a)), order, fw[order], send_e)
                st['tok'] = st['tok'] + a
            sts.append(st)
        A, Bm = sts
        s._mb_dispatch(A)
        s._mb_dispatch(Bm)            # B's dispatch rides the side stream behind A's; compute of A starts when A is in
        s._mb_compute(A)
        s._mb_combine(A)              # A's combine overlaps B's compute
        s._mb_compute(Bm)
        s._mb_combine(Bm)             # B's combine overlaps A's scatter-add
        y = s._mb_finish(A, y)
        y = s._mb_finish(Bm, y)
        return y


# ---------------------------------------------------------------------------------------------- model helpers
def shard_model(model, group=None, overlap=False):
    """Replace every MoE layer of a GPT by its EP-sharded version (in place)."""
    for b in model.blocks:
        if isinstance(b.ffn, MoE) and not isinstance(b.ffn, EPMoE):
            b.ffn = EPMoE.from_moe(b.ffn, group, overlap)
    broadcast_replicated(model)                   # attention, norms, embedding: rank 0's values everywhere
    return model


def _flat_allreduce(params, group, scale):
    if not params:
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, group=group)
    flat = flat * scale
    o = 0
    for p, g in zip(params, grads):
        p.grad = flat[o:o + g.numel()].view_as(g).clone()
        o += g.numel()


def sync_replicated_grads(model, ep_group=None, grid: Grid | None = None):
    """Average replicated-parameter grads over every rank; expert grads are only rescaled (and averaged over the
    DP replicas of their shard).  Expert grads are never all-reduced across EP ranks."""
    if grid is not None:
        ep_group, ep_size, dp_group = grid.ep_group, grid.ep, grid.dp_group
        world_group, world = None, dist.get_world_size()
    else:
        ep_size = dist.get_world_size(ep_group)
        dp_group, world_group, world = None, ep_group, ep_size
    rep = [p for p in model.parameters() if not getattr(p, '_ep_sharded', False)]
    sh = [p for p in model.parameters() if getattr(p, '_ep_sharded', False)]
    _flat_allreduce(rep, world_group, 1.0 / world)
    for p in sh:
        if p.grad is not None:
            p.grad.mul_(1.0 / ep_size)
    if dp_group is not None:
        _flat_allreduce(sh, dp_group, 1.0 / dist.get_world_size(dp_group))
