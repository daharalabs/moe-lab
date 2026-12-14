"""One training run = one dict in, one dict out.

    run({'name': 'up-slice', 'ffn': 'moe', 'init': {'from': 'dense50', 'kind': 'upcycle', 'method': 'slice'},
         't0': 50e6, 'tokens': 50e6, ...})

**The token clock.**  Every run lives on one clock from 0 to ``horizon`` (100M tokens).  The dense phase covers
0-50M and saves a checkpoint; a continuation starts at ``t0`` = 50M and reads the training windows that come next
in the fixed order, so it never repeats a token the dense model saw, and every continuation sees the same tokens.
The learning rate is a function of the clock (warmup-stable-decay: 2M warmup, flat 2e-3, linear decay over the
last 15% of the horizon to 10%), and a continuation re-warms over its first 1M tokens because it starts with a
fresh optimizer.  The dense control continues the same way, so the restart costs every arm the same.

**What gets written.**
  results/<profile>/run_<name>.json   curves, evals, seam, throughput, memory, cost (what the notebooks read)
  logs/<profile>/<name>.jsonl         one line per logged step: loss, aux, lr, grad norms, and for every MoE layer
                                      the load of every expert, MaxVio, dead experts, router entropy, z, drops
                                      (monitor=True adds a 'mon' block per row and per layer, nonfinite_guard a 'skipped' count; see
                                      moelab/monitoring.py and docs/learn/monitoring-metrics.md; both are absent by default)
  logs/<profile>/<name>.log           the console output
  traces/<profile>/<name>.npz         the experts chosen for a fixed 16k-token probe batch, at every evaluation
"""
from __future__ import annotations

import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import stablemoe, store
from .data import Windows, data_dir
from .model import GPT, ModelCfg
from .moe import MoECfg
from . import monitoring
from .mtp import combine as mtp_combine

PRICE_PER_HOUR = {'A100-SXM4-40GB': 2.10, 'NVIDIA A100-SXM4-40GB': 2.10, 'A100-SXM4-80GB': 2.50,
                  'NVIDIA A100-SXM4-80GB': 2.50, 'NVIDIA A100 80GB PCIe': 2.50, 'NVIDIA H100 80GB HBM3': 3.95,
                  'NVIDIA H100': 3.95, 'NVIDIA H200': 4.99, 'Tesla T4': 0.59, 'NVIDIA L4': 0.80, 'cpu': 0.0}

MOE_KEYS = tuple(MoECfg.__dataclass_fields__)
SEAM = (0, 1, 2, 5, 10, 20, 50, 100, 200, 400)

DEFAULTS = dict(
    name='run', ffn='dense', d_ff=1024, moe_layers=(),
    # MoE layer (see moe.MoECfg)
    n_experts=64, top_k=8, d_expert=128, d_shared=0, score='sigmoid', route_scale=1.0, norm_topk=True, balance='bias',
    aux_alpha=0.01, aux_scope=0, aux_window=1, seq_aux=1e-4, bias_gamma=1e-3, bias_update='sign', quantile_ema=0.0, quantile_iters=20, force_even=False, z_loss=0.0, capacity_factor=0.0,
    router_fp32=True, router_in_norm=False, logit_norm=0.0, router_softcap=0.0, router_init=0.002, backend='bmm', recompute=False,
    n_group=0, topk_group=0,
    mod_capacity=0.0, mod_every=2, mod_eval='predictor',
    router='learned', sinkhorn_iters=8, sinkhorn_log=False, hash_seed=0, hash_vocab=0, ec_capacity=1.0,
    relu_lambda0=1e-8, relu_alpha=1.2, relu_lb=True,
    # where the weights come from: None = scratch | {'from': ckpt, 'kind': 'resume'|'upcycle'|'grow', ...}
    init=None, prob_select=0.0, prob_tokens=0,
    # model + data
    n_layer=12, width=384, n_head=6, seq=1024, batch=32, ce_chunk=0, vocab=50304,
    # the token clock and the schedule
    t0=0, tokens=50_000_000, horizon=100_000_000,
    lr=2e-3, warmup=2_000_000, rewarm=1_000_000, decay_frac=0.15, min_lr_frac=0.1,
    wd=0.0, beta1=0.9, beta2=0.95, clip=1.0, seed=0, optimizer='adamw',
    # StableMoE stage 2 (stablemoe.py): freeze every router after this many tokens of the run (0 = off); the selection bias
    # is frozen with it unless router_freeze_bias is False.  track_churn logs the routing fluctuation between evaluations.
    router_freeze_tokens=0, router_freeze_bias=True, track_churn=False,
    # multi-token prediction as an auxiliary loss (mtp.py): mtp_depth heads (0 = off), total loss = main + aux + mtp_weight * mean MTP loss
    mtp_depth=0, mtp_weight=0.3, mtp_ce_chunk=0,
    # evaluation and output
    eval_every=2_500_000, eval_tokens=524_288, final_eval_tokens=2_097_152, eval_batch=16, seam=False,
    save='', trace=False, samples=True, warmup_steps_timing=5, log_every=10,
    # monitoring (issue #23), all opt-in: new log keys only, no change to training numerics.  monitor=True logs the
    # extra metrics of moelab/monitoring.py (rank metrics use monitor_ranks simulated EP ranks, node fan-out needs
    # monitor_nodes > 0); nonfinite_guard: 'off' | 'zero' (zero a non-finite gradient, no host read) | 'skip' (skip the
    # optimizer step; one scalar host read per step).  The guard acts on a non-finite gradient norm (a non-finite loss has one
    # too): a guarded step is left out of the logged loss/gnorm window means, and the run is flagged 'diverged' only if every
    # step of a log window was guarded.  With the guard off, a non-finite loss ends the run as 'diverged'.
    monitor=False, monitor_ranks=8, monitor_nodes=0, nonfinite_guard='off',
)

_CAPPED = False


def device():
    global _CAPPED
    if torch.cuda.is_available():
        cap = os.environ.get('MOELAB_MEM_CAP_GIB')
        if cap and not _CAPPED:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) * 2**30 / total))
            _CAPPED = True
        return torch.device('cuda')
    return torch.device('cpu')


def amp_dtype(dev):
    if dev.type != 'cuda':
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(dev):
    dt = amp_dtype(dev)
    return torch.autocast(dev.type, dtype=dt, enabled=dt is not None)


def gpu_name(dev):
    return torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'


def full_cfg(cfg):
    c = dict(DEFAULTS)
    c.update(cfg)
    return c


def model_cfg(c) -> ModelCfg:
    mc = MoECfg(**{k: c[k] for k in MOE_KEYS})
    return ModelCfg(vocab=c['vocab'], n_layer=c['n_layer'], width=c['width'], n_head=c['n_head'], ffn=c['ffn'], d_ff=c['d_ff'],
                    moe=mc, moe_layers=tuple(c['moe_layers']), ce_chunk=c['ce_chunk'],
                    mod_capacity=c['mod_capacity'], mod_every=c['mod_every'], mod_eval=c['mod_eval'],
                    mtp_depth=c['mtp_depth'], mtp_ce_chunk=c['mtp_ce_chunk'])


def load_ckpt(name, dev):
    blob = torch.load(store.ckpt(name), map_location=dev, weights_only=False)
    c = full_cfg(blob['cfg'])
    model = GPT(model_cfg(c)).to(dev)
    model.load_state_dict(blob['state'])
    return model, c


def save_ckpt(model, c, name):
    torch.save({'cfg': c, 'state': model.state_dict()}, store.ckpt(name))


def build(c, dev):
    """Scratch, resumed, upcycled from a dense checkpoint, or grown from a smaller MoE checkpoint."""
    torch.manual_seed(c['seed'])
    init = c['init']
    if not init:
        return GPT(model_cfg(c)).to(dev)
    src, _ = load_ckpt(init['from'], dev)
    kind = init['kind']
    if kind == 'resume':
        model = GPT(model_cfg(c)).to(dev)
        model.load_state_dict(src.state_dict())
        return model
    from .upcycle import dense_to_moe, grow_experts
    if kind == 'upcycle':
        return dense_to_moe(src, model_cfg(c), init['method'], r=init.get('r', 0.5), seed=init.get('seed', 0))
    if kind == 'grow':
        return grow_experts(src, model_cfg(c), init['method'], r=init.get('r', 0.5), noise=init.get('noise', 1e-2),
                            seed=init.get('seed', 0))
    raise ValueError(kind)


def make_opt(model, c, dev):
    if c['optimizer'] == 'muon':
        from .muon import HybridMuon
        return HybridMuon(model, c['lr'], c['wd'], (c['beta1'], c['beta2']), fused=dev.type == 'cuda')
    if c['optimizer'] != 'adamw':
        raise ValueError(f"optimizer must be 'adamw' or 'muon', got {c['optimizer']!r}")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    groups = [{'params': decay, 'weight_decay': c['wd']}, {'params': other, 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=c['lr'], betas=(c['beta1'], c['beta2']), eps=1e-8, fused=dev.type == 'cuda')


def lr_at(c, t):
    """Warmup-stable-decay on the global token clock, times a re-warm after a restart."""
    H, lr = c['horizon'], c['lr']
    d0 = H * (1 - c['decay_frac'])
    if t < c['warmup']:
        base = lr * (t + 1) / c['warmup']
    elif t < d0:
        base = lr
    else:
        p = min(1.0, (t - d0) / max(1.0, H - d0))
        base = lr * (1 - (1 - c['min_lr_frac']) * p)
    if c['t0'] > 0 and c['rewarm'] > 0:
        base *= min(1.0, (t - c['t0'] + 1) / c['rewarm'])
    return base


@torch.no_grad()
def evaluate(model, val, c, dev, n_tokens, mod_out=None):
    """Mean validation loss.  ``mod_out`` (a list) receives the Mixture-of-Depths routing statistics of this pass."""
    model.eval()
    T, B = c['seq'], c['eval_batch']
    n_seq = max(B, n_tokens // T)
    tot, k = 0.0, 0
    for o in range(0, n_seq, B):
        x, y = val.get(o, min(B, n_seq - o), dev)
        with autocast(dev):
            tot += model(x, y).item() * x.size(0)
        k += x.size(0)
    for m in model.moes():           # evaluation must not leak into the training statistics
        m.read_stats(reset=True)
        m.step_counts.zero_()
    if model.mods():
        st = model.mod_stats(reset=True, eval_only=True)      # the training window is left alone
        if mod_out is not None:
            mod_out.extend(st)
    model.train()
    return tot / k


def _layer_mean(stats, key):
    xs = [s[key] for s in stats if s[key] is not None]
    return float(np.mean(xs)) if xs else None


@torch.no_grad()
def evaluate_mod(model, val, c, dev, n_tokens, base=None):
    """The same validation tokens through each Mixture-of-Depths evaluation path: the causal predictor, the causal threshold
    and the NON-causal top-k that training used.  ``val[m] - val['topk']`` is the cost of making routing causal.
    Per path: validation loss, mean fraction of tokens processed, and precision / recall of the processed set against
    the top-k set (layer means).  The model's own evaluation mode is restored.  ``base`` = (val, stats) of a pass the caller
    already made in the model's own mode over the same tokens: that mode is not evaluated again."""
    keep = model.mods()[0].mod.eval_mode
    out = {}
    for mode in ('predictor', 'threshold', 'topk'):
        if base is not None and mode == keep:
            v, st = base
        else:
            model.set_mod_eval(mode)
            st = []
            v = evaluate(model, val, c, dev, n_tokens, mod_out=st)
        out[mode] = {'val': round(v, 5), 'frac': _layer_mean(st, 'eval_frac') if mode != 'topk' else None,
                     'precision': _layer_mean(st, 'eval_precision'), 'recall': _layer_mean(st, 'eval_recall')}
    model.set_mod_eval(keep)
    return out


@torch.no_grad()
def route_probe(model, val, dev, n_seq=16):
    """The experts chosen for a fixed probe batch: uint8 [layers, tokens, k] (or None for a dense model)."""
    moes = model.moes()
    if not moes:
        return None
    model.eval()
    for m in moes:
        m.capture = []
    x, _ = val.get(0, n_seq, dev)
    with autocast(dev):
        model(x)
    out = np.stack([m.capture[0][0].numpy().astype(np.uint8) for m in moes])
    for m in moes:
        m.capture = None
        m.read_stats(reset=True)
        m.step_counts.zero_()
    model.train()
    return out


@torch.no_grad()
def family_similarity(model):
    """Mean cosine similarity between experts of the same family (clones of one slice / one parent), per layer."""
    out = []
    for m in model.moes():
        fam = m.family
        if int((fam >= 0).sum()) < 2:
            out.append(None)
            continue
        W = F.normalize(torch.cat([m.w_gu.flatten(1), m.w_d.flatten(1)], 1).float(), dim=1)
        sims = []
        for f in torch.unique(fam[fam >= 0]):
            ids = torch.nonzero(fam == f).flatten()
            if len(ids) < 2:
                continue
            G = W[ids] @ W[ids].t()
            n = len(ids)
            sims.append(float((G.sum() - G.diagonal().sum()) / (n * n - n)))
        out.append(float(np.mean(sims)) if sims else None)
    return out


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Log:
    """Console + logs/<name>.log + logs/<name>.jsonl."""

    def __init__(s, name, verbose):
        d = store.logs_dir()
        s.txt = open(d / f'{name}.log', 'w', encoding='utf-8')
        s.jsonl = open(d / f'{name}.jsonl', 'w', encoding='utf-8')
        s.verbose = verbose

    def print(s, msg):
        s.txt.write(msg + '\n')
        s.txt.flush()
        if s.verbose:
            print(msg, flush=True)

    def row(s, d):
        s.jsonl.write(json.dumps(d, separators=(',', ':')) + '\n')

    def close(s):
        s.txt.close()
        s.jsonl.close()


def check_cfg(c):
    if c['mtp_depth'] < 0:
        raise ValueError(f"mtp_depth must be >= 0, got {c['mtp_depth']}")
    if c['mtp_depth'] > 0 and not c['mtp_weight'] > 0:
        raise ValueError(f"mtp_weight must be > 0 when mtp_depth > 0, got {c['mtp_weight']}")
    if c['mtp_depth'] >= c['seq']:
        raise ValueError(f"mtp_depth {c['mtp_depth']} must be smaller than seq {c['seq']}")
    if c['mtp_depth'] and c['init']:
        raise ValueError('mtp_depth > 0 with init (resume/upcycle/grow) is not supported: the source checkpoint has no heads')
    fz = stablemoe.freeze_step(c['router_freeze_tokens'], c['batch'] * c['seq'])
    if fz is not None and fz >= max(1, int(c['tokens'] // (c['batch'] * c['seq']))):
        raise ValueError(f"router_freeze_tokens {c['router_freeze_tokens']} reaches or passes the end of the run "
                         f"({c['tokens']} tokens): the freeze would never happen")
    for k in ('router_freeze_tokens', 'track_churn'):
        if c[k] and (c['ffn'] != 'moe' or c['router'] == 'hash'):
            raise ValueError(f'{k} needs ffn=moe with a router that has weights (router != hash)')
    if c['track_churn'] and c['router'] == 'expert_choice':
        raise ValueError("track_churn does not support router='expert_choice': its training routing is expert-major (each expert "
                         "picks tokens over the whole batch), there is no per-token top-k to compare between checkpoints")
    if c['track_churn'] and c['router'] == 'relu':
        raise ValueError("track_churn does not support router='relu': the number of experts per token varies, there is no fixed top-k to compare")
    if c['router_freeze_tokens'] and c['router'] == 'relu' and not c['router_freeze_bias']:
        raise ValueError("router='relu' needs router_freeze_bias=True to freeze: the ReMoE lambda controller steers the router's "
                         "sparsity, and with frozen weights it would run away")


def run(cfg: dict, verbose: bool = True) -> dict:
    c = full_cfg(cfg)
    check_cfg(c)
    dev = device()
    dd = data_dir()
    T, B = c['seq'], c['batch']
    train = Windows(dd / 'train.bin', T, seed=1234)
    val = Windows(dd / 'val.bin', T, seed=99)
    log = Log(c['name'], verbose)
    model = build(c, dev)
    if c['nonfinite_guard'] not in ('off', 'zero', 'skip'):
        raise ValueError(f"nonfinite_guard must be 'off', 'zero' or 'skip', got {c['nonfinite_guard']!r}")
    if c['monitor']:
        monitoring.enable_monitor(model, c['monitor_ranks'], c['monitor_nodes'])
    opt = make_opt(model, c, dev)
    scaler = torch.amp.GradScaler(enabled=amp_dtype(dev) == torch.float16)
    tok_step = B * T
    steps = max(1, int(c['tokens'] // tok_step))
    off0 = c['t0'] // T
    counts = model.counts()
    moes = model.moes()
    mods = model.mods()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
        free()
        torch.cuda.reset_peak_memory_stats()

    mtp_on = c['mtp_depth'] > 0
    freeze_at = stablemoe.freeze_step(c['router_freeze_tokens'], tok_step)
    curve = {k: [] for k in ('tokens', 'loss', 'aux', 'lr', 'gnorm', 'rgnorm', 'maxvio', 'maxvio_max', 'dead',
                             'entropy', 'z', 'dropped', 'zero_tok')}
    if mods:                          # Mixture-of-Depths: new keys only, absent for every other run
        curve.update({'mod_acc': [], 'mod_bce': []})
    if mtp_on:
        curve['mtp'] = []
    evals = {'tokens': [], 'val': [], 'family_sim': []}
    if mods:
        evals['mod'] = []
    if c['track_churn']:
        evals['churn'], evals['churn_slot'] = [], []     # per MoE layer, vs the previous probe (stablemoe.routing_fluctuation)
    mon_curve = {k: [] for k in list(monitoring.SUMMARY_KEYS) + list(monitoring.GLOBAL_KEYS)} if c['monitor'] and moes else {}
    curve.update(mon_curve)
    mon_probes = {'tokens': [], 'probe': []}
    guard = c['nonfinite_guard']
    if guard != 'off':
        curve['skipped'] = []
    seam = {'step': [], 'tokens': [], 'val': []}
    traces = {'tokens': [], 'idx': []}
    seam_steps = set(SEAM) if c['seam'] else set()
    next_eval = c['t0'] + c['eval_every']
    acc = {k: torch.zeros((), device=dev) for k in ('loss', 'aux', 'gn', 'rgn') + (('skipped', 'good') if guard != 'off' else ())
           + (('mtp',) if mtp_on else ())}
    train_time, timed_tokens, diverged = 0.0, 0, False
    t_start = time.time()
    log.print(f"[{c['name']}] {steps} steps x {tok_step:,} tok from clock {c['t0'] / 1e6:.0f}M | ffn={c['ffn']}"
              f"{' E=%d k=%d h=%d' % (c['n_experts'], c['top_k'], c['d_expert']) if c['ffn'] == 'moe' else ''}"
              f" | params total {counts['total'] / 1e6:.1f}M active {counts['active'] / 1e6:.1f}M | {gpu_name(dev)}")

    last_probe = [None]

    def take_probe(t, first=False):
        """The routing probe: saved for the trace npz (trace) and compared with the previous one (track_churn)."""
        p = route_probe(model, val, dev)  # noqa: F821
        if c['trace']:
            traces['tokens'].append(t); traces['idx'].append(p)
        if c['track_churn']:
            if not first:
                prev = last_probe[0]
                for key, mode in (('churn', 'set'), ('churn_slot', 'slot')):
                    evals[key].append(None if p is None or prev is None else
                                      [round(float(v), 5) for v in stablemoe.routing_fluctuation(prev, p, mode)])
            last_probe[0] = p

    def do_eval(step, n_tokens, mod_out=None):
        v = evaluate(model, val, c, dev, n_tokens, mod_out=mod_out)  # noqa: F821
        return v

    if 0 in seam_steps:
        v = do_eval(0, c['final_eval_tokens'])
        seam['step'].append(0); seam['tokens'].append(c['t0']); seam['val'].append(round(v, 6))
        log.print(f"[{c['name']}] seam: val {v:.5f} before the first update")
    if c['trace'] or c['track_churn']:
        take_probe(c['t0'], first=True)

    for step in range(steps):
        if step == freeze_at:
            stablemoe.freeze_routers(model, c['router_freeze_bias'])
            log.print(f"[{c['name']}] router frozen from step {step} ({step * tok_step:,} tokens into the run)")
        t = c['t0'] + step * tok_step
        lr = lr_at(c, t)
        for g in opt.param_groups:
            g['lr'] = lr
        if moes:
            model.set_prob_tau(c['prob_select'] if c['prob_select'] > 0 and t - c['t0'] < c['prob_tokens'] else 0.0)
        x, y = train.get(off0 + step * B, B, dev)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with autocast(dev):
            if mtp_on:
                lm, ml = model.forward_mtp(x, y)
            else:
                lm = model(x, y)
            aux = model.aux_loss().to(lm.dtype) if moes or mods else torch.zeros((), device=dev)
            total = mtp_combine(lm + aux, ml, c['mtp_weight']) if mtp_on else lm + aux
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        log_step = (step + 1) % c['log_every'] == 0 or step == steps - 1     # known on the host: no device read
        health = monitoring.grad_health(model) if mon_curve and log_step else None
        rgn = torch.norm(torch.stack([m.router.grad.norm() if m.router.grad is not None else torch.zeros((), device=dev) for m in moes])) if moes else torch.zeros((), device=dev)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c['clip'])
        skip = False
        if guard != 'off':
            ok = monitoring.M.is_finite_scalar(gn)
            acc['skipped'] += (~ok).float()
            if guard == 'zero':          # device-side: a non-finite step contributes zero gradient (momentum still moves)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.masked_fill_(~ok, 0.0)
            else:                        # 'skip': one scalar host read per step, then the optimizer step does not run
                skip = not bool(ok)
        if skip:
            if scaler.is_enabled():
                scaler.update()
        else:
            scaler.step(opt)
            scaler.update()
        opt.zero_grad(set_to_none=True)
        model.update_bias()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= c['warmup_steps_timing'] or steps <= 2 * c['warmup_steps_timing']:
            train_time += dt
            timed_tokens += tok_step
        if guard != 'off':          # a guarded step contributes nothing to the window means (its numbers may be nan/inf)
            z = torch.zeros((), device=dev)
            acc['loss'] += torch.where(ok, lm.detach(), z); acc['aux'] += torch.where(ok, aux.detach(), z)
            acc['gn'] += torch.where(ok, gn.detach(), z); acc['rgn'] += torch.where(ok, rgn.detach(), z)
            acc['good'] += ok.float()
        else:
            acc['loss'] += lm.detach(); acc['aux'] += aux.detach(); acc['gn'] += gn.detach(); acc['rgn'] += rgn.detach()
        if mtp_on:                  # guarded steps contribute nothing here either (the head loss may be non-finite)
            mt = torch.stack(ml).detach().mean()
            acc['mtp'] += torch.where(ok, mt, torch.zeros_like(mt)) if guard != 'off' else mt

        if (step + 1) % c['log_every'] == 0 or step == steps - 1:
            n = (step % c['log_every']) + 1
            if guard != 'off':
                n_good = int(acc['good'].item())
                if n_good == 0:       # every step of the window was guarded: nothing finite to average
                    acc['loss'] += float('nan')
                n = max(n_good, 1)
            lv = (acc['loss'] / n).item()
            row = {'step': step + 1, 'tokens': t + tok_step, 'loss': round(lv, 5), 'aux': round((acc['aux'] / n).item(), 6),
                   'lr': lr, 'gnorm': round((acc['gn'] / n).item(), 4), 'rgnorm': round((acc['rgn'] / n).item(), 5)}
            if guard != 'off':
                row['skipped'] = int(acc['skipped'].item())
                curve['skipped'].append(row['skipped'])
            if mtp_on:
                row['mtp'] = round((acc['mtp'] / n).item(), 5)
            for v in acc.values():
                v.zero_()
            if moes:
                st = [m.read_stats() for m in moes]
                if mon_curve:
                    for s_, m in zip(st, moes):
                        s_['mon'] = m.mon.read(s_['counts'])
                    hv = {k: float(v) for k, v in health.items()}
                    row['mon'] = {k: round(v, 6) for k, v in hv.items()}
                    summ_mon = {**monitoring.summarise_layers([s_['mon'] for s_ in st]), **{k: hv.get(k) for k in monitoring.GLOBAL_KEYS}}
                _m = lambda k: float(np.mean([x[k] for x in st])) if all(x[k] is not None for x in st) else None
                row['layers'] = st
                summ = {'maxvio': float(np.mean([s['maxvio'] for s in st])), 'maxvio_max': max(s['maxvio'] for s in st),
                        'dead': sum(s['dead'] for s in st), 'entropy': _m('entropy'),
                        'z': _m('z'), 'dropped': float(np.mean([s['dropped'] for s in st])),
                        'zero_tok': float(np.mean([s['zero_tok'] for s in st]))}
                if 'sparsity' in st[0]:      # router='relu' only: achieved sparsity and the controller's coefficient (new keys, other runs unchanged)
                    summ['sparsity'] = float(np.mean([s['sparsity'] for s in st]))
                    summ['relu_lambda'] = st[0]['relu_lambda']
            else:
                summ = {'maxvio': None, 'maxvio_max': None, 'dead': None, 'entropy': None, 'z': None, 'dropped': None,
                        'zero_tok': None}
            if mods:
                ms = model.mod_stats(reset=True)
                row['mod'] = ms
                curve['mod_acc'].append(round(float(np.mean([m['pred_acc'] for m in ms])), 5))
                curve['mod_bce'].append(round(float(np.mean([m['bce'] for m in ms])), 5))
            log.row(row)
            for k in ('tokens', 'loss', 'aux', 'lr', 'gnorm', 'rgnorm') + (('mtp',) if mtp_on else ()):
                curve[k].append(row[k])
            for k, v in summ.items():
                curve.setdefault(k, []).append(None if v is None else (v if k == 'relu_lambda' else round(v, 5)))
            if mon_curve:
                for k, v in summ_mon.items():
                    curve[k].append(None if v is None else round(v, 5))
            if not math.isfinite(lv):
                diverged = True
                log.print(f"[{c['name']}] diverged at step {step + 1}")
                break

        if (step + 1) in seam_steps:
            v = do_eval(step + 1, c['eval_tokens'])
            seam['step'].append(step + 1); seam['tokens'].append(t + tok_step); seam['val'].append(round(v, 6))
        if t + tok_step >= next_eval and step < steps - 1:
            mst = []
            v = do_eval(step + 1, c['eval_tokens'], mod_out=mst)
            evals['tokens'].append(t + tok_step); evals['val'].append(round(v, 5))
            evals['family_sim'].append(family_similarity(model) if moes else None)
            if mods:
                evals['mod'].append(evaluate_mod(model, val, c, dev, c['eval_tokens'], base=(v, mst)))
            if c['trace'] or c['track_churn']:
                take_probe(t + tok_step)
            if mon_curve:
                mon_probes['tokens'].append(t + tok_step)
                mon_probes['probe'].append(monitoring.eval_probe(model, val, dev, lambda: autocast(dev)))
            next_eval += c['eval_every']
            extra = (f" maxvio {curve['maxvio'][-1]:.2f} dead {curve['dead'][-1]}" if moes and curve['maxvio'] else '')
            log.print(f"[{c['name']}] {(t + tok_step) / 1e6:6.1f}M  train {curve['loss'][-1]:.4f}  val {v:.4f}"
                      f"{extra}  {timed_tokens / max(train_time, 1e-9):,.0f} tok/s")

    peak = torch.cuda.max_memory_allocated() if dev.type == 'cuda' else 0
    fst = []
    final_val = float('nan') if diverged else evaluate(model, val, c, dev, c['final_eval_tokens'], mod_out=fst)
    t_end = c['t0'] + steps * tok_step
    evals['tokens'].append(t_end); evals['val'].append(round(final_val, 5))
    evals['family_sim'].append(family_similarity(model) if moes else None)
    if mon_curve and not diverged:
        mon_probes['tokens'].append(t_end)
        mon_probes['probe'].append(monitoring.eval_probe(model, val, dev, lambda: autocast(dev)))
    if mods:
        evals['mod'].append(None if diverged else evaluate_mod(model, val, c, dev, c['final_eval_tokens'], base=(final_val, fst)))
    if c['track_churn'] and diverged:
        evals['churn'].append(None); evals['churn_slot'].append(None)
    if (c['trace'] or c['track_churn']) and not diverged:
        take_probe(t_end)
    if c['trace'] and not diverged:
        np.savez_compressed(store.traces_dir() / f"{c['name']}.npz", tokens=np.array(traces['tokens']),
                            idx=np.stack(traces['idx']))
    wall = time.time() - t_start
    gname = gpu_name(dev)
    out = {
        'cfg': c, 'gpu': gname, 'torch': torch.__version__, 'amp': str(amp_dtype(dev)), 'counts': counts,
        'steps': steps, 'tokens_per_step': tok_step, 't0': c['t0'], 't_end': t_end,
        'final_train': float(np.mean([v for v in curve['loss'][-max(1, len(curve['loss']) // 20):]])),
        'final_val': final_val, 'diverged': diverged,
        'tok_per_s': timed_tokens / max(train_time, 1e-9), 'train_time_s': train_time, 'wall_s': wall,
        'peak_mem_bytes': peak, 'cost_usd': wall / 3600 * PRICE_PER_HOUR.get(gname, 2.10),
        'curve': curve, 'evals': evals, 'seam': seam,
        'final_bias': [m.bias.tolist() for m in moes] if moes else None,
    }
    if mon_curve:                   # absent unless monitor=True, so old result files and their readers are unaffected
        out['monitor'] = {'ranks': c['monitor_ranks'], 'nodes': c['monitor_nodes'], 'probes': mon_probes}
    if c['samples'] and not diverged:
        out['samples'] = samples(model, dev)
    if c['save'] and not diverged:
        save_ckpt(model, c, c['save'])
    log.print(f"[{c['name']}] done: val {final_val:.4f} | {out['tok_per_s']:,.0f} tok/s | peak {peak / 2**30:.2f} GiB"
              f" | {wall:.0f}s | ${out['cost_usd']:.3f}")
    log.close()
    del model, opt
    free()
    return out


def samples(model, dev, prompts=('The most important thing about learning is', 'In the year 1850,'), n=48):
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    torch.manual_seed(0)
    res = []
    model.eval()
    for p in prompts:
        idx = torch.tensor([enc.encode(p)], device=dev)
        with autocast(dev):
            o = model.generate(idx, n)
        res.append(enc.decode(o[0].tolist()))
    model.train()
    for m in model.moes():
        m.read_stats(reset=True)
    return res
