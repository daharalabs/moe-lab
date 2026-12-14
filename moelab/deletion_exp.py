"""The deletion-tuning experiment on one trained MoE checkpoint: data selection and the arms (see ``deletion``).

Target domain  = documents whose keyword topic (``analysis.TOPICS`` / ``analysis.doc_topics``) is ``topic``.
Off-domain     = every other document (including untagged ones).  Training and calibration use train.bin documents,
validation uses val.bin documents, so the validation documents are disjoint from everything the arms saw.

Arms (one seed): base | dt_routed (mask logits only, Wanda init on routed tokens) | dt_blind (same, router-blind
init) | wanda_routed / wanda_blind (one-shot masking at the sparsity dt_routed ended with) | expert_{reap,freq,random}
(whole experts removed, the same number of parameters) | fft (full fine-tuning, same batches and steps).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import deletion as dl

EOT = 50256


# ------------------------------------------------------------------ documents
def doc_spans(tokens, eot=EOT):
    """(starts, ends) of the documents of a token stream; a document ends after its <|endoftext|>."""
    t = np.asarray(tokens)
    ends = np.nonzero(t == eot)[0] + 1
    if len(ends) == 0 or ends[-1] != len(t):
        ends = np.append(ends, len(t))
    starts = np.concatenate([[0], ends[:-1]])
    return starts.astype(np.int64), ends.astype(np.int64)


def label_spans(tokens, starts, ends, offset=0):
    """Topic index per document (-1 = untagged), by the keyword scheme of ``analysis.doc_topics``."""
    from .analysis import doc_topics
    x = np.asarray(tokens[starts[0] + offset: ends[-1] + offset])
    lab, names = doc_topics(x[None, :])
    lab = lab[0]
    base = starts[0]
    return np.array([lab[s - base] for s in starts], dtype=np.int16), names


def windows_from_spans(tokens, starts, ends, T, max_windows=None):
    """Concatenate the given documents and cut non-overlapping windows of T+1 tokens: LongTensor [N, T+1]."""
    parts = [np.asarray(tokens[s:e]) for s, e in zip(starts, ends)]
    if not parts:
        return torch.zeros(0, T + 1, dtype=torch.long)
    flat = np.concatenate(parts).astype(np.int64)
    n = len(flat) // (T + 1)
    if max_windows is not None:
        n = min(n, max_windows)
    return torch.from_numpy(flat[:n * (T + 1)].reshape(n, T + 1))


def build_domain_data(train_tokens, train_tags, val_tokens, val_tags, topic_idx, T, n_train, n_val_target, n_val_off):
    """train_tags / val_tags: (starts, ends, labels).  Returns windows for train (target), val target, val off-domain."""
    ts, te, tl = train_tags
    vs, ve, vl = val_tags
    sel = tl == topic_idx
    tr = windows_from_spans(train_tokens, ts[sel], te[sel], T, n_train)
    vt = windows_from_spans(val_tokens, vs[vl == topic_idx], ve[vl == topic_idx], T, n_val_target)
    vo = windows_from_spans(val_tokens, vs[vl != topic_idx], ve[vl != topic_idx], T, n_val_off)
    return {'train': tr, 'val_target': vt, 'val_off': vo, 'target_tokens_available': int((te - ts)[sel].sum())}


# ------------------------------------------------------------------ the arms
def _eval_both(model, data, cfg, ac):
    t = dl.evaluate(model, data['val_target'], cfg['eval_batch'], ac)
    o = dl.evaluate(model, data['val_off'], cfg['eval_batch'], ac)
    return {'target': t['loss'], 'off': o['loss'], 'maxvio_target': t['maxvio_mean'], 'maxvio_off': o['maxvio_mean']}


def _batches(data, B, seed=None):
    """Step t -> the t-th batch of training windows.  ``seed=None``: in file order; otherwise the windows are visited in a
    seeded permutation, so two seeds differ in data order as well as in any random initialisation."""
    w = data['train']
    order = None if seed is None else torch.from_numpy(np.random.default_rng(seed).permutation(len(w)))

    def get(t):
        if order is None:
            i = (t * B) % max(1, len(w) - B + 1)
            b = w[i:i + B]
        else:
            i = (t * B) % len(w)
            b = w[order[(torch.arange(B) + i) % len(w)]]
        return b[:, :-1], b[:, 1:]
    return get


def _cuda_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _cuda_peak_gib():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def _to(dev, get):
    def g(t):
        x, y = get(t)
        return x.to(dev), y.to(dev)
    return g


def run_arms(load_model, data, cfg, save, ac=None, log=print, only=None):
    """``load_model()`` -> a fresh copy of the checkpoint on the device; ``save(name, dict)`` is called as each arm ends.

    The trained expert-deletion arm (``expert_reap_trained``: REAP pruning, then all surviving parameters fine-tuned for
    the same steps) runs when listed in ``only`` or when ``cfg['expert_trained']`` is set; ``fft_lr`` may be a list.

    cfg keys: clip (global grad-norm clip of every trained arm, default 1.0), steps, batch, eta, noise, dt_lr, alpha (a0, a1), lam, fft_lr, eval_batch, eval_every, calib_windows,
    scope, seed, thresholds."""
    only = set(only) if only else None

    def want(a):
        return only is None or a in only
    want_trained = ('expert_reap_trained' in only) if only else bool(cfg.get('expert_trained'))
    dev = next(load_model().parameters()).device
    get = _to(dev, _batches(data, cfg['batch']))
    calib = [data['train'][i:i + cfg['eval_batch'], :-1].to(dev) for i in range(0, cfg['calib_windows'], cfg['eval_batch'])]
    calib_xy = [(c, torch.roll(c, -1, 1)) for c in calib]
    out = {}

    def base_info():
        return {'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'cfg': cfg,
                'train_windows': int(len(data['train'])), 'val_target_windows': int(len(data['val_target'])),
                'val_off_windows': int(len(data['val_off']))}

    def finish(name, res, t0):
        res.update(base_info())
        res['wall_s'] = time.perf_counter() - t0
        res['peak_mem_gib'] = _cuda_peak_gib()
        out[name] = res
        save(name, res)
        log(name, {k: res[k] for k in ('target', 'off') if k in res}, f"{res['wall_s']:.0f}s")

    def counts_report(model):
        c = []
        for m in model.moes():
            c.append(m.read_stats(reset=True)['counts'])
        return c

    # ---- base
    model = load_model()
    _cuda_reset()
    t0 = time.perf_counter()
    r = _eval_both(model, data, cfg, ac)
    L, E = len(model.moes()), model.moes()[0].c.n_experts
    finish('base', r, t0)
    per_exp = dl.per_expert_params(model)
    total_expert = dl.expert_params(model)

    # ---- deletion tuning (routed init, then router-blind init)
    deleted, keeps = {}, {}
    for name, routed in (('dt_routed', True), ('dt_blind', False)):
        if not want(name):
            continue
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        stats = dl.calibrate(model, calib, routed=routed, autocast_fn=ac)
        tuner = dl.DeletionTuner(model, stats, cfg['eta'], routed=routed, noise=cfg['noise'], seed=cfg['seed'], scope=cfg['scope'])
        del stats
        init_frac = tuner.deleted_fraction()
        init_keep = [k.cpu() for k in tuner.hard_keep()]
        tuner.set_hard(True)
        init_eval = _eval_both(model, data, cfg, ac)
        tuner.set_hard(False)
        ev = lambda t: _eval_both(model, data, cfg, ac)       # noqa: E731
        hist = dl.train_deletion(model, tuner, get, cfg['dt_lr'], cfg['alpha'], cfg['lam'], cfg['steps'], ac,
                                 eval_fn=ev, eval_every=cfg['eval_every'], log=lambda t, l: log(name, t, round(l, 4)),
                                 micro=cfg.get('micro'), clip=cfg.get('clip', 1.0))
        tuner.set_alpha(cfg['alpha'][1])
        soft_target = dl.evaluate(model, data['val_target'], cfg['eval_batch'], ac, with_load=False)['loss']
        tuner.set_hard(True)
        r = _eval_both(model, data, cfg, ac)
        r['soft_target'] = soft_target
        counts = _target_counts(model, data, cfg, ac)
        fr = tuner.deleted_fraction()
        r.update(_deletion_report(fr, counts, cfg['thresholds']))
        final_keep = [k.cpu() for k in tuner.hard_keep()]
        keeps[name] = (init_keep, final_keep)
        if name == 'dt_blind' and 'dt_routed' in keeps:       # how much do routed-calibrated and router-blind masks agree?
            r['jaccard_init_routed_vs_blind'] = dl.deleted_jaccard(keeps['dt_routed'][0], init_keep)
            r['jaccard_final_routed_vs_blind'] = dl.deleted_jaccard(keeps['dt_routed'][1], final_keep)
        r.update({'init_deleted_all': init_frac['all'], 'init_hard_eval': init_eval, 'removed_params': tuner.removed_params(),
                  'removed_fraction': fr['all'], 'hist': hist, 'mask_logit_bytes': 12 * total_expert,
                  'expert_params': total_expert})
        deleted[name] = fr['all']
        del tuner, model
        finish(name, r, t0)
    f = deleted.get('dt_routed', cfg['eta'])

    # ---- matched-budget one-shot baselines
    n_drop = int(round(f * total_expert / per_exp))
    counts_drop = dl.drop_counts(n_drop, L)
    removed_experts = sum(counts_drop) * per_exp
    for name, routed in (('wanda_routed', True), ('wanda_blind', False)):
        if not want(name):
            continue
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        stats = dl.calibrate(model, calib, routed=routed, autocast_fn=ac)
        removed = dl.wanda_prune(model, stats, f, routed=routed, scope=cfg['scope'])
        r = _eval_both(model, data, cfg, ac)
        r.update({'removed_params': removed, 'removed_fraction': removed / total_expert, 'matched_to': 'dt_routed'})
        finish(name, r, t0)
    if any(want(a) for a in ('expert_reap', 'expert_freq', 'expert_random')) or want_trained:
        model = load_model()
        reap, freq = dl.expert_importance(model, calib_xy, ac)
        rnd = np.random.default_rng(cfg['seed']).random(freq.shape)
        for name, sc in (('expert_reap', reap), ('expert_freq', freq), ('expert_random', rnd)):
            if not want(name):
                continue
            _cuda_reset()
            t0 = time.perf_counter()
            dl.set_expert_keep(model, dl.expert_keep(sc, counts_drop))
            r = _eval_both(model, data, cfg, ac)
            r.update({'removed_params': removed_experts, 'removed_fraction': removed_experts / total_expert,
                      'experts_removed': n_drop, 'matched_to': 'dt_routed'})
            finish(name, r, t0)
        dl.set_expert_keep(model, None)
    if want_trained:                       # prune by REAP, then fine-tune the survivors for the same steps (like-for-like with DT)
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        dl.set_expert_keep(model, dl.expert_keep(reap, counts_drop))
        r = _train_all(model, 'expert_reap_trained', get, cfg, cfg.get('expert_lr', _lrs(cfg)[0]), data, ac, log)
        r.update({'removed_params': removed_experts, 'removed_fraction': removed_experts / total_expert,
                  'experts_removed': n_drop, 'matched_to': 'dt_routed', 'lr': cfg.get('expert_lr', _lrs(cfg)[0])})
        finish('expert_reap_trained', r, t0)

    # ---- full fine-tuning, same batches and steps (fft_lr may be a list: one arm per learning rate)
    if want('fft'):
        lrs = _lrs(cfg)
        for lr in lrs:
            model = load_model()
            _cuda_reset()
            t0 = time.perf_counter()
            name = 'fft' if not isinstance(cfg['fft_lr'], (list, tuple)) else f'fft_lr{lr:g}'
            r = _train_all(model, name, get, cfg, lr, data, ac, log)
            r.update({'removed_params': 0, 'lr': lr})
            finish(name, r, t0)
    return out


def _lrs(cfg):
    return list(cfg['fft_lr']) if isinstance(cfg['fft_lr'], (list, tuple)) else [cfg['fft_lr']]


def _train_all(model, name, get, cfg, lr, data, ac, log):
    """All parameters trainable (the full-fine-tuning and trained-expert arms): AdamW, global grad-norm clip ``cfg['clip']``
    (default 1.0, the same clip the DT logits get), then the final evaluation."""
    ev = lambda t: _eval_both(model, data, cfg, ac)       # noqa: E731
    hist = dl.full_finetune(model, get, lr, cfg['steps'], ac, clip=cfg.get('clip', 1.0), eval_fn=ev,
                            eval_every=cfg['eval_every'], log=lambda t, l: log(name, t, round(l, 4)), micro=cfg.get('micro'))
    r = _eval_both(model, data, cfg, ac)
    r.update({'hist': hist, 'trained_steps': cfg['steps'], 'trainable_params': sum(p.numel() for p in model.parameters()),
              'clip': cfg.get('clip', 1.0)})
    return r


def _target_counts(model, data, cfg, ac):
    """Tokens per expert [L][E] on the target validation windows (the router is unchanged by deletion tuning)."""
    for m in model.moes():
        m.read_stats(reset=True)
    dl.evaluate(model, data['val_target'], cfg['eval_batch'], ac, with_load=False)
    return [m.read_stats(reset=True)['counts'] for m in model.moes()]


def _deletion_report(fr, counts, thresholds):
    """Per-expert deleted fractions, the share of experts losing more than X, and how the deletions follow the router."""
    gu, d = np.array(fr['w_gu']), np.array(fr['w_d'])
    tot = (gu * 2 + d) / 3                                    # w_gu holds 2/3 of an expert's weights
    cnt = np.array(counts, dtype=float)
    rho = [dl.spearman(tot[l], cnt[l]) for l in range(len(cnt))]
    rho = [r for r in rho if r == r]
    return {'deleted_per_expert_w_gu': gu.tolist(), 'deleted_per_expert_w_d': d.tolist(),
            'deleted_fraction_w_gu': float(gu.mean()), 'deleted_fraction_w_d': float(d.mean()),
            'share_experts_over': {str(x): float((tot > x).mean()) for x in thresholds},
            'expert_deleted_min_max': [float(tot.min()), float(tot.max())],
            'spearman_deleted_vs_target_load': float(np.mean(rho)) if rho else None,
            'target_counts': cnt.astype(int).tolist()}


# ------------------------------------------------------------------ v2: an ordered list of arms with a time budget
def run_specs(load_model, data, cfg, specs, save, ac=None, log=print, budget_s=None):
    """Run ``specs`` in the order given, saving each result as it finishes; stop when the next arm is expected to
    overrun ``budget_s`` seconds (expectation = the last arm of the same kind).  The base model is always measured first.

    spec kinds (all take a ``name``):
        dict(kind='wanda', eta, routed=True)                     one-shot Wanda masking
        dict(kind='dt', eta, mask_lr, seed, routed=True)         deletion tuning (alpha ramp, lambda, noise from ``cfg``)
        dict(kind='fft', lr, seed)                               all parameters trained
        dict(kind='expert', eta, trained=False, lr, seed)        whole-expert REAP deletion of round(eta * experts); trained:
                                                                 the survivors are then fine-tuned like the fft arm
    Training arms share ``cfg['steps']``, ``cfg['clip']`` and the batches (a seeded window order per ``seed``)."""
    t_start = time.perf_counter()
    dev = next(load_model().parameters()).device
    calib = [data['train'][i:i + cfg['eval_batch'], :-1].to(dev) for i in range(0, cfg['calib_windows'], cfg['eval_batch'])]
    calib_xy = [(c, torch.roll(c, -1, 1)) for c in calib]
    out, last_cost, cache = {}, {}, {}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'

    def finish(name, res, t0, spec):
        res.update({'spec': spec, 'gpu': gpu, 'cfg': cfg, 'train_windows': int(len(data['train'])),
                    'val_target_windows': int(len(data['val_target'])), 'val_off_windows': int(len(data['val_off'])),
                    'wall_s': time.perf_counter() - t0, 'peak_mem_gib': _cuda_peak_gib()})
        out[name] = res
        save(name, res)
        log(name, {k: res[k] for k in ('target', 'off') if k in res}, f"{res['wall_s']:.0f}s")
        return res

    def stats(model, routed):
        if routed not in cache:
            cache[routed] = dl.calibrate(model, calib, routed=routed, autocast_fn=ac)
        return cache[routed]

    model = load_model()
    _cuda_reset()
    t0 = time.perf_counter()
    r = _eval_both(model, data, cfg, ac)
    L = len(model.moes())
    total_expert, per_exp = dl.expert_params(model), dl.per_expert_params(model)
    n_experts_total = L * model.moes()[0].c.n_experts
    finish('base', r, t0, {'kind': 'base'})
    del model
    jacc = {}
    for spec in specs:
        name, kind = spec['name'], spec['kind']
        if budget_s is not None and time.perf_counter() - t_start + last_cost.get(kind, 0.0) > budget_s:
            log('budget reached, skipping', name)
            out[name] = {'skipped': 'budget'}
            continue
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        seed = spec.get('seed', 0)
        get = _to(dev, _batches(data, cfg['batch'], seed))
        if kind == 'wanda':
            st = stats(model, spec.get('routed', True))
            removed = dl.wanda_prune(model, st, spec['eta'], routed=spec.get('routed', True), scope=cfg['scope'])
            r = _eval_both(model, data, cfg, ac)
            r.update({'removed_params': removed, 'removed_fraction': removed / total_expert})
        elif kind == 'dt':
            routed = spec.get('routed', True)
            st = stats(model, routed)
            if spec['eta'] not in jacc:       # routed-calibrated vs router-blind one-shot masks at this eta
                ka = dl.wanda_keeps(model, stats(model, True), spec['eta'], True, cfg['scope'])
                kb = dl.wanda_keeps(model, stats(model, False), spec['eta'], False, cfg['scope'])
                jacc[spec['eta']] = dl.deleted_jaccard(ka, kb)
                del ka, kb
            tuner = dl.DeletionTuner(model, st, spec['eta'], routed=routed, noise=cfg['noise'], seed=seed, scope=cfg['scope'])
            init_frac = tuner.deleted_fraction()['all']
            tuner.set_hard(True)
            init_eval = _eval_both(model, data, cfg, ac)
            tuner.set_hard(False)
            ev = lambda t: _eval_both(model, data, cfg, ac)       # noqa: E731, F821
            hist = dl.train_deletion(model, tuner, get, spec['mask_lr'], cfg['alpha'], cfg['lam'], cfg['steps'], ac, eval_fn=ev,
                                     eval_every=cfg['eval_every'], log=lambda t, l: log(name, t, round(l, 4)),
                                     micro=cfg.get('micro'), clip=cfg.get('clip', 1.0))
            tuner.set_hard(True)
            r = _eval_both(model, data, cfg, ac)
            fr = tuner.deleted_fraction()
            counts = _target_counts(model, data, cfg, ac)
            r.update(_deletion_report(fr, counts, cfg['thresholds']))
            r.update({'init_deleted_all': init_frac, 'init_hard_eval': init_eval, 'removed_params': tuner.removed_params(),
                      'removed_fraction': fr['all'], 'hist': hist, 'jaccard_routed_vs_blind_oneshot': jacc[spec['eta']],
                      'final_dynamics': hist and next((h['dynamics'] for h in reversed(hist) if 'dynamics' in h), None)})
            del tuner
        elif kind == 'fft':
            r = _train_all(model, name, get, cfg, spec['lr'], data, ac, log)
            r.update({'removed_params': 0, 'lr': spec['lr']})
        elif kind == 'expert':
            n_drop = int(round(spec['eta'] * n_experts_total))
            counts_drop = dl.drop_counts(n_drop, L)
            if 'reap' not in cache:
                cache['reap'] = dl.expert_importance(model, calib_xy, ac)[0]
            dl.set_expert_keep(model, dl.expert_keep(cache['reap'], counts_drop))
            removed = sum(counts_drop) * per_exp
            if spec.get('trained'):
                r = _train_all(model, name, get, cfg, spec['lr'], data, ac, log)
                r['lr'] = spec['lr']
            else:
                r = _eval_both(model, data, cfg, ac)
            r.update({'removed_params': removed, 'removed_fraction': removed / total_expert, 'experts_removed': n_drop})
        else:
            raise ValueError(f'unknown spec kind {kind!r}')
        del model
        finish(name, r, t0, spec)
        last_cost[kind] = out[name]['wall_s']
    return out


# ------------------------------------------------------------------ the v2 target corpus (WikiText-103, unseen by the checkpoint)
def wikitext_docs(lines):
    """Group the raw WikiText lines into articles: a new article starts at a level-1 title line `` = Title = ``."""
    import re
    title = re.compile(r'^ = [^=].* = \n?$')
    docs, cur = [], []
    for ln in lines:
        if title.match(ln) and cur:
            docs.append(''.join(cur))
            cur = []
        cur.append(ln)
    if cur:
        docs.append(''.join(cur))
    return docs


def token_stream(docs, encode, eot, max_tokens):
    """Tokenise whole documents (``encode``: list[str] -> list[list[int]]) in order, each followed by ``eot``, until at
    least ``max_tokens`` are collected, then cut to exactly ``max_tokens``.  Returns (uint16 array, meta with the token and
    document counts and the sha256 of the array bytes: the corpus fingerprint)."""
    import hashlib
    parts, n, nd = [], 0, 0
    for i in range(0, len(docs), 256):
        for t in encode(docs[i:i + 256]):
            parts.append(np.asarray(t + [eot], dtype=np.uint16))
            n += len(t) + 1
            nd += 1
            if n >= max_tokens:
                break
        if n >= max_tokens:
            break
    arr = np.concatenate(parts)[:max_tokens] if parts else np.zeros(0, np.uint16)
    return arr, {'tokens': int(len(arr)), 'docs': nd, 'sha256': hashlib.sha256(arr.tobytes()).hexdigest()}
