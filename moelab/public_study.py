"""The analysis stages of the public-model study (router statistics, expert-parallel simulation, expert pruning), as a plain
function so that the Modal driver (``tools/modal_public.py``) and a CPU rehearsal on a tiny checkpoint (``tests/unit/``) run the
same code.  Nothing here touches Modal, the network or the file system except through the ``save`` callback it is given.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import hf_moe

FRACS = (0.125, 0.25, 0.5)
RANDOM_SEEDS = (0, 1, 2)


def run_stages(model, calib, ev, out, save, fracs=FRACS, seeds=RANDOM_SEEDS, batch=8, log=None):
    """Run stages calibration -> A (router statistics) -> C (EP simulation) -> D (pruning) on token tensors ``calib`` and ``ev``
    ([S, T] int64) and fill the dict ``out`` in place (it must already hold ``timing_s``).  ``save(stage_name)`` is called after
    each stage so that a caller can persist what exists so far.  Returns ``out``."""
    log = log or (lambda *a: print(*a, flush=True))
    k = hf_moe.n_experts_topk(model)[1]

    # calibration: routing counts + REAP-style scores
    t = time.time()
    with hf_moe.Recorder(model) as rec, hf_moe.ReapScorer(model) as sc:
        hf_moe.run_batches(model, calib, batch=batch, rec=rec)
    calib_counts = np.array(rec.stats()['counts'])
    reap, reap_n = sc.result()
    out['timing_s']['calibration'] = time.time() - t
    out['reap_calibration'] = {'score': reap.tolist(), 'assignments': reap_n.astype(int).tolist(), 'definition':
                               'mean over calibration tokens routed to the expert of gate weight x L2 norm of the expert output'}
    out['calibration_counts'] = calib_counts.tolist()
    save('calibration')

    # A: router statistics on the held-out sample (also gives the baseline NLL in the same pass)
    t = time.time()
    with hf_moe.Recorder(model) as rec:
        base_nll, n_tok = 0.0, 0
        for i in range(0, len(ev), batch):
            x = ev[i:i + batch]
            rec.set_shape(*x.shape)
            a, b = hf_moe.nll(model, x, batch=batch)
            base_nll, n_tok = base_nll + a, n_tok + b
    st = rec.stats()
    ev_counts = np.array(st['counts'])
    out['timing_s']['eval_pass'] = time.time() - t
    out['A_router'] = {**st, **hf_moe.load_summary(ev_counts), 'definitions': hf_moe.__doc__.split('Definitions used')[1].strip()}
    out['A_router']['tokens_per_s_eval_pass'] = n_tok / out['timing_s']['eval_pass']
    out['base'] = {'nll': base_nll / n_tok, 'ppl': float(np.exp(base_nll / n_tok)), 'predicted_tokens': n_tok}
    save('A_router')

    # C: expert-parallel simulation at 8 virtual GPUs (fit on calibration counts, measured on evaluation counts)
    out['C_ep'] = {'G': 8, **hf_moe.ep_summary(calib_counts, ev_counts, G=8)}
    save('C_ep')

    # D: expert pruning, perplexity on the held-out sample
    t = time.time()
    rng_scores = {s: np.random.default_rng(1000 + s).random(reap.shape) for s in seeds}
    D = {'fracs': list(fracs), 'seeds_random': list(seeds), 'base_nll': out['base']['nll'], 'results': {}}
    for f in fracs:
        row = {}
        for crit, score in [('reap', reap), ('frequency', calib_counts.astype(float))] + \
                           [(f'random_s{s}', rng_scores[s]) for s in seeds]:
            keep = hf_moe.keep_mask(score, f, min_keep=k)
            with hf_moe.Pruner(model, keep):
                a, b = hf_moe.nll(model, ev, batch=batch)
            row[crit] = {'nll': a / b, 'ppl': float(np.exp(a / b)), 'delta_nll': a / b - out['base']['nll'],
                         'experts_kept_per_layer': int(keep[0].sum())}
        D['results'][str(f)] = row
        log('prune', f, {c: round(v['delta_nll'], 4) for c, v in row.items()})
        out['D_prune'] = D
        out['timing_s']['pruning'] = time.time() - t
        save(f'D_prune_{f}')
    out['D_prune'] = D
    out['timing_s']['pruning'] = time.time() - t
    return out


def describe(model, model_id, gpu, dtype, torch_version, transformers_version, smoke, sample):
    """The header of the result file (what was run, on what)."""
    E, k = hf_moe.n_experts_topk(model)
    return {'model': model_id, 'revision': getattr(model.config, '_commit_hash', None), 'family': hf_moe.family_of(model).name,
            'gpu': gpu, 'dtype': dtype, 'torch': torch_version, 'transformers': transformers_version,
            'layers': len(hf_moe.gates(model)), 'hidden_layers': int(model.config.num_hidden_layers), 'experts': E, 'top_k': k,
            'smoke': smoke, 'sample': sample, 'timing_s': {}}


def tiny_sample(vocab, n_seq, seq, seed=0):
    """A deterministic random token sample [n_seq, seq] (rehearsals only: no text, no network)."""
    return torch.from_numpy(np.random.default_rng(seed).integers(0, vocab, (n_seq, seq))).long()
