"""Descriptive summary of the first monitored run (issue #23): results/full/ana_mon_ref.json.

    python tools/monitor_report.py [--results results/full] [--logs logs/full] [--out results/full/ana_mon_ref.json]

Reads run_mon-ref.json and logs/full/mon-ref.jsonl (the `bal-bias-seq` recipe with `monitor=True`) and the five `bal-bias-seq`
run files (seeds 0 to 4, the same recipe without monitoring).  Nothing is interpreted: it copies and averages logged values.
  * `final_row` / `last10_mean`: every curve key (the usual ones and the `mon_*` ones) at the last logged row and the mean of the
    last 10 rows (the last row covers a 5-step window, the others 10);
  * `final_layers`: the per-layer values of the last row (window MaxVio, the monitor block, the simulated rank loads);
  * `probe_final` / `probe_first`: the eval-time probes (fp32-versus-bf16 router flips, actual versus forced-uniform routing on the
    same inputs), averaged over the layers;
  * `vs_bal_bias_seq`: final validation loss, the 20 evaluation points, the logged training loss and a few shared curve keys against
    seed 0 of the unmonitored run, and the spread of the same quantities over its five seeds.
Every number in README / docs about this run is read from this file (a test recomputes it).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARED = ('loss', 'maxvio', 'maxvio_max', 'dead', 'entropy', 'z', 'gnorm', 'rgnorm', 'aux')
LAYER_KEYS = ('mv_mb_mean', 'mv_mb_max', 'mv_seq_mean', 'mv_seq_p95', 'mv_seq_max', 'q_max', 'q_ent', 'q_max1_max2', 'q_rms',
              'topk_mass', 'en_max_med', 'en_min_med', 'rank_maxvio', 'rank_maxvio_greedy', 'fan_rank_mean')
PROBE_KEYS = ('mv_mb', 'mv_seq_mean', 'mv_seq_p95', 'mv_seq_max', 'q_max', 'q_ent', 'q_rms', 'q_max1_max2')


def r6(x):
    return None if x is None else round(float(x), 6)


def _run(results, name):
    return json.loads((Path(results) / f'run_{name}.json').read_text())


def _rows(logs, name):
    return [json.loads(x) for x in (Path(logs) / f'{name}.jsonl').read_text().splitlines() if x.strip()]


def _scalar_keys(curve):
    return [k for k, v in curve.items() if k != 'tokens' and v and not any(isinstance(x, list) for x in v)]


def _tail(curve, n=10):
    """(last value, mean of the last n) per key; None where the key is None at those rows (e.g. no shared expert)."""
    final, mean = {}, {}
    for k in _scalar_keys(curve):
        v = curve[k]
        final[k] = r6(v[-1])
        tail = v[-n:]
        mean[k] = None if any(x is None for x in tail) else r6(np.mean(tail))
    return final, mean


def _probe(p):
    flip = p['flip']
    out = dict(
        flip_slot_mean=r6(np.mean([x['slot_flip'] for x in flip])), flip_slot_max=r6(max(x['slot_flip'] for x in flip)),
        flip_token_mean=r6(np.mean([x['token_flip'] for x in flip])), flip_token_max=r6(max(x['token_flip'] for x in flip)),
        flip_token_min=r6(min(x['token_flip'] for x in flip)), n_layers=len(flip))
    u = p['uniform']
    out['actual'] = {k: r6(np.mean([x[k] for x in u['actual']])) for k in PROBE_KEYS}
    out['uniform'] = {k: r6(np.mean([x[k] for x in u['uniform']])) for k in PROBE_KEYS}
    out['reference'] = {k: r6(v) for k, v in u['reference'].items()}
    out['floor_mb'], out['floor_seq'] = r6(u['floor_mb']), r6(u['floor_seq'])
    return out


def _position(x, seeds):
    """Where one value falls against the five values of the unmonitored seeds: below their minimum, inside, or above their maximum."""
    lo, hi = min(seeds), max(seeds)
    return dict(value=r6(x), seed_min=r6(lo), seed_max=r6(hi), position='below' if x < lo else 'above' if x > hi else 'inside')


def analyse(results, logs):
    run, rows = _run(results, 'mon-ref'), _rows(logs, 'mon-ref')
    ref = _run(results, 'bal-bias-seq')
    cfg = run['cfg']
    final, mean10 = _tail(run['curve'])
    last = rows[-1]
    layers = last['layers']
    fl = {k: [r6(l['mon'][k]) for l in layers] for k in LAYER_KEYS}
    fl['window_maxvio'] = [r6(l['maxvio']) for l in layers]
    fl['rank_load'] = [[int(x) for x in l['mon']['rank_load']] for l in layers]
    fl['calls'] = [int(l['mon']['calls']) for l in layers]
    probes = run['monitor']['probes']
    # same recipe, no monitoring: seed 0 and the five-seed spread
    seeds = [_run(results, 'bal-bias-seq' if s == 0 else f'bal-bias-seq-s{s}') for s in range(5)]
    va, vb = np.array(run['evals']['val']), np.array(ref['evals']['val'])
    la, lb = np.array(run['curve']['loss']), np.array(ref['curve']['loss'])
    spread = {'final_val': [r6(s['final_val']) for s in seeds], 'tok_per_s': [r6(s['tok_per_s']) for s in seeds]}
    for k in ('maxvio', 'maxvio_max', 'entropy', 'z', 'gnorm', 'aux'):
        spread[k + '_last10'] = [r6(np.mean(s['curve'][k][-10:])) for s in seeds]
    shared = {k: dict(mon_ref_last10=mean10[k], ref_last10=r6(np.mean(ref['curve'][k][-10:])),
                      mon_ref_final=final[k], ref_final=r6(ref['curve'][k][-1])) for k in SHARED if k in mean10}
    vs = dict(
        reference='bal-bias-seq', same_eval_tokens=run['evals']['tokens'] == ref['evals']['tokens'],
        final_val=r6(run['final_val']), ref_final_val=r6(ref['final_val']), final_val_diff=r6(run['final_val'] - ref['final_val']),
        final_train=r6(run['final_train']), ref_final_train=r6(ref['final_train']),
        eval_diff=[r6(x) for x in va - vb], eval_diff_abs_max=r6(np.abs(va - vb).max()), eval_diff_abs_mean=r6(np.abs(va - vb).mean()),
        n_evals=len(va), n_evals_mon_ref_higher=int((va > vb).sum()),
        train_loss_diff_abs_mean=r6(np.abs(la - lb).mean()), train_loss_diff_first5=[r6(x) for x in (la - lb)[:5]],
        train_loss_diff_last10_mean=r6(np.mean(la[-10:]) - np.mean(lb[-10:])), shared_keys=shared,
        five_seed_spread=spread, five_seed_final_val_range=[r6(min(spread['final_val'])), r6(max(spread['final_val']))],
        five_seed_final_val_sd=r6(np.std(spread['final_val'], ddof=1)),
        config_differences={k: [cfg[k], ref['cfg'][k]] for k in sorted(set(cfg) & set(ref['cfg']))
                            if k not in ('name', 'save') and cfg[k] != ref['cfg'][k]},
        config_keys_only_in_mon_ref=sorted(set(cfg) - set(ref['cfg'])),
        config_keys_only_in_reference=sorted(set(ref['cfg']) - set(cfg)),
        position_in_five_seeds={k: _position(v, spread[k] if k in ('final_val', 'tok_per_s') else spread[k + '_last10'])
                                for k, v in (('final_val', run['final_val']), ('tok_per_s', run['tok_per_s']),
                                             *((k, mean10[k]) for k in ('maxvio', 'maxvio_max', 'entropy', 'z', 'gnorm', 'aux')))},
        throughput=dict(tok_per_s=r6(run['tok_per_s']), ref_tok_per_s=r6(ref['tok_per_s']),
                        peak_gib=r6(run['peak_mem_bytes'] / 2 ** 30), ref_peak_gib=r6(ref['peak_mem_bytes'] / 2 ** 30),
                        wall_s=r6(run['wall_s']), ref_wall_s=r6(ref['wall_s']), cost_usd=r6(run['cost_usd']), ref_cost_usd=r6(ref['cost_usd']),
                        gpu=run['gpu'], ref_gpu=ref['gpu']))
    return dict(
        run='mon-ref', recipe_of='bal-bias-seq', gpu=run['gpu'], backend=cfg['backend'], monitor_ranks=cfg['monitor_ranks'],
        monitor_nodes=cfg['monitor_nodes'], nonfinite_guard=cfg['nonfinite_guard'], seed=cfg['seed'], steps=run['steps'],
        final_val=r6(run['final_val']), cost_usd=r6(run['cost_usd']), n_rows=len(rows), final_step=int(last['step']),
        final_tokens=int(last['tokens']), first_row=_tail({k: v[:1] for k, v in run['curve'].items()}, 1)[0],
        final_row=final, last10_mean=mean10, final_layers=fl,
        probe_tokens=[int(t) for t in probes['tokens']], probe_first=_probe(probes['probe'][0]), probe_final=_probe(probes['probe'][-1]),
        probe_n_eval_windows=4, vs_bal_bias_seq=vs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(ROOT / 'results' / 'full'))
    ap.add_argument('--logs', default=str(ROOT / 'logs' / 'full'))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'full' / 'ana_mon_ref.json'))
    a = ap.parse_args()
    res = analyse(a.results, a.logs)
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('run', 'backend', 'final_val', 'final_step')}, indent=1))


if __name__ == '__main__':
    main()
