"""results/, logs/ and traces/  ->  docs/data.js  (one global, MOELAB = {...}), trimmed for the web.

    python tools/export_site.py [profile] [--out FILE]   (after `modal volume get` has pulled results/ logs/ traces/)

Per run: curves (thinned), evaluations, the seam, family similarity, throughput and cost.
Per selected run: frames of the per-layer, per-expert load from the training log, for the animated heatmaps.
Analyses (ana_*.json) are copied with their large matrices trimmed.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAMES = {   # run -> number of animation frames of the expert-load heatmap
    'bal-none': 48, 'bal-none-sigmoid': 32, 'bal-aux': 48, 'bal-aux-1e-3': 32, 'bal-bias-seq': 48, 'bal-bias': 32,
    'bal-bias-fast': 32, 'bal-cf1': 24, 'up-slice': 48, 'up-drop': 48, 'up-copy': 24, 'up-partition': 24,
    'moe-scratch': 40, 'grow-clone': 40, 'grow-clone-prob': 40, 'grow-drop': 40, 'grow-clone-nobal': 40,
    'grow-clone-prob-nobal': 40, 'grow-clone-k32': 24, 'stageA': 24,
}


def thin(xs, n=200):
    if len(xs) <= n:
        return list(range(len(xs)))
    k = len(xs) / n
    return sorted(set([int(i * k) for i in range(n)] + [len(xs) - 1]))


def r4(x):
    return None if x is None else round(float(x), 4)


def run_view(r):
    c = r['cfg']
    keep = ('name', 'ffn', 'n_experts', 'top_k', 'd_expert', 'd_shared', 'score', 'route_scale', 'norm_topk', 'balance',
            'aux_alpha', 'aux_scope', 'aux_window', 'router', 'hash_seed', 'seq_aux', 'bias_gamma', 'z_loss', 'capacity_factor', 'router_fp32', 'router_init',
            'init', 'prob_select', 'prob_tokens', 't0', 'tokens', 'seed', 'd_ff', 'n_group', 'topk_group')
    cur = r['curve']
    idx = thin(cur['tokens'])
    fam = [None if f is None else [r4(v) for v in f] for f in r['evals'].get('family_sim', [])]
    return {
        'cfg': {k: c.get(k) for k in keep}, 'counts': r['counts'],
        'final_val': r['final_val'], 'final_train': r['final_train'], 'diverged': r['diverged'],
        'tok_per_s': r['tok_per_s'], 'peak_gib': r['peak_mem_bytes'] / 2 ** 30, 'wall_s': r['wall_s'],
        'cost_usd': r['cost_usd'], 'gpu': r['gpu'], 't0': r['t0'], 't_end': r['t_end'],
        'curve': {k: [r4(cur[k][i]) if k != 'tokens' else cur[k][i] for i in idx] for k in
                  ('tokens', 'loss', 'aux', 'gnorm', 'rgnorm', 'maxvio', 'maxvio_max', 'dead', 'entropy', 'z', 'dropped')
                  + tuple(k for k in ('sparsity',) if k in cur)},   # ReMoE's achieved sparsity: present only in the ReLU runs, so every other run exports as before
        'evals': {'tokens': r['evals']['tokens'], 'val': r['evals']['val'], 'family_sim': fam},
        'seam': r['seam'], 'samples': r.get('samples', []),
    }


def frames(name, n, logs):
    p = logs / f'{name}.jsonl'
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
    rows = [r for r in rows if 'layers' in r]
    if not rows:
        return None
    pick = np.unique(np.geomspace(1, len(rows), n).astype(int) - 1)
    out = {'tokens': [], 'loss': [], 'share': [], 'dead': [], 'maxvio': []}
    for i in pick:
        r = rows[i]
        L = np.array([l['counts'] for l in r['layers']], dtype=float)
        share = L / L.sum(1, keepdims=True).clip(1) * L.shape[1]
        out['tokens'].append(r['tokens']); out['loss'].append(r['loss'])
        out['share'].append(np.round(share, 2).tolist())
        out['dead'].append(int((L == 0).sum())); out['maxvio'].append(r4(np.mean([l['maxvio'] for l in r['layers']])))
    return out


def main(profile='full', *argv):
    out_path = Path(argv[argv.index('--out') + 1]) if '--out' in argv else ROOT / 'docs' / 'data.js'
    res = Path(os.environ.get('MOELAB_RESULTS', ROOT / 'results')) / profile
    logs = Path(os.environ.get('MOELAB_LOGS', ROOT / 'logs')) / profile
    out = {'profile': profile, 'runs': {}, 'frames': {}, 'ana': {}, 'bench': {}}
    for p in sorted(res.glob('run_*.json')):
        out['runs'][p.stem[4:]] = run_view(json.loads(p.read_text()))
    for name, n in FRAMES.items():
        f = frames(name, n, logs)
        if f:
            out['frames'][name] = f
    for p in sorted(res.glob('ana_*.json')):
        d = json.loads(p.read_text())
        if p.stem.startswith('ana_model_'):
            d.pop('similarity_mid', None) if 'up-' not in p.stem and 'grow' not in p.stem else None
            d['reap'] = [[r4(v) for v in l] for l in d['reap']]
            d['maxabs'] = [[r4(v) for v in l] for l in d['maxabs']]
            d['class_expert'] = [[[round(v, 4) for v in row] for row in l] for l in d['class_expert']]
            d['topic_expert'] = [[[round(v, 4) for v in row] for row in l] for l in d['topic_expert']]
        out['ana'][p.stem[4:]] = d
    for p in sorted(res.glob('bench_throughput_*.json')):
        d = json.loads(p.read_text())
        out['bench'][d['gpu']] = d
    enc = None
    for k, d in out['ana'].items():
        if 'example_tokens' in d:
            if enc is None:
                import tiktoken
                enc = tiktoken.get_encoding('gpt2')
            d['example_text'] = [enc.decode([t]) for t in d['example_tokens']]
    dst = out_path
    dst.parent.mkdir(exist_ok=True)
    dst.write_text('window.MOELAB = ' + json.dumps(out, separators=(',', ':'), default=float) + ';\n', encoding='utf-8')
    print(f"wrote {dst} ({dst.stat().st_size / 1024:.0f} KiB): {len(out['runs'])} runs, {len(out['frames'])} animations, "
          f"{len(out['ana'])} analyses")


if __name__ == '__main__':
    main(*sys.argv[1:])
