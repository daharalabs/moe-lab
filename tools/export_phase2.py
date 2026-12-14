"""Phase-2 results -> docs/phase2.json (numbers quoted in README.md, see docs/claims.yaml) and docs/phase2.js (the companion page).

    python tools/export_phase2.py            write both files
    python tools/export_phase2.py --check    exit 1 if either file differs from what the results files give

Sources: results/full/run_*.json (+ ana_gb_summary.json, ana_ep_*.json, ana_model_*.json), results/ep/*.json,
results/studies/*_v2.json, results/dispatch/run1.jsonl, results/public/{olmoe,qwen4}/*_study.json, results/sinkhorn/*.json, results/deletion/{seed0,v2}/*.json.  Nothing here is typed in: every value is read from those files or computed from them by the
rules below.

  pass rule      a loss difference counts if |dval| > 0.09 and both seeds agree in sign; a mechanism metric counts if it
                 changes at least 2x on both seeds.
  MaxVio         mean of the last 20 logged values of the layer-averaged MaxVio (run_*.json curve['maxvio']).
  dead           dead experts at the last log (curve['dead'][-1]).
  excess         max/mean GPU load minus 1.
  cost           container seconds x GPUs x price per GPU-hour / 3600 for benchmarks; sum of cost_usd for training runs.
"""
import glob
import json
import re
import statistics as S
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
R = ROOT / 'results' / 'full'
EP = ROOT / 'results' / 'ep'
ST = ROOT / 'results' / 'studies'
THRESH = 0.09


def J(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def r6(x):
    return None if x is None or (isinstance(x, float) and x != x) else round(float(x), 6)


def run(n):
    d = J(R / f'run_{n}.json')
    c = d['curve']
    return dict(name=n, val=r6(d['final_val']), maxvio=r6(np.mean(c['maxvio'][-20:])), dead=int(c['dead'][-1]),
                tok_s=r6(d['tok_per_s']), peak_gib=r6(d['peak_mem_bytes'] / 2 ** 30), gpu=d['gpu'], cost_usd=r6(d['cost_usd']),
                wall_s=r6(d['wall_s']), n_experts=d['cfg']['n_experts'], top_k=d['cfg']['top_k'], d_expert=d['cfg']['d_expert'],
                recompute=bool(d['cfg'].get('recompute')))


def loss_verdict(d0, d1):
    if d0 > THRESH and d1 > THRESH:
        return 'loses'
    if d0 < -THRESH and d1 < -THRESH:
        return 'wins'
    return 'inconclusive'


def mech(base, arm):
    """Ratio base/arm of a lower-is-better metric on each seed; counts if >= 2x or <= 0.5x on both seeds."""
    rs = [b / a if a else None for b, a in zip(base, arm)]
    if None in rs:
        return dict(ratio=[r6(x) for x in rs], counts=False)
    return dict(ratio=[r6(x) for x in rs], counts=all(x >= 2 for x in rs) or all(x <= 0.5 for x in rs))


def sweep(base, arms, extra=None):
    """base = (run seed0, run seed1); arms = [(id, label, run0, run1)]; returns the study block."""
    b = [run(base[0]), run(base[1])]
    out = dict(baseline=dict(seeds=b, seed_gap=r6(b[1]['val'] - b[0]['val'])), arms={}, order=[a[0] for a in arms])
    for aid, label, n0, n1 in arms:
        s = [run(n0), run(n1)] if n1 else [run(n0)]
        a = dict(label=label, seeds=s)
        if n1:
            a['dval'] = [r6(x['val'] - y['val']) for x, y in zip(s, b)]
            a['loss_verdict'] = loss_verdict(*a['dval'])
            a['maxvio_mech'] = mech([x['maxvio'] for x in b], [x['maxvio'] for x in s])
        else:
            a['dval'] = [r6(s[0]['val'] - b[0]['val'])]
        if extra:
            extra(a, n0, n1)
        out['arms'][aid] = a
    return out


def build_training():
    t = {}
    # ---- #8 global-batch balancing
    gbs = J(R / 'ana_gb_summary.json')
    t['gb'] = sweep(('bal-aux-1e-3', 'bal-aux-1e-3-s1'), [
        ('w8', 'W=8', 'bal-gb-w8', 'bal-gb-w8-s1'), ('w64', 'W=64', 'bal-gb-w64', 'bal-gb-w64-s1'),
        ('seq', 'per sequence', 'bal-aux-seq', None)],
        extra=lambda a, n0, n1: a.update(scope=[r6(gbs[n]['scope']) for n in (n0, n1) if n],
                                         mi=[r6(gbs[n]['mi']) for n in (n0, n1) if n]))
    t['gb']['baseline']['scope'] = [r6(gbs[n]['scope']) for n in ('bal-aux-1e-3', 'bal-aux-1e-3-s1')]
    t['gb']['baseline']['mi'] = [r6(gbs['bal-aux-1e-3']['mi']), r6(gbs['bal-aux-1e-3-s1']['mi'])]
    # transient imbalance (3M-27M tokens) from the training logs
    tr = {}
    for n in ('bal-aux-1e-3', 'bal-aux-1e-3-s1', 'bal-gb-w8', 'bal-gb-w8-s1', 'bal-gb-w64', 'bal-gb-w64-s1'):
        rows = [json.loads(x) for x in (ROOT / 'logs' / 'full' / f'{n}.jsonl').read_text().splitlines()]
        rows = [x for x in rows if 3e6 <= x['tokens'] <= 27e6]
        tr[n] = dict(maxvio_peak=r6(max(np.mean([l['maxvio'] for l in x['layers']]) for x in rows)),
                     dead_peak=int(max(max(l['dead'] for l in x['layers']) for x in rows)))
    t['gb']['transient'] = tr
    # ---- #9 group-limited routing
    import group_report as G

    def ep_extra(a, n0, n1):
        rows = [G.row(n) for n in (n0, n1)]
        a['gpus_per_token'] = [r6(x['span']) for x in rows]
        a['a2a_mib'] = [r6(x['mb']) for x in rows]
    t['group'] = sweep(('bal-bias', 'bal-bias-s1'), [
        ('m4', 'm=4 of 8 groups', 'rt-group-g8-m4', 'rt-group-g8-m4-s1'), ('m2', 'm=2 of 8 groups', 'rt-group-g8-m2', 'rt-group-g8-m2-s1'),
        ('m1', 'm=1 of 8 groups', 'rt-group-g8-m1', 'rt-group-g8-m1-s1')], extra=ep_extra)
    base_rows = [G.row('bal-bias'), G.row('bal-bias-s1')]
    # bal-bias (seed 0) has no checkpoint, so its placement row is missing: the seed-1 value stands in for both seeds
    sp, mb = base_rows[1]['span'], base_rows[1]['mb']
    t['group']['baseline']['gpus_per_token'] = [r6(sp), r6(sp)]
    t['group']['baseline']['a2a_mib'] = [r6(mb), r6(mb)]
    for a in t['group']['arms'].values():
        a['gpus_mech'] = mech(t['group']['baseline']['gpus_per_token'], a['gpus_per_token'])
    # ---- #10 hash routing
    def hash_extra(a, n0, n1):
        a['topic_mi'] = [r6(np.mean(J(R / f'ana_model_{n}.json')['mi_topic'])) for n in (n0, n1)]
        a['tok_s_ratio'] = [r6(x['tok_s'] / y['tok_s']) for x, y in zip(a['seeds'], t['hash_base'])]
    t['hash_base'] = [run('bal-bias'), run('bal-bias-s1')]
    t['hash'] = sweep(('bal-bias', 'bal-bias-s1'), [('hash', 'hash routing', 'rt-hash', 'rt-hash-s1')], extra=hash_extra)
    del t['hash_base']
    # ---- #17 granularity, #18 shared, #19 dense-first (baseline bal-bias-seq, 64 x 128, top-8)
    bs = ('bal-bias-seq', 'bal-bias-seq-s1')
    t['gran'] = sweep(bs, [(f'e{e}', f'{e}x{8192 // e}', f'gran-{e}x{8192 // e}', f'gran-{e}x{8192 // e}-s1')
                           for e in (8, 16, 32, 128, 256)])
    t['gran']['arms']['e8']['label'] = '8x1024 (top-1)'
    for e in (16, 32, 128, 256):
        t['gran']['arms'][f'e{e}']['label'] = f'{e}x{8192 // e}'
    t['shared'] = sweep(bs, [('rs1', 'shared, scale 1', 'shared-rs1', 'shared-rs1-s1'), ('rs2p5', 'shared, scale 2.5', 'shared-rs2.5', 'shared-rs2.5-s1')])
    t['densefirst'] = sweep(bs, [('df1', 'first layer dense', 'df-1', 'df-1-s1'), ('df3', 'first 3 dense', 'df-3', 'df-3-s1'),
                                 ('dfalt', 'alternating dense / MoE', 'df-alt', 'df-alt-s1')])
    return t


# ---------------------------------------------------------------- expert parallelism (results/ep)
def pick(d, shape, ep, routing, overlap=False, backend='bmm'):
    m = [r for r in d['runs'] if (r['shape'], r['ep'], r['routing'], r['overlap'], r['backend']) == (shape, ep, routing, overlap, backend)]
    return m


def build_ep():
    d = J(EP / 'bench_h100x8.json')
    v2 = J(EP / 'overlap_v2_h100x8.json')
    out = dict(device=d['meta']['device'], world=d['meta']['world'], torch=d['meta']['torch'], rows={}, shapes=['tier0', 'large'], eps=[1, 2, 4, 8])
    for sh in out['shapes']:
        for e in out['eps']:
            for rt in ('even', 'collapsed', 'natural'):
                r = pick(d, sh, e, rt)[0]
                b = r['breakdown_ms']
                out['rows'][f'{sh}_ep{e}_{rt}'] = dict(
                    step_ms=r6(r['step_ms']), tok_s=r6(r['tokens_per_s_per_gpu']), a2a_share=r6(r['a2a_share']), peak_gib=r6(r['peak_gib']),
                    rank_max_mean=r6(r['rows_max_over_mean']), bytes_ratio=r6(r.get('bytes_ratio')), a2a_gb_s=r6(r.get('a2a_gb_per_s')),
                    forward=r6(b['forward']), backward=r6(b['backward']), grad_sync=r6(b['grad_sync']), optimizer=r6(b['optimizer']),
                    a2a_fwd=r6(b['a2a_fwd']), a2a_bwd=r6(b['a2a_bwd']), permute=r6(b['permute']), expert=r6(b['expert']))
    rw = out['rows']
    out['dp_vs_ep8_even'] = {sh: dict(ep1_tok_s=rw[f'{sh}_ep1_even']['tok_s'], ep8_tok_s=rw[f'{sh}_ep8_even']['tok_s'],
                                      pct=r6(100 * (rw[f'{sh}_ep8_even']['tok_s'] / rw[f'{sh}_ep1_even']['tok_s'] - 1)))
                             for sh in out['shapes']}
    out['collapse_slowdown_ep8'] = {sh: r6(rw[f'{sh}_ep8_collapsed']['step_ms'] / rw[f'{sh}_ep8_even']['step_ms']) for sh in out['shapes']}
    bal = [r for r in d['runs'] if r['routing'] == 'even' and r['ep'] > 1 and not r['overlap'] and r['backend'] == 'bmm']
    out['bytes_ratio_even'] = dict(min=r6(min(r['bytes_ratio'] for r in bal)), max=r6(max(r['bytes_ratio'] for r in bal)))
    out['a2a_gb_s_even_ep2_ep8'] = dict(min=r6(min(r['a2a_gb_per_s'] for r in bal if r['ep'] in (2, 8))),
                                        max=r6(max(r['a2a_gb_per_s'] for r in bal if r['ep'] in (2, 8))))
    # overlap: v1 = every off/on pair in bench_h100x8 (bmm and loop backends); v2 = interleaved repeats in overlap_v2
    pairs = []
    for sh in out['shapes']:
        for e in (2, 4, 8):
            for rt in ('even', 'collapsed', 'natural'):
                for be in ('bmm', 'loop'):
                    off, on = pick(d, sh, e, rt, False, be), pick(d, sh, e, rt, True, be)
                    if off and on:
                        pairs.append(on[0]['step_ms'] / off[0]['step_ms'])
    out['overlap_v1'] = dict(pairs=len(pairs), slower=sum(p > 1 for p in pairs), min_ratio=r6(min(pairs)), max_ratio=r6(max(pairs)))
    ov = {}
    for sh in out['shapes']:
        for e in (4, 8):
            off = [r['step_ms'] for r in pick(v2, sh, e, 'even', False)]
            on = [r['step_ms'] for r in pick(v2, sh, e, 'even', True)]
            v1off, v1on = pick(d, sh, e, 'even', False)[0]['step_ms'], pick(d, sh, e, 'even', True)[0]['step_ms']

            def comp(flag):
                rs = pick(v2, sh, e, 'even', flag)
                keys = ('forward', 'backward', 'grad_sync', 'optimizer', 'permute', 'expert', 'a2a_fwd')
                return {k: (None if rs[0]['breakdown_ms'][k] is None else r6(np.mean([r['breakdown_ms'][k] for r in rs]))) for k in keys}
            ov[f'{sh}_ep{e}'] = dict(off=[r6(x) for x in off], on=[r6(x) for x in on], ratio=r6(S.median(on) / S.median(off)),
                                     v1_off=r6(v1off), v1_on=r6(v1on), v1_ratio=r6(v1on / v1off), off_mean=r6(np.mean(off)), on_mean=r6(np.mean(on)),
                                     comp_off=comp(False), comp_on=comp(True), spread=r6(max(max(on) / min(on), max(off) / min(off)) - 1))
    out['overlap_v2'] = ov
    out['overlap_v2_slower'] = dict(pairs=sum(len(v['off']) for v in ov.values()),
                                    slower=sum(a > b for v in ov.values() for a, b in zip(v['on'], v['off'])))
    # cost of the benchmark files: container seconds x GPUs x table rate
    files = sorted(p for p in glob.glob(str(EP / '*.json')))
    cost = {}
    for p in files:
        m = J(p)['meta']
        cost[Path(p).stem] = r6(m['container_wall_s'] * m['world'] * m['price_per_gpu_hour'] / 3600)
    out['cost'] = dict(files=cost, total=r6(sum(cost.values())), rate_usd_h=J(p)['meta']['price_per_gpu_hour'],
                       h200_rate_usd_h=_h200_rate())
    out['cost']['total_h200_rate'] = r6(sum(c * out['cost']['h200_rate_usd_h'] / out['cost']['rate_usd_h'] for c in cost.values()))
    out['cost']['overlap_v2_billed_note'] = r6(J(EP / 'overlap_v2_h100x8.json')['meta']['est_cost_usd'])
    err = lambda f, prec: max(v for r in J(EP / f)['correctness']['per_rank'] for k, x in r.items() if k == prec for v in x.values())  # noqa: E731
    out['correct'] = dict(pass_x8=bool(d['correctness']['pass']), pass_v2=bool(v2['correctness']['pass']),
                          fp32_max_err=float(err('bench_h100x8.json', 'fp32')), bf16_max_err=float(err('bench_h100x8.json', 'bf16')))
    return out


def _h200_rate():
    import re
    m = re.search(r"'NVIDIA H200': ([0-9.]+)", (ROOT / 'moelab' / 'train.py').read_text(encoding='utf-8'))
    return float(m.group(1))


# ---------------------------------------------------------------- placement and serving studies (results/studies, v2)
TWO_SEED = [('bal-bias', 'bal-bias-s1'), ('bal-aux-1e-3', 'bal-aux-1e-3-s1'), ('bal-bias-seq', 'bal-bias-seq-s1')]


def build_studies():
    out = dict(gpu=J(ST / 'ep_bal-bias_v2.json')['gpu'], labelled_share=r6(J(ST / 'ep_bal-bias_v2.json')['labelled_share']), placement={}, k={}, quant={}, flips={})
    names = [Path(p).stem[len('ep_'):-len('_v2')] for p in sorted(glob.glob(str(ST / 'ep_*_v2.json')))]
    for n in names:
        e = J(ST / f'ep_{n}_v2.json')
        out['placement'][n] = {G: {kd: {k: r6(v) for k, v in e['result'][G][kd]['summary'].items()} for kd in ('inorder', 'greedy', 'rep_m_G', 'rep_m_2G')} for G in ('8', '16')}
    red = {}
    for a, b in TWO_SEED:
        for n in (a, b):
            p = out['placement'][n]['8']
            red[n] = dict(inorder_excess=r6(p['inorder']['same_mean'] - 1),
                          same_ratio=r6((p['inorder']['same_mean'] - 1) / (p['greedy']['same_mean'] - 1)),
                          cross_ratio=r6((p['inorder']['cross_mean'] - 1) / (p['greedy']['cross_mean'] - 1)))
            q = out['placement'][n]['16']
            red[n].update(rep_same_ratio=r6((q['greedy']['same_mean'] - 1) / (q['rep_m_G']['same_mean'] - 1)),
                          rep_cross_ratio=r6((q['greedy']['cross_mean'] - 1) / (q['rep_m_G']['cross_mean'] - 1)))
    out['placement_ratios'] = red
    out['placement_pass'] = dict(same=all(v['same_ratio'] >= 2 for v in red.values()), cross=all(v['cross_ratio'] >= 2 for v in red.values()),
                                 replicas=all(v['rep_same_ratio'] >= 2 and v['rep_cross_ratio'] >= 2 for v in red.values()))
    for p in sorted(glob.glob(str(ST / 'k_*_v2.json'))):
        k = J(p)
        n = k['name']
        g = k['grid']['renorm']
        out['k'][n] = dict(val={kk: r6(v) for kk, v in g.items()}, delta={kk: r6(g[kk] - g['8']) for kk in ('6', '4', '2')},
                           orig_mass_delta2=r6(k['grid']['orig_mass']['2'] - g['2']))
    for p in sorted(glob.glob(str(ST / 'quant_*_v2.json'))):
        q = J(p)
        out['quant'][q['name']] = dict(baseline=r6(q['baseline']), delta={s: round(float(v - q['baseline']), 9) for s, v in q['loss'].items()})  # 9 places: 4-decimal tables must not double-round
    for p in sorted(glob.glob(str(ST / 'flips_*_v2.json'))):
        f = J(p)
        out['flips'][f['name']] = dict(flip={v: r6(f['variants'][v]['flip_mean']) for v in f['variants']},
                                       loss_delta={v: r6(f['variants'][v]['loss_delta']) for v in f['variants']},
                                       replay_delta={v: r6(f['variants'][v]['replay_loss_delta']) for v in f['variants']},
                                       isolated_bf16=r6(f['isolated_router_precision']['flip_mean']))
    kd = [x['delta'] for x in out['k'].values()]
    out['k_summary'] = {k: dict(min=r6(min(d[k] for d in kd)), max=r6(max(d[k] for d in kd))) for k in ('6', '4', '2')}
    qs = [v for x in out['quant'].values() for s, v in x['delta'].items()]
    out['quant_summary'] = dict(max_abs=r6(max(abs(v) for v in qs)),
                                int8_max_abs=r6(max(abs(v) for x in out['quant'].values() for s, v in x['delta'].items() if s.startswith('int8'))),
                                lowbit_min=r6(min(v for x in out['quant'].values() for s, v in x['delta'].items() if not s.startswith('int8'))),
                                lowbit_max=r6(max(v for x in out['quant'].values() for s, v in x['delta'].items() if not s.startswith('int8'))))
    fl = list(out['flips'].values())
    out['flips_summary'] = dict(bf16_min=r6(min(f['flip']['bf16_router'] for f in fl)), bf16_max=r6(max(f['flip']['bf16_router'] for f in fl)),
                                batch_min=r6(min(f['flip'][b] for f in fl for b in ('batch1', 'batch4'))),
                                batch_max=r6(max(f['flip'][b] for f in fl for b in ('batch1', 'batch4'))),
                                loop_max=r6(max(f['flip']['backend_loop'] for f in fl)),
                                loss_max_abs=r6(max(abs(v) for f in fl for v in f['loss_delta'].values())))
    return out


# ---------------------------------------------------------------- #20 balancer shootout (training runs sh-*)
SHOOT_ARMS = {'sh-quantile-lag': 'quantile, lagged single update (causal; the cited method)',
              'sh-quantile': 'quantile ORACLE, same-batch solve (non-causal ceiling)',
              'sh-quantile-ema': 'quantile ORACLE + EMA 0.9 (non-causal; EMA started from zero)',
              'sh-linear-bias': 'linear bias (gamma 3e-3)', 'sh-linear-bias-g1e-3': 'linear bias (gamma 1e-3, matched to baseline)',
              'sh-aux-sigmoid': 'sigmoid + aux 1e-3', 'sh-zloss-softmax': 'softmax + aux 1e-3 + z-loss 1e-3'}
SHOOT_BASE = {'bal-bias': 'sign bias (baseline)', 'bal-aux-1e-3': 'softmax + aux 1e-3 (baseline)'}


def _dead_max20(n):
    return int(max(J(R / f'run_{n}.json')['curve']['dead'][-20:]))


def _mech_dir(ratios):
    return 'lower' if all(x >= 2 for x in ratios) else 'higher' if all(x <= 0.5 for x in ratios) else 'none'


def build_shootout():
    """Every arm against both baselines, same seed.  tok/s is compared with the forced-even control only on the same GPU model."""
    fe = run('sh-forced-even')

    def row(n):
        r = run(n)
        r['dead_max_last20'] = _dead_max20(n)
        r['tok_s_vs_forced_even'] = r6(r['tok_s'] / fe['tok_s']) if r['gpu'] == fe['gpu'] else None
        return r
    out = dict(baselines={b: dict(label=l, seeds=[row(b), row(b + '-s1')]) for b, l in SHOOT_BASE.items()},
               arms={}, order=list(SHOOT_ARMS), forced_even=row('sh-forced-even'))
    for a, label in SHOOT_ARMS.items():
        seeds = [row(a), row(a + '-s1')]
        vs = {}
        for b in SHOOT_BASE:
            bs = out['baselines'][b]['seeds']
            d = [r6(x['val'] - y['val']) for x, y in zip(seeds, bs)]
            m = mech([y['maxvio'] for y in bs], [x['maxvio'] for x in seeds])
            vs[b] = dict(dval=d, loss_verdict=loss_verdict(*d), maxvio_ratio=m['ratio'], mechanism=_mech_dir(m['ratio']))
        out['arms'][a] = dict(label=label, seeds=seeds, vs=vs)
    out['cost_usd'] = r6(sum(run(n)['cost_usd'] for n in
                             ['sh-forced-even'] + [a + s for a in SHOOT_ARMS for s in ('', '-s1')]))
    out['runs'] = 1 + 2 * len(SHOOT_ARMS)
    return out


# ---------------------------------------------------------------- #22 Muon vs AdamW
def build_muon():
    def extra(a, n0, n1):
        s = a['seeds']
        a['dead_max_last20'] = [_dead_max20(n0), _dead_max20(n1)]
        a['slowdown_pct'] = [r6(100 * (1 - x['tok_s'] / y['tok_s'])) if x['gpu'] == y['gpu'] else None for x, y in zip(s, MUON_BASE_RUNS)]
        a['lr'] = J(R / f'run_{n0}.json')['cfg']['lr']
    MUON_BASE_RUNS = [run('bal-bias-seq'), run('bal-bias-seq-s1')]
    t = sweep(('bal-bias-seq', 'bal-bias-seq-s1'), [('lr2e-3', 'Muon, peak lr 2e-3 (same as AdamW)', 'opt-muon', 'opt-muon-s1'),
                                                    ('lr1e-3', 'Muon, peak lr 1e-3', 'opt-muon-lr1e-3', 'opt-muon-lr1e-3-s1')], extra)
    t['baseline']['dead_max_last20'] = [_dead_max20('bal-bias-seq'), _dead_max20('bal-bias-seq-s1')]
    gains = [-d for a in t['arms'].values() for d in a['dval']]
    gap = t['baseline']['seed_gap']
    t['effect'] = dict(gain_min=r6(min(gains)), gain_max=r6(max(gains)), seed_gap=r6(abs(gap)),
                       over_seed_gap=[r6(min(gains) / abs(gap)), r6(max(gains) / abs(gap))],
                       over_threshold=[r6(min(gains) / THRESH), r6(max(gains) / THRESH)])
    t['runs'] = 4
    t['cost_usd'] = r6(sum(run(n)['cost_usd'] for n in ('opt-muon', 'opt-muon-s1', 'opt-muon-lr1e-3', 'opt-muon-lr1e-3-s1')))
    return t


# ---------------------------------------------------------------- #28 dispatch backends, capacity factor, recompute (one GPU)
def build_dispatch():
    import dispatch_report as D
    DP = ROOT / 'results' / 'dispatch'
    cells, bad, hdr = D.load(DP / 'run1.jsonl')
    med = S.median
    g = lambda E, b, r, cf=0.0, rc=False: cells.get((E, b, r, cf, rc))  # noqa: E731
    ratio = lambda E, a, b, r: med(g(E, a, r)['step_ms']) / med(g(E, b, r)['step_ms'])  # noqa: E731
    sep = lambda E, a, b, r: not D.within_noise(g(E, a, r)['step_ms'], g(E, b, r)['step_ms'])  # noqa: E731
    out = dict(gpu=hdr['gpu'], torch=hdr['torch'], repeats=hdr['repeats'], steps=hdr['steps'], container_wall_s=r6(hdr['wall_s']),
               cost_usd=None, cost_note='not recorded in the result files (only container seconds are)', experts=list(D.EXPERTS))
    out['loop_over_bmm'] = {str(E): r6(ratio(E, 'loop', 'bmm', 'balanced')) for E in D.EXPERTS}
    out['loop_over_bmm_separate'] = all(sep(E, 'loop', 'bmm', 'balanced') for E in D.EXPERTS)
    bg = [(E, r, ratio(E, 'bmm', 'gmm', r), sep(E, 'bmm', 'gmm', r)) for E in D.EXPERTS for r in ('balanced', 'even', 'collapsed') if g(E, 'gmm', r)]
    out['bmm_over_gmm'] = dict(min=r6(min(x[2] for x in bg)), max=r6(max(x[2] for x in bg)), cells=len(bg), separate=all(x[3] for x in bg))
    out['gmm_unavailable'] = sorted([r, E] for (E, b, r, cf, rc) in bad if b == 'gmm' and cf == 0.0 and not rc)
    out['bmm_collapsed_is_loop'] = {str(E): dict(layout=g(E, 'bmm', 'collapsed')['bmm_layout'], ratio=r6(ratio(E, 'bmm', 'loop', 'collapsed')),
                                                 within_noise=D.within_noise(g(E, 'bmm', 'collapsed')['step_ms'], g(E, 'loop', 'collapsed')['step_ms'])) for E in (64, 256)}
    out['tok_s_m'] = {f'{r}_{E}_{b}': r6(med(g(E, b, r)['tok_per_s']) / 1e6) for r in ('balanced', 'collapsed') for E in D.EXPERTS for b in D.BACKENDS if g(E, b, r)}
    out['step_ms'] = {f'{r}_{E}_{b}': r6(med(g(E, b, r)['step_ms'])) for r in ('balanced', 'collapsed') for E in D.EXPERTS for b in D.BACKENDS if g(E, b, r)}
    # capacity factor
    n_all = n_noise = 0
    for E in D.EXPERTS:
        for r in D.ROUTINGS:
            for b in D.BACKENDS:
                a = g(E, b, r)
                for cf in D.CFS[1:]:
                    c = g(E, b, r, cf)
                    if a and c:
                        n_all += 1
                        n_noise += D.within_noise(a['step_ms'], c['step_ms'])
    nd, dr = D.nodrop_cf(cells)
    out['cf'] = dict(compared=n_all, within_noise=n_noise, nodrop=dict(cells=len(nd), min=r6(min(nd)), max=r6(max(nd)), median=r6(med(nd))),
                     dropped=dict(cells=len(dr), faster=sum(d < 0 for d in dr)),
                     balanced_cf1_drop={str(E): r6(g(E, 'bmm', 'balanced', 1.0)['dropped_share']) for E in D.EXPERTS},
                     balanced_cf2_max_drop=r6(max(g(E, b, 'balanced', 2.0)['dropped_share'] for E in D.EXPERTS for b in D.BACKENDS if g(E, b, 'balanced', 2.0))),
                     collapsed64_bmm_cf1=dict(drop=r6(g(64, 'bmm', 'collapsed', 1.0)['dropped_share']), padding=r6(g(64, 'bmm', 'collapsed', 1.0)['padding_factor'])),
                     curves={f'{r}_{E}': dict(cf=list(D.CFS[1:]), dropped=[r6(g(E, 'bmm', r, cf)['dropped_share']) for cf in D.CFS[1:]],
                                              step_ratio=[r6(med(g(E, 'bmm', r, cf)['step_ms']) / med(g(E, 'bmm', r)['step_ms'])) for cf in D.CFS[1:]])
                             for r in ('balanced', 'collapsed') for E in (64, 256)})
    # recompute
    rc = [(k, med(c['step_ms']) / med(g(*k[:4])['step_ms']) - 1, med(c['peak_gib']) / med(g(*k[:4])['peak_gib']) - 1) for k, c in cells.items() if k[4] and g(*k[:4])]
    out['recompute'] = dict(cells=len(rc), step_min=r6(min(x[1] for x in rc)), step_max=r6(max(x[1] for x in rc)),
                            peak_min=r6(min(x[2] for x in rc)), peak_max=r6(max(x[2] for x in rc)), peak_raised=sum(x[2] > 0 for x in rc),
                            step_all_slower=all(x[1] > 0 for x in rc))
    sp = D.repeat_spread(cells)
    out['repeat_spread'] = dict(median=r6(sp[0]), max=r6(sp[1]), configs=len(cells))
    v = J(DP / 'verify_gmm.json')
    rows = [x for x in v['rows'] if x.get('routing') == 'balanced' and x.get('backend') == 'gmm']
    gm = [x['step_ms'] for x in rows if 'step_ms' in x]
    old = g(64, 'gmm', 'balanced')['step_ms']
    out['verify'] = dict(effective=sorted({x.get('effective') for x in rows}), step_ms=r6(med(gm)), run1_step_ms=r6(med(old)),
                         within_5pct=abs(med(gm) / med(old) - 1) < 0.05, rel_err=float(v['gmm_compare']['rel_err']), gmm_ran=bool(v['gmm_compare']['gmm_ran']))
    return out


# ---------------------------------------------------------------- #30 public models (inference-only studies)
PUBLIC = ('olmoe', 'qwen4')


def build_public():
    import public_report as PR
    out = {}
    for name in PUBLIC:
        r = J(ROOT / 'results' / 'public' / name / f'{name}_study.json')
        a, ep, D = r['A_router'], r['C_ep'], r['D_prune']
        v = PR.verdicts(r)
        E, G = r['experts'], ep['G']
        slots = {k: (E + m) // G for k, m in (('greedy', 0), ('rep_m_G', G), ('rep_m_2G', 2 * G))}
        o = dict(model=r['model'], revision=r['revision'], gpu=r['gpu'], dtype=r['dtype'], layers=r['layers'], experts=E, top_k=r['top_k'],
                 eval_tokens=r['sample']['evaluation_tokens'], calibration_tokens=r['sample']['calibration_tokens'],
                 base_nll=r6(r['base']['nll']), base_ppl=r6(r['base']['ppl']),
                 router=dict(maxvio=[r6(x) for x in a['maxvio']], maxvio_mean=r6(np.mean(a['maxvio'])), maxvio_min=r6(min(a['maxvio'])), maxvio_max=r6(max(a['maxvio'])),
                             dead=[int(x) for x in a['dead']], dead_total=int(sum(a['dead'])), near_dead=[int(x) for x in a['near_dead']],
                             near_dead_total=int(sum(a['near_dead'])), near_dead_mean=r6(np.mean(a['near_dead'])),
                             entropy_ratio=[r6(x / np.log(E)) for x in a['entropy']], entropy_ratio_mean=r6(np.mean(a['entropy']) / np.log(E)),
                             repeat=[r6(x) for x in a['first_choice_repeat']], repeat_mean=r6(np.mean(a['first_choice_repeat'])),
                             chance_mean=r6(np.mean(a['first_choice_repeat_chance']))),
                 ep=dict(G=G, slots_per_gpu=slots, **{k: dict(mean=r6(ep[k]['mean']), worst=r6(ep[k]['worst'])) for k in ep if k != 'G'}),
                 prune=dict(base_nll=r6(D['base_nll']), eval_tokens=D.get('eval_tokens'), eval_sequences=D.get('eval_sequences'), fracs=D['fracs'], rows={}),
                 timing_total_s=r6(r['timing_s']['total']), cost_usd=None, cost_note='not recorded in the result file (only seconds are)')
        o['ep']['excess_ratio'] = r6((ep['inorder']['mean'] - 1) / max(ep['greedy']['mean'] - 1, 1e-9))
        o['ep']['verdict'] = 'wins' if o['ep']['excess_ratio'] >= 2 else 'inconclusive'
        for f in D['fracs']:
            row = D['results'][str(f)]
            rnd = [row[k]['delta_nll'] for k in row if k.startswith('random')]
            st = PR.removal_stats(r, f)
            o['prune']['rows'][f'p{round(1000 * f)}'] = dict(
                frac=f, kept=row['reap']['experts_kept_per_layer'], reap=r6(row['reap']['delta_nll']), frequency=r6(row['frequency']['delta_nll']),
                random=[r6(x) for x in rnd], random_mean=r6(np.mean(rnd)), random_spread=r6(max(rnd) - min(rnd)),
                verdict={x['crit']: dict(kind=x['kind'], margin=r6(x['margin'])) for x in v['D_raw'] if x['frac'] == f},
                removed={c: {k: r6(x) for k, x in st[c].items()} for c in ('frequency', 'reap')},
                overlap=dict(mean=r6(st['overlap_mean']), min=r6(st['overlap_min']), max=r6(st['overlap_max'])))
        out[name] = o
    return out


# ---------------------------------------------------------------- cost of the phase-2 training runs
def is_seedwave(name):
    """Seeds 2-4 of the pre-registered seed wave (results/seedwave): the only runs named -s2, -s3, -s4.  They have their own cost block."""
    return re.search(r'-s[2-9]$', name) is not None


MONITOR_RUN = 'mon-ref'   # the monitored reference run (issue #23): its own cost block, not part of the phase-2a total
# The expert-choice (#11) and ReMoE (#15) wave: 10 runs, seeds 0 and 1 of these five arms.  They have their own cost blocks, are left out of the
# phase-2a total, the pooled seed-noise estimate and the logged mean per run (all published before the wave), and are reported in the blocks below.
WAVE_ARMS = ('ec-cf1', 'ec-cf2', 'ec-ctl-k8', 'ec-ctl-k16', 'rt-relu')
EC_ARMS = WAVE_ARMS[:4]


def is_wave(name):
    return re.sub(r'-s1$', '', name) in WAVE_ARMS


def _cost_of(rs):
    """Cost block of a list of training runs: as logged, and with the H200 seconds priced at the table rate in moelab/train.py."""
    h200 = [r for r in rs if 'H200' in r['gpu']]
    rate = _h200_rate()
    sec = sum(r['wall_s'] for r in h200)
    return dict(runs=len(rs), cost_usd=r6(sum(r['cost_usd'] for r in rs)), gpu_hours=r6(sum(r['wall_s'] for r in rs) / 3600),
                h200_runs=len(h200), h200_wall_s=r6(sec), h200_cost_logged=r6(sum(r['cost_usd'] for r in h200)),
                h200_logged_rate=r6(sum(r['cost_usd'] for r in h200) / (sec / 3600)) if sec else None,
                h200_rate=rate, h200_cost_at_rate=r6(sec * rate / 3600),
                cost_with_h200_at_rate=r6(sum(r['cost_usd'] for r in rs if r not in h200) + sec * rate / 3600))


def build_cost():
    """All runs outside the original study (pinned in results/ORIGINAL_STUDY.txt), in total and by study group.  The OLMoE, Qwen4 and
    dispatch jobs have no dollar cost in their result files, only seconds: they are listed with cost_usd null, never estimated."""
    orig = {Path(x).stem[len('run_'):] for x in (ROOT / 'results' / 'ORIGINAL_STUDY.txt').read_text().split() if x}
    new = [run(Path(p).stem[len('run_'):]) for p in sorted(glob.glob(str(R / 'run_*.json')))
           if Path(p).stem[len('run_'):] not in orig and not Path(p).stem.startswith('run_rt-sinkhorn') and not is_seedwave(Path(p).stem[len('run_'):])
           and Path(p).stem[len('run_'):] != MONITOR_RUN and not is_wave(Path(p).stem[len('run_'):])]
    grp = lambda r: 'shootout' if r['name'].startswith('sh-') else 'muon' if r['name'].startswith('opt-muon') else 'earlier'  # noqa: E731
    hdr = [json.loads(x) for x in (ROOT / 'results' / 'dispatch' / 'run1.jsonl').read_text().splitlines() if '"header"' in x]
    pub = {n: J(ROOT / 'results' / 'public' / n / f'{n}_study.json') for n in PUBLIC}
    jobs = dict(dispatch=dict(gpu=hdr[0]['gpu'], seconds=r6(hdr[0]['wall_s']), cost_usd=None),
                **{n: dict(gpu=d['gpu'], seconds=r6(d['timing_s']['total']), cost_usd=None) for n, d in pub.items()})
    sink = [run('rt-sinkhorn'), run('rt-sinkhorn-s1')]
    return dict(**_cost_of(new), by_group={k: _cost_of([r for r in new if grp(r) == k]) for k in ('earlier', 'shootout', 'muon')},
                sinkhorn=_cost_of(sink), monitor=_cost_of([run(MONITOR_RUN)]),
                expert_choice=dict(**_cost_of([run(a + s) for a in EC_ARMS for s in ('', '-s1')]),
                                   by_arm={a: r6(sum(run(a + s)['cost_usd'] for s in ('', '-s1'))) for a in EC_ARMS}),
                remoe=_cost_of([run('rt-relu'), run('rt-relu-s1')]), jobs_without_recorded_cost=jobs)



# ---------------------------------------------------------------- seed wave (docs/PREREGISTRATION_seedwave.md, results/seedwave)
# The first 18 runs (seeds 2-4 of six arms) were published as results/seedwave/summary.json; the 6 runs of the two shared-expert arms were added
# afterwards as new files (summary_v2.json), so the published snapshot is never rewritten.
SEEDWAVE_BATCH2_ARMS = ('shared-rs1', 'shared-rs2.5')


def build_seedwave():
    """The pre-registered seed wave: the intervals of results/seedwave/summary_v2.json (tools/seedwave_report.py --tag v2 over results/full; the CI job
    that rebuilds this file has no scipy, and a test recomputes the summary), the per-seed values read from the run files.  Comparisons: Welch 95% interval of arm minus baseline over 5 seeds;
    'effect' = interval excludes 0.  The old two-seed pass-rule columns are kept unchanged.  Cost is the sum of the logged cost_usd of the
    runs named -s2..-s4, in total and for the second batch alone; the credit of cancelled batches is not in any result file."""
    import seedwave_report as W
    res = J(ROOT / 'results' / 'seedwave' / 'summary_v2.json')   # written by tools/seedwave_report.py --tag v2 from results/full (a test recomputes it)
    rows = []
    for c in res['comparisons']:
        row = dict(c)
        row['vals_arm'] = [r6(J(R / f'run_{W.rname(c["arm"], s)}.json')['final_val']) for s in c['seeds_arm']]
        row['vals_base'] = [r6(J(R / f'run_{W.rname(c["baseline"], s)}.json')['final_val']) for s in c['seeds_base']]
        row.update(arm_min=min(row['vals_arm']), arm_max=max(row['vals_arm']), base_min=min(row['vals_base']), base_max=max(row['vals_base']))
        if c['two_seed_dval'] is not None:
            row['two_seed_mean'] = r6(sum(c['two_seed_dval']) / 2)
        if 'ci_lo' in c:
            row['half_width'] = r6((c['ci_hi'] - c['ci_lo']) / 2)
            row['inside_equivalence_margin'] = bool(c['ci_lo'] >= -W.HALF and c['ci_hi'] <= W.HALF)
        rows.append(row)
    new = sorted(Path(p).stem[len('run_'):] for p in glob.glob(str(R / 'run_*.json')) if is_seedwave(Path(p).stem[len('run_'):]))
    runs = [run(n) for n in new]
    batch2 = [r for r in runs if re.sub(r'-s[2-9]$', '', r['name']) in SEEDWAVE_BATCH2_ARMS]
    batch1 = [r for r in runs if r not in batch2]
    done = [r for r in rows if r['verdict'] != 'not run']
    notrun = [r for r in rows if r['verdict'] == 'not run']
    tok = {n: r6(J(R / f'run_{n}.json')['tok_per_s']) for n in ('bal-bias', 'bal-bias-s2')}
    block = lambda rs: dict(runs=len(rs), cost_usd=r6(sum(r['cost_usd'] for r in rs)), gpu_hours=r6(sum(r['wall_s'] for r in rs) / 3600),  # noqa: E731
                            gpus=sorted({r['gpu'] for r in rs}), h200_runs=sorted(r['name'] for r in rs if 'H200' in r['gpu']))
    return dict(rule=res['rule'], half=W.HALF, tok_s_bal_bias=tok, comparisons=rows, gpus=res['gpus'], runs_planned=36, runs_done=len(new),
                runs_not_run=36 - len(new), arms_done=[r['arm'] for r in done], arms_not_run=[r['arm'] for r in notrun],
                equivalence_reached=any(r['verdict'] == 'no effect larger than 0.05' for r in rows),
                new_run_gpus=sorted({r['gpu'] for r in runs}),
                batch1=block(batch1), batch2=block(batch2),
                cost=dict(runs=len(runs), cost_usd=r6(sum(r['cost_usd'] for r in runs)), gpu_hours=r6(sum(r['wall_s'] for r in runs) / 3600),
                          h100_rate_basis=3.95, credits_used=26.18, stop_line=26.00, billed_usd=0.00, cancelled_runs=14, cancelled_credit_about=5.6))


def build_monitoring():
    """The first monitored run (issue #23), copied from results/full/ana_mon_ref.json (tools/monitor_report.py): descriptive only, no verdict."""
    return J(R / 'ana_mon_ref.json')


def build_checks():
    """Numbers behind README wording that depends on a window or a definition: dead experts over the last 1 / 10 / 20 logged values,
    expert-level MaxVio on held-out tokens against the training-log MaxVio, families per token right after growth, run and log counts."""
    dead = {}
    for n in ('bal-none', 'grow-clone-nobal', 'grow-clone-prob-nobal'):
        d = J(R / f'run_{n}.json')['curve']['dead']
        dead[n] = dict(last=int(d[-1]), last10=r6(np.mean(d[-10:])), last20=r6(np.mean(d[-20:])))
    load = np.array(J(R / 'ana_ep_up-partition.json')['expert_load'], float)
    tr = J(R / 'run_up-partition.json')['curve']['maxvio']
    fam = J(R / 'ana_families.json')
    runs = sorted(Path(p).stem[len('run_'):] for p in glob.glob(str(R / 'run_*.json')))
    main = [n for n in runs if not is_seedwave(n)]
    logs = ROOT / 'logs' / 'full'
    return dict(dead=dead, expert_maxvio=dict(heldout_layer_mean=r6(np.mean(load.max(1) / load.mean(1) - 1)), train_last20=r6(np.mean(tr[-20:])), train_last10=r6(np.mean(tr[-10:]))),
                families_at_growth={k: r6(v['families_per_token'][0]) for k, v in fam.items()},
                runs=dict(total=len(runs), main_study=len(main), seedwave=len(runs) - len(main),
                          main_with_jsonl=sum((logs / f'{n}.jsonl').exists() for n in main), main_without_jsonl=sum(not (logs / f'{n}.jsonl').exists() for n in main),
                          jsonl_files=len(list(logs.glob('*.jsonl'))), log_files=len(list(logs.glob('*.log')))))


# ---------------------------------------------------------------- #12 Sinkhorn / BASE routing (results/sinkhorn + rt-sinkhorn runs)
SK = ROOT / 'results' / 'sinkhorn'


def build_sinkhorn():
    """Loss against both baselines (same seed), the training-path MaxVio, the eval-path (deployed plain top-k) MaxVio and dead experts,
    the val-train gap, and the same-host step-time A/B.  The training-path selection sees the whole batch, future tokens included."""
    sk = [run('rt-sinkhorn'), run('rt-sinkhorn-s1')]
    gap = lambda n: r6(J(R / f'run_{n}.json')['final_val'] - J(R / f'run_{n}.json')['final_train'])  # noqa: E731
    for r in sk:
        r['val_train_gap'] = gap(r['name'])
    out = dict(seeds=sk, iters=int(J(R / 'run_rt-sinkhorn.json')['cfg']['sinkhorn_iters']), baselines={}, vs={})
    for key, base in (('aux', 'bal-aux-1e-3'), ('bias', 'bal-bias')):
        bs = [run(base), run(base + '-s1')]
        for r in bs:
            r['val_train_gap'] = gap(r['name'])
        d = [r6(x['val'] - y['val']) for x, y in zip(sk, bs)]
        out['baselines'][key] = bs
        out['vs'][key] = dict(dval=d, loss_verdict=loss_verdict(*d), train_maxvio_mech=mech([y['maxvio'] for y in bs], [x['maxvio'] for x in sk]))
    ev = J(SK / 'sinkhorn_evalpath.json')
    m = ev['models']
    names = ['rt-sinkhorn', 'rt-sinkhorn-s1', 'bal-aux-1e-3', 'bal-aux-1e-3-s1']
    out['evalpath'] = dict(gpu=ev['gpu'], tokens=int(ev['tokens']), models={n: dict(maxvio_mean=r6(m[n]['maxvio_mean']), maxvio_max=r6(m[n]['maxvio_max']),
                           dead_total=int(sum(m[n]['dead_per_layer'])), dead_mean=r6(m[n]['dead_mean']), layers_with_dead=int(sum(x > 0 for x in m[n]['dead_per_layer']))) for n in names})
    mm = mech([m['bal-aux-1e-3']['maxvio_mean'], m['bal-aux-1e-3-s1']['maxvio_mean']], [m['rt-sinkhorn']['maxvio_mean'], m['rt-sinkhorn-s1']['maxvio_mean']])
    out['evalpath']['vs_aux'] = dict(ratio=mm['ratio'], times_worse=[r6(1 / x) for x in mm['ratio']], mech=_mech_dir(mm['ratio']))
    ab = J(SK / 'sinkhorn_ab.json')
    out['ab'] = dict(gpu=ab['gpu'], steps=int(ab['steps']), repeats=int(ab['repeats']), tokens_per_step=int(ab['tokens_per_step']),
                     iters8=[r6(x) for x in ab['step_s_iters8']], iters0=[r6(x) for x in ab['step_s_iters0']],
                     ratio=[r6(a / b) for a, b in zip(ab['step_s_iters8'], ab['step_s_iters0'])], ratio_mean=r6(ab['ratio_mean']))   # the file's own value: mean(iters 8) / mean(iters 0)
    out['cost'] = _cost_of(sk)
    out['cost_note'] = 'the eval-path and A/B jobs record no dollar cost or seconds in their result files'
    return out


# ---------------------------------------------------------------- #13 deletion tuning on an MoE (results/deletion)
DL = ROOT / 'results' / 'deletion'


def build_deletion():
    """v2 (unseen WikiText-103 target, 400 steps, one seed) and the superseded v1 (tuning data already seen in pretraining).
    Every arm is one seed, so every verdict is 'inconclusive (one seed)' by the pass rule, whatever the effect size."""
    v2 = DL / 'v2'
    b = J(v2 / 'base.json')
    corp = J(v2 / 'corpus_wikitext103.json')

    def arm(f, label, kind):
        d = J(v2 / f'{f}.json')
        o = dict(label=label, kind=kind, dtarget=r6(d['target'] - b['target']), doff=r6(d['off'] - b['off']), removed_fraction=r6(d.get('removed_fraction')),
                 lr=d.get('lr', d.get('spec', {}).get('mask_lr')), seeds=1, verdict='inconclusive (one seed)', wall_s=r6(d['wall_s']))
        ev = [h for h in d.get('hist', []) if 'eval' in h]
        if ev:
            o['target_by_step'] = {str(h['step']): r6(h['eval']['target']) for h in ev}
        if kind == 'dt':
            dyn = {str(h['step']): {k: r6(v) for k, v in h['dynamics'].items() if k in ('alpha', 'share_trainable', 'eff_grad_scale', 'deleted_fraction', 'flips_1to0', 'flips_0to1')}
                   for h in d['hist'] if 'dynamics' in h}
            o.update(dynamics=dyn, jaccard=r6(d['jaccard_routed_vs_blind_oneshot']), spearman=r6(d['spearman_deleted_vs_target_load']),
                     init_deleted=r6(dyn['0']['deleted_fraction']), eta=d['spec']['eta'], mask_lr=d['spec']['mask_lr'])
        return o
    arms = {k: arm(f, lab, kind) for k, f, lab, kind in [
        ('wanda_e32', 'wanda_e32', 'One-shot Wanda, eta 1/32', 'oneshot'), ('wanda_e2048', 'wanda_e2048', 'One-shot Wanda, eta 1/2048', 'oneshot'),
        ('reap_oneshot', 'expert_reap_oneshot', 'REAP whole-expert deletion, one-shot (24 of 768 experts)', 'oneshot'),
        ('dt_e32', 'dt_e32_mlr2e-3_s0', 'Deletion tuning, eta 1/32, mask lr 2e-3', 'dt'),
        ('dt_e2048', 'dt_e2048_mlr5e-4_s0', 'Deletion tuning, eta 1/2048, mask lr 5e-4', 'dt'),
        ('reap_trained', 'expert_reap_trained_lr5e-5_s0', 'REAP deletion, survivors trained, lr 5e-5', 'trained'),
        ('fft', 'fft_lr2e-4_s0', 'Full fine-tuning, lr 2e-4', 'fft')]}
    for a in arms.values():
        if a['kind'] in ('dt', 'trained', 'fft'):
            a['off_per_gain'] = r6(a['doff'] / -a['dtarget'])
    oneshot_max = max(abs(arms[k][m]) for k in ('wanda_e32', 'wanda_e2048', 'reap_oneshot') for m in ('dtarget', 'doff'))
    d1 = DL / 'seed0'
    b1 = J(d1 / 'base.json')
    v1 = dict(topic=b1['topic'], eta=b1['cfg']['eta'], base=dict(target=r6(b1['target']), off=r6(b1['off'])), seeds=1, arms={})
    for f, label in [('dt_routed', 'Deletion tuning, routed'), ('dt_blind', 'Deletion tuning, router-blind'), ('wanda_routed', 'One-shot Wanda, routed'),
                     ('wanda_blind', 'One-shot Wanda, router-blind'), ('expert_reap', 'REAP expert deletion'), ('expert_freq', 'Frequency expert deletion'),
                     ('expert_random', 'Random expert deletion'), ('fft', 'Full fine-tuning, lr 5e-5')]:
        d = J(d1 / f'{f}.json')
        v1['arms'][f] = dict(label=label, dtarget=r6(d['target'] - b1['target']), doff=r6(d['off'] - b1['off']), removed_fraction=r6(d.get('removed_fraction')))
    dts = J(d1 / 'dt_routed.json')['hist']
    v1['dt_routed_target_by_step'] = {str(h['step']): r6(h['eval']['target']) for h in dts if 'eval' in h}
    walls = [J(p)['wall_s'] for p in sorted(glob.glob(str(v2 / '*.json'))) if 'wall_s' in J(p)]
    return dict(gpu=b['gpu'], checkpoint=b['ckpt'], layers=b['n_layer'], experts=b['n_experts'], top_k=b['top_k'], steps=b['cfg']['steps'],
                batch=b['cfg']['batch'], seq=b['cfg']['T'], clip=b['cfg']['clip'], license=corp['license'], corpus=corp['corpus'],
                train_tokens=int(corp['train']['tokens']), val_tokens=int(corp['val']['tokens']), train_docs=int(corp['train']['docs']), val_docs=int(corp['val']['docs']),
                base=dict(target=r6(b['target']), off=r6(b['off'])), arms=arms, order=list(arms), oneshot_max_abs=r6(oneshot_max),
                jaccard=dict(e32=arms['dt_e32']['jaccard'], e2048=arms['dt_e2048']['jaccard']), v1=v1,
                gpu_seconds_recorded=r6(sum(walls)), cost_usd=None, cost_note='not recorded in the result files (only per-arm seconds are); the summary file gives an estimate of about $0.65-0.70 from billed GPU seconds, not read from a bill')


# ---------------------------------------------------------------- why so many results are inconclusive: seed noise and seeds needed
def build_noise(t, shoot, mu, sk):
    import seed_noise as N
    allpairs = N.pairs()
    ps = [p for p in allpairs if not is_wave(p['name'])]          # the pooled SD stays the published 29 + 3 pairs; the wave's own pairs are listed below
    summ = N.summary(ps)
    sigma = summ['horizon30m']['sd']
    comps = []

    def add(cid, label, d, verdict):
        mean = float(np.mean(d))
        n = N.seeds_needed(sigma, mean)
        comps.append(dict(id=cid, label=label, dval=[r6(x) for x in d], mean=r6(mean), verdict=verdict, n_est=r6(n), seeds_per_arm=max(1, int(np.ceil(n))),
                          resolved_by_rule=verdict in ('wins', 'loses'),
                          runs_total=2 * max(1, int(np.ceil(n))), cost_usd=r6(2 * max(1, int(np.ceil(n))) * N.USD_PER_RUN)))
    for k, a, label in [('gb', 'w8', 'Global-batch W=8 vs W=1 (#8)'), ('gb', 'w64', 'Global-batch W=64 vs W=1 (#8)'), ('group', 'm4', 'Group-limited m=4 (#9)'),
                        ('group', 'm2', 'Group-limited m=2 (#9)'), ('hash', 'hash', 'Hash routing (#10)'), ('gran', 'e8', 'Top-1, 8 x 1024 (#17)'),
                        ('gran', 'e16', '16 x 512 (#17)'), ('gran', 'e32', '32 x 256 (#17)'), ('gran', 'e128', '128 x 64 (#17)'), ('gran', 'e256', '256 x 32 (#17)'),
                        ('shared', 'rs1', 'Shared expert, scale 1 (#18)'), ('shared', 'rs2p5', 'Shared expert, scale 2.5 (#18)'),
                        ('densefirst', 'df1', 'First layer dense (#19)'), ('densefirst', 'df3', 'First 3 layers dense (#19)'), ('densefirst', 'dfalt', 'Alternating dense / MoE (#19)')]:
        a_ = t[k]['arms'][a]
        add(f'{k}-{a}', label, a_['dval'], a_['loss_verdict'])
    for arm, base, label in [('sh-quantile-lag', 'bal-bias', 'Lagged quantile vs sign bias (#20)'), ('sh-quantile-lag', 'bal-aux-1e-3', 'Lagged quantile vs softmax + aux (#20)'),
                             ('sh-quantile', 'bal-bias', 'Quantile oracle vs sign bias (#20)'), ('sh-zloss-softmax', 'bal-bias', 'Softmax + z-loss vs sign bias (#20)')]:
        x = shoot['arms'][arm]['vs'][base]
        add(f'{arm}-{base}', label, x['dval'], x['loss_verdict'])
    for k, label in (('lr2e-3', 'Muon lr 2e-3 vs AdamW (#22)'), ('lr1e-3', 'Muon lr 1e-3 vs AdamW (#22)')):
        add(f'muon-{k}', label, mu['arms'][k]['dval'], mu['arms'][k]['loss_verdict'])
    for key, label in (('aux', 'Sinkhorn vs softmax + aux (#12)'), ('bias', 'Sinkhorn vs sign bias (#12)')):
        add(f'sinkhorn-{key}', label, sk['vs'][key]['dval'], sk['vs'][key]['loss_verdict'])
    cost = [J(p)['cost_usd'] for p in sorted(glob.glob(str(R / 'run_*.json'))) if abs(J(p)['steps'] * J(p)['tokens_per_step'] - 30e6) < 2e6 and J(p)['gpu'].startswith('NVIDIA H100')
            and not is_seedwave(Path(p).stem[len('run_'):]) and Path(p).stem[len('run_'):] != MONITOR_RUN   # the monitored run does extra work per step
            and not is_wave(Path(p).stem[len('run_'):])]
    wave = [p for p in allpairs if is_wave(p['name'])]
    d30w = [p['d'] for p in allpairs if p['tokens_m'] < 40]
    wave_cost = [J(R / f'run_{a}{s}.json')['cost_usd'] for a in WAVE_ARMS for s in ('', '-s1')]
    power = {f'{d:g}'.replace('.', 'p'): r6(N.rule_power(sigma, d)) for d in (0.03, 0.05, 0.09, 0.15, 0.3)}
    return dict(wave_pairs=wave, sigma_with_wave=r6(N.pooled_sd(d30w)), n30_with_wave=len(d30w),
                logged_usd_per_run_h100_30m_with_wave=r6(np.mean(cost + wave_cost)), logged_runs_h100_30m_with_wave=len(cost) + len(wave_cost),
                pairs=ps, summary=summ, sigma=r6(sigma), delta_sd=r6(sigma * np.sqrt(2)), z=N.Z, usd_per_run=N.USD_PER_RUN, logged_usd_per_run_h100_30m=r6(np.mean(cost)),
                logged_runs_h100_30m=len(cost), comparisons=comps, rule_power=power,
                margins={f'{m:g}'.replace('.', 'p'): r6(N.seeds_needed(sigma, m)) for m in (0.09, 0.05, 0.03)},
                needed_over_two=sum(c['seeds_per_arm'] > 2 for c in comps), resolved_with_two=sum(c['seeds_per_arm'] <= 2 for c in comps),
                two_seed_resolved_by_rule=sum(c['seeds_per_arm'] <= 2 and c['resolved_by_rule'] for c in comps),
                two_seed_inconclusive=sum(c['seeds_per_arm'] <= 2 and not c['resolved_by_rule'] for c in comps),
                resolved_by_rule=sum(c['resolved_by_rule'] for c in comps))


# ---------------------------------------------------------------- #11 expert choice and #15 ReMoE (results/full run_ec-*, run_rt-relu*)
def _rows(n):
    return [json.loads(x) for x in (ROOT / 'logs' / 'full' / f'{n}.jsonl').read_text().splitlines() if x.strip()]


def _ext(n):
    """run() plus what the wave's blocks need: validation minus final training loss, the share of tokens with no expert (mean of the last 20
    logged values of curve['zero_tok']; None where the run does not log it) and its largest per-layer value over the same 20 logs, dead experts
    at the last log and the largest value over the last 20 logs."""
    d = J(R / f'run_{n}.json')
    c = d['curve']
    r = run(n)
    r['val_train_gap'] = r6(d['final_val'] - d['final_train'])
    r['dead_max_last20'] = int(max(c['dead'][-20:]))
    r['dead_max_all'] = int(max(c['dead']))                       # the largest all-layer count at any log
    zt = c.get('zero_tok')
    r['zero_tok'] = r6(np.mean(zt[-20:])) if zt else None
    if zt:
        per = np.array([[l['zero_tok'] for l in x['layers']] for x in _rows(n)[-20:]]).mean(0)
        r['zero_tok_layer_max'] = r6(per.max())
        r['zero_tok_layer_argmax'] = int(per.argmax())
    return r


def mech_zero(base, arm):
    """Like mech(), for a lower-is-better metric that can be exactly 0 (expert-choice MaxVio is 0 by construction): per seed the ratio base / arm,
    None where the arm value is 0 and the base is not (an unbounded ratio, counted as 2x lower), 1 where both are 0 (no change).  counts = the
    change is at least 2x in the same direction on both seeds; direction 'lower' (arm better), 'higher' (arm worse) or 'none'."""
    lo, hi, rs = [], [], []
    for b, a in zip(base, arm):
        if a == 0:
            rs.append(None if b > 0 else 1.0)
            lo.append(b > 0)
            hi.append(False)
        else:
            rs.append(r6(b / a))
            lo.append(b / a >= 2)
            hi.append(b / a <= 0.5)
    return dict(ratio=rs, counts=all(lo) or all(hi), direction='lower' if all(lo) else 'higher' if all(hi) else 'none', arm_zero=[a == 0 for a in arm])


def _pair(arm, base, key):
    """One comparison, seed-matched: arm and base are run names of seed 0 (seed 1 = name + '-s1')."""
    a, b = [_ext(arm), _ext(arm + '-s1')], [_ext(base), _ext(base + '-s1')]
    d = [r6(x['val'] - y['val']) for x, y in zip(a, b)]
    return dict(id=key, arm=arm, base=base, dval=d, loss_verdict=loss_verdict(*d), dval_mean=r6(sum(d) / 2),
                maxvio=mech_zero([x['maxvio'] for x in b], [x['maxvio'] for x in a]),
                dead=mech_zero([x['dead'] for x in b], [x['dead'] for x in a]),
                gap_ratio=[r6(x['val_train_gap'] / y['val_train_gap']) for x, y in zip(a, b)],
                tok_s_ratio=[r6(x['tok_s'] / y['tok_s']) for x, y in zip(a, b)], peak_gib_ratio=[r6(x['peak_gib'] / y['peak_gib']) for x, y in zip(a, b)])


def build_expert_choice():
    """Expert choice (#11): the pre-declared comparisons of docs/learn/expert-choice.md under the two-seed pass rule.  selection = ec-cf1 against the
    raw-gate token-choice control ec-ctl-k8 and ec-cf2 against the compute-matched control ec-ctl-k16; gate = the gate convention alone (control
    against the renormalised softmax + aux baseline); context = every arm against the renormalised baselines, which also change the gate convention.
    MaxVio is the training-path value (0 by construction for expert choice); the route-mismatch and leaky-loss measurements were not run (no GPU job)."""
    names = [a + s for a in EC_ARMS for s in ('', '-s1')]
    out = dict(runs={n: _ext(n) for n in names}, baselines={n: _ext(n) for n in ('bal-aux-1e-3', 'bal-aux-1e-3-s1', 'bal-bias', 'bal-bias-s1')})
    out['pairs'] = {k: _pair(a, b, k) for k, a, b in (
        ('cf1_vs_k8', 'ec-cf1', 'ec-ctl-k8'), ('cf2_vs_k16', 'ec-cf2', 'ec-ctl-k16'),
        ('gate_k8_vs_aux', 'ec-ctl-k8', 'bal-aux-1e-3'), ('gate_k16_vs_aux', 'ec-ctl-k16', 'bal-aux-1e-3'),
        ('cf1_vs_aux', 'ec-cf1', 'bal-aux-1e-3'), ('cf1_vs_bias', 'ec-cf1', 'bal-bias'),
        ('cf2_vs_aux', 'ec-cf2', 'bal-aux-1e-3'), ('cf2_vs_bias', 'ec-cf2', 'bal-bias'))}
    out['seed_gap'] = {a: r6(out['runs'][a + '-s1']['val'] - out['runs'][a]['val']) for a in EC_ARMS}
    out['seed_gap'].update({a: r6(out['baselines'][a + '-s1']['val'] - out['baselines'][a]['val']) for a in ('bal-aux-1e-3', 'bal-bias')})
    out['gpus'] = sorted({r['gpu'] for r in out['runs'].values()})
    out['not_run'] = ['route_mismatch', 'loss_gap', 'leak_fraction (checkpoint eval)']
    out['checkpoints_local'] = False
    return out


RELU_BAND = 0.05           # pre-declared tolerance (docs/learn/soft-moe-and-remoe.md): last-third sparsity within 0.05 of the target 1 - k/E


def _relu_run(n):
    d = J(R / f'run_{n}.json')
    c = d['curve']
    tok = np.array(c['tokens'], float)
    third = tok >= tok[-1] * 2 / 3                                   # the log points of the last third of training (from 19.99M tokens: 32 of the 92 log points)
    s = np.array(c['sparsity'], float)
    lam = np.array(c['relu_lambda'], float)
    floor = lam <= 1.0000001e-30                                       # the controller's clamp (moelab/moe.py): lambda cannot go lower
    tgt = 1 - d['cfg']['top_k'] / d['cfg']['n_experts']
    rows = _rows(n)[-20:]
    per = lambda k: np.array([[l[k] for l in x['layers']] for x in rows]).mean(0)       # noqa: E731
    r = _ext(n)
    act = per('active_mean')
    r.update(sparsity_last_third=r6(s[third].mean()), sparsity_last_third_min=r6(s[third].min()), sparsity_last_third_max=r6(s[third].max()),
             third_points=int(third.sum()), third_first_tokens=int(tok[third][0]), sparsity_final=r6(s[-1]), sparsity_peak=r6(s.max()), sparsity_peak_tokens=int(tok[int(s.argmax())]),
             target=r6(tgt), off_target=r6(s[third].mean() - tgt), hits_target=bool(abs(s[third].mean() - tgt) <= RELU_BAND),
             active_per_token=r6(d['cfg']['n_experts'] * (1 - s[third].mean())),
             sparsity_first=r6(s[0]), first_over_target_tokens=int(tok[int(np.argmax(s > tgt))]), lambda_max_tokens=int(tok[int(lam.argmax())]),
             lambda_max=float(lam.max()), lambda_final=float(lam[-1]), lambda_floor_points=int(floor.sum()), log_points=len(lam),
             lambda_floor_first_tokens=int(tok[int(np.argmax(floor))]) if floor.any() else None,
             layer_sparsity=[r6(x) for x in per('sparsity')], layer_active=[r6(x) for x in act], layer_zero_tok=[r6(x) for x in per('zero_tok')],
             layer_maxvio=[r6(x) for x in per('maxvio')], layer_dead=[r6(x) for x in per('dead')],
             layers_under_half_expert=int((act < 0.5).sum()), layers_over_8_experts=int((act > 8).sum()), layers=len(act))
    return r


def build_remoe():
    """ReMoE (#15): the pre-declared reading of docs/learn/soft-moe-and-remoe.md.  'hits target' = sparsity averaged over the last third of training
    within 0.05 of 1 - k/E on EVERY seed; a miss is read as inconclusive, never as a loss for ReMoE.  Loss: the two-seed pass rule against bal-bias
    (the baseline the page names) and, as context, bal-aux-1e-3.  The mechanism metrics are MaxVio and dead experts (last log), the controller's
    lambda and the per-layer sparsity.  ReLU layers have no fixed k, so MaxVio is computed from active-gate counts (see moelab/moe.py)."""
    seeds = [_relu_run('rt-relu'), _relu_run('rt-relu-s1')]
    hits = [x['hits_target'] for x in seeds]
    out = dict(seeds=seeds, hits_target=hits, hits_all=all(hits), target=seeds[0]['target'], band=RELU_BAND, vs={}, baselines={})
    for key, base in (('bias', 'bal-bias'), ('aux', 'bal-aux-1e-3')):
        p = _pair('rt-relu', base, f'relu_vs_{key}')
        p['verdict'] = p['loss_verdict'] if all(hits) else 'inconclusive'          # a sparsity miss is read as inconclusive
        out['vs'][key] = p
        out['baselines'][key] = [_ext(base), _ext(base + '-s1')]
    out['seed_gap'] = r6(seeds[1]['val'] - seeds[0]['val'])
    out['gpus'] = sorted({x['gpu'] for x in seeds})
    out['checkpoints_local'] = False
    return out


# ---------------------------------------------------------------- scoreboard
def build_scoreboard(t, ep, st, shoot, mu, dp, pub, sk, dl, sw, ec, rm):
    f = lambda v, d=3: f'{v:+.{d}f}'  # noqa: E731
    A = lambda k, a: t[k]['arms'][a]  # noqa: E731
    rows = []

    def add(rid, issue, question, verdict, headline, study=None):
        study = study or rid.split('-')[0]
        rows.append(dict(id=rid, issue=issue, question=question, verdict=verdict, headline=headline, study=study))
    add('gb', '#8', 'Does balancing over the last W batches beat per-batch balancing?',
        'inconclusive' if A('gb', 'w8')['loss_verdict'] == A('gb', 'w64')['loss_verdict'] == 'inconclusive' else 'check',
        f"dval W=8 {f(A('gb', 'w8')['dval'][0])} / {f(A('gb', 'w8')['dval'][1])}; W=64 {f(A('gb', 'w64')['dval'][0])} / {f(A('gb', 'w64')['dval'][1])}", 'gb')
    for m in ('m4', 'm2', 'm1'):
        a = A('group', m)
        add(f'group-{m}', '#9', f'Limit each token to {m[1]} of 8 expert groups: is the loss cost small?', a['loss_verdict'],
            f"dval {f(a['dval'][0])} / {f(a['dval'][1])}; GPUs per token {a['gpus_per_token'][0]:.2f} vs {t['group']['baseline']['gpus_per_token'][0]:.2f}", 'group')
    h = A('hash', 'hash')
    add('hash', '#10', 'Does a fixed hash of the token id match a learned router?', h['loss_verdict'],
        f"dval {f(h['dval'][0])} / {f(h['dval'][1])}; {h['tok_s_ratio'][0]:.1f}x / {h['tok_s_ratio'][1]:.1f}x tok/s", 'hash')
    g8 = A('gran', 'e8')
    add('gran-top1', '#17', 'Is top-1 with 8 big experts as good as top-8 of 64 small ones?', g8['loss_verdict'],
        f"dval {f(g8['dval'][0])} / {f(g8['dval'][1])}", 'gran')
    mid = [A('gran', k)['loss_verdict'] for k in ('e16', 'e32', 'e128', 'e256')]
    add('gran-rest', '#17', 'Does cutting the same width into 16 to 256 experts change loss?', 'inconclusive' if set(mid) == {'inconclusive'} else 'check',
        'all four within seed noise of 64 x 128', 'gran')
    sv = [A('shared', k)['loss_verdict'] for k in ('rs1', 'rs2p5')]
    add('shared', '#18', 'Does one always-on shared expert help?', 'inconclusive' if set(sv) == {'inconclusive'} else 'check',
        f"dval {f(A('shared', 'rs1')['dval'][0])} / {f(A('shared', 'rs1')['dval'][1])} (scale 1), {f(A('shared', 'rs2p5')['dval'][0])} / {f(A('shared', 'rs2p5')['dval'][1])} (2.5)", 'shared')
    dv = [A('densefirst', k)['loss_verdict'] for k in ('df1', 'df3', 'dfalt')]
    add('densefirst', '#19', 'Should the first layers be dense?', 'inconclusive' if set(dv) == {'inconclusive'} else 'check',
        f"dval {f(A('densefirst', 'df1')['dval'][0])} / {f(A('densefirst', 'df1')['dval'][1])} (first layer dense)", 'densefirst')
    sl = ep['dp_vs_ep8_even']
    add('ep-speed', '#24', 'Does expert parallelism speed up a model that fits on one GPU?',
        'loses' if sl['tier0']['pct'] < -10 else 'inconclusive', f"EP=8 vs EP=1 tok/s/GPU: {sl['tier0']['pct']:+.0f}% (small shape), {sl['large']['pct']:+.0f}% (large shape)", 'ep')
    cs = ep['collapse_slowdown_ep8']
    add('ep-balance', '#25', 'Does balanced routing make the EP step faster than a collapsed router?', 'wins' if min(cs.values()) >= 1.5 else 'check',
        f"collapsed step {cs['tier0']:.2f}x / {cs['large']:.2f}x the balanced step at EP=8", 'ep')
    o2 = ep['overlap_v2_slower']
    add('ep-overlap', '#25', 'Does overlapping all-to-all with compute (2 micro-batches) cut step time?', 'loses' if o2['slower'] == o2['pairs'] else 'check',
        f"slower in {o2['slower']} of {o2['pairs']} paired v2 runs", 'ep')
    pp = st['placement_pass']
    r = st['placement_ratios']
    add('place-greedy', '#26', 'Greedy (EPLB-style) placement vs in-order, same-domain traffic?', 'wins' if pp['same'] else 'check',
        f"excess imbalance cut {min(v['same_ratio'] for v in r.values()):.1f}x to {max(v['same_ratio'] for v in r.values()):.1f}x", 'placement')
    add('place-cross', '#26', 'Does the greedy placement still hold under a domain shift?', 'inconclusive' if not pp['cross'] else 'wins',
        f"cut only {min(v['cross_ratio'] for v in r.values()):.2f}x to {max(v['cross_ratio'] for v in r.values()):.2f}x", 'placement')
    add('place-replicas', '#26', 'Do replicas of the hottest experts cut imbalance a further 2×?', 'inconclusive' if not pp['replicas'] else 'wins',
        f"extra cut {min(v['rep_same_ratio'] for v in r.values()):.2f}x to {max(v['rep_same_ratio'] for v in r.values()):.2f}x (same domain)", 'placement')
    ks = st['k_summary']
    add('serve-k6', '#27', "Serve k'=6 of 8 experts without a counted loss?", 'inconclusive' if ks['6']['max'] < THRESH else 'loses',
        f"cost {ks['6']['min']:+.3f} to {ks['6']['max']:+.3f}, below 0.09", 'serving')
    add('serve-k2', '#27', "Serve k'=2 of 8 experts without a counted loss?", 'loses' if ks['2']['min'] > THRESH else 'inconclusive',
        f"cost {ks['2']['min']:+.2f} to {ks['2']['max']:+.2f} on every checkpoint", 'serving')
    q = st['quant_summary']
    add('quant', '#27', 'Do 4-bit experts cost counted loss?', 'inconclusive' if q['lowbit_max'] < THRESH else 'loses',
        f"int4 / MXFP4 cost {q['lowbit_min']:+.4f} to {q['lowbit_max']:+.4f}; int8 at most {q['int8_max_abs']:.4f}", 'serving')
    fs = st['flips_summary']
    add('flips', '#27', 'Do routing flips (bf16 router, batch size) change loss?', 'inconclusive' if fs['loss_max_abs'] < THRESH else 'loses',
        f"{100 * fs['bf16_min']:.1f}% to {100 * fs['bf16_max']:.1f}% of tokens flip; loss moves at most {fs['loss_max_abs']:.5f}", 'serving')
    # ---- #20 balancer shootout: the lagged (causal) quantile is the headline; the same-batch oracle is a non-causal ceiling
    sh = shoot['arms']
    for arm, base, qtxt in (('sh-quantile-lag', 'bal-bias', 'Lagged (causal) quantile balancer against sign-bias: is the loss difference counted? (MaxVio is the mechanism)'),
                            ('sh-quantile-lag', 'bal-aux-1e-3', 'Lagged (causal) quantile balancer against softmax + aux loss: is the loss difference counted? (MaxVio is the mechanism)'),
                            ('sh-quantile', 'bal-bias', 'Same-batch quantile ORACLE (non-causal ceiling) against sign-bias: is the loss difference counted?')):
        x = sh[arm]['vs'][base]
        mv = x['maxvio_ratio']
        add(f'shootout-{arm[3:]}-{base}', '#20', qtxt, x['loss_verdict'],
            f"Δval {f(x['dval'][0])} / {f(x['dval'][1])}; MaxVio {sh[arm]['seeds'][0]['maxvio']:.3f} / {sh[arm]['seeds'][1]['maxvio']:.3f} vs "
            f"{shoot['baselines'][base]['seeds'][0]['maxvio']:.3f} / {shoot['baselines'][base]['seeds'][1]['maxvio']:.3f} ({mv[0]:.1f}× / {mv[1]:.1f}× lower)", 'shootout')
    # ---- #22 Muon vs AdamW
    for k, lr in (('lr2e-3', '2e-3'), ('lr1e-3', '1e-3')):
        a = mu['arms'][k]
        add(f'muon-{k}', '#22', f'Does Muon (peak lr {lr}) beat AdamW (peak lr 2e-3) on loss, same data and schedule?', a['loss_verdict'],
            f"Δval {f(a['dval'][0])} / {f(a['dval'][1])}; MaxVio {1 / a['maxvio_mech']['ratio'][0]:.2f}× / {1 / a['maxvio_mech']['ratio'][1]:.2f}× the AdamW value (higher, not a 2× change on both seeds)", 'muon')
    # ---- #28 dispatch (one GPU, effect size against the repeat ranges, not the training pass rule)
    lb, bg, cf, rc = dp['loop_over_bmm'], dp['bmm_over_gmm'], dp['cf'], dp['recompute']
    add('dispatch-bmm', '#28', 'Is the padded-bmm dispatch faster than the per-expert loop?', 'wins' if dp['loop_over_bmm_separate'] else 'inconclusive',
        f"balanced routing: {lb['16']:.1f}× / {lb['64']:.1f}× / {lb['256']:.1f}× faster at 16 / 64 / 256 experts; collapsed routing leaves bmm at loop speed; one H100")
    add('dispatch-gmm', '#28', 'Is grouped-GEMM (gmm) faster than padded bmm?', 'wins' if bg['separate'] else 'inconclusive',
        f"{bg['min']:.2f}× to {bg['max']:.2f}× faster wherever it ran; hung on collapsed routing at 64 and 256 experts")
    add('dispatch-cf', '#28', 'Does a capacity factor make the layer cheaper without dropping tokens?', 'loses' if cf['nodrop']['median'] > 0 else 'inconclusive',
        f"{cf['nodrop']['cells']} cells with no drop change step time by {100 * cf['nodrop']['min']:+.1f}% to {100 * cf['nodrop']['max']:+.1f}% (median {100 * cf['nodrop']['median']:+.1f}%); "
        f"{cf['dropped']['faster']} of {cf['dropped']['cells']} cells that drop tokens are faster")
    add('dispatch-recompute', '#28', 'Does activation recompute in the MoE layer save memory at a small step cost?', 'loses' if rc['step_all_slower'] and rc['peak_raised'] else 'inconclusive',
        f"step time {100 * rc['step_min']:+.0f}% to {100 * rc['step_max']:+.0f}%; peak memory {100 * rc['peak_min']:+.0f}% to {100 * rc['peak_max']:+.0f}% (raised in {rc['peak_raised']} of {rc['cells']} cells)")
    # ---- #30 public models (inference only, one checkpoint each, one calibration set)
    for name, label in (('olmoe', 'OLMoE-1B-7B'), ('qwen4', 'Qwen4-35B-A3B (FP8)')):
        o = pub[name]
        add(f'{name}-ep', '#30', f"{label}: does greedy placement cut the 8-GPU imbalance excess 2×, on held-out text?", o['ep']['verdict'],
            f"max/mean GPU load {o['ep']['inorder']['mean']:.3f} in order → {o['ep']['greedy']['mean']:.3f} greedy; excess cut {o['ep']['excess_ratio']:.2f}×")
        pr = o['prune']['rows']

        def pv(crit):
            return [(fr, pr[fr]['verdict'][crit]) for fr in pr]
        for crit, nm in (('reap', 'REAP-style'), ('frequency', 'frequency')):
            if name == 'olmoe' and crit == 'frequency':
                continue
            kinds = {v['kind'] for _, v in pv(crit)}
            verdict = 'wins' if kinds == {'wins'} else 'loses' if kinds == {'loses'} else 'inconclusive'
            fr_txt = ', '.join(f"{100 * pr[fr]['frac']:g}%: Δ {pr[fr][crit]:.4f}" for fr in pr)
            add(f'{name}-prune-{crit}', '#30', f"{label}: does {nm} expert pruning beat random pruning?", verdict,
                f"{fr_txt} against random mean {min(pr[fr]['random_mean'] for fr in pr):.4f} (3 seeds)" if len(pr) == 1 else
                f"{fr_txt} against random means " + ', '.join(f"{pr[fr]['random_mean']:.4f}" for fr in pr))
        if name == 'olmoe':
            f12, f25, f50 = (pr[k]['verdict']['frequency'] for k in ('p125', 'p250', 'p500'))
            add('olmoe-prune-frequency-12', '#30', f'{label}: does frequency pruning of 12.5% of experts beat random pruning?', f12['kind'],
                f"Δ {pr['p125']['frequency']:.4f} against random {pr['p125']['random_mean']:.4f}; a narrow win ({f12['margin']:.1f}× the random spread, under 3×)")
            add('olmoe-prune-frequency-25-50', '#30', f'{label}: does frequency pruning of 25% or 50% of experts beat random pruning?',
                'loses' if f25['kind'] == f50['kind'] == 'loses' else 'inconclusive',
                f"25%: Δ {pr['p250']['frequency']:.4f} against random {pr['p250']['random_mean']:.4f}; 50%: Δ {pr['p500']['frequency']:.4f} against random {pr['p500']['random_mean']:.4f}")
    # ---- #12 Sinkhorn / BASE routing
    for key, nm, base in (('aux', 'softmax + aux loss', 'bal-aux-1e-3'), ('bias', 'sign bias', 'bal-bias')):
        x = sk['vs'][key]
        extra = ('; the comparison also changes the score function (softmax vs sigmoid)' if key == 'bias' else '')
        add(f'sinkhorn-loss-{key}', '#12', f'Does Sinkhorn (BASE-style) balanced routing match the loss of {nm}?', x['loss_verdict'],
            f"Δval {f(x['dval'][0])} / {f(x['dval'][1])}" + ('; seeds disagree in sign' if x['dval'][0] * x['dval'][1] < 0 else '; seed 1 is under 0.09') + extra, 'sinkhorn')
    ev = sk['evalpath']
    m = ev['models']
    add('sinkhorn-mech', '#12', 'Does the training-path balance of Sinkhorn carry to the plain top-k router that serves traffic?',
        'loses' if ev['vs_aux']['mech'] == 'higher' else 'inconclusive',
        f"training-path MaxVio {sk['seeds'][0]['maxvio']:.3f} / {sk['seeds'][1]['maxvio']:.3f} (selection sees the whole batch, never used at inference); eval-path MaxVio "
        f"{m['rt-sinkhorn']['maxvio_mean']:.3f} / {m['rt-sinkhorn-s1']['maxvio_mean']:.3f} with {m['rt-sinkhorn']['dead_total']} / {m['rt-sinkhorn-s1']['dead_total']} dead experts, "
        f"vs {m['bal-aux-1e-3']['maxvio_mean']:.3f} / {m['bal-aux-1e-3-s1']['maxvio_mean']:.3f} and 0 dead for softmax + aux", 'sinkhorn')
    ab = sk['ab']
    add('sinkhorn-speed', '#12', 'Do the 8 Sinkhorn iterations cost step time (same host A/B)?', 'inconclusive',
        f"iters 8 vs 0 step-time ratio {ab['ratio'][0]:.3f} / {ab['ratio'][1]:.3f} / {ab['ratio'][2]:.3f} (mean {ab['ratio_mean']:.3f}); random tokens, untrained router, one H100", 'sinkhorn')
    # ---- #13 deletion tuning on an MoE (v2, unseen WikiText-103; one seed per arm)
    A = dl['arms']
    add('deletion-oneshot', '#13', 'Does one-shot deletion (Wanda or REAP experts, 3.1% of weights) change loss on unseen text?', 'inconclusive',
        f"largest change in either loss {dl['oneshot_max_abs']:.3f} (target and off-domain); one seed", 'deletion')
    add('deletion-dt', '#13', 'Does mask-only deletion tuning lower the loss on unseen text?', 'inconclusive',
        f"Δtarget {f(A['dt_e32']['dtarget'])} (eta 1/32, mask lr 2e-3) / {f(A['dt_e2048']['dtarget'])} (eta 1/2048); off-domain {f(A['dt_e32']['doff'])} / {f(A['dt_e2048']['doff'])}; one seed", 'deletion')
    add('deletion-reap-trained', '#13', 'Does training the survivors after REAP expert deletion lower the loss on unseen text?', 'inconclusive',
        f"Δtarget {f(A['reap_trained']['dtarget'])}; off-domain {f(A['reap_trained']['doff'])}; one seed", 'deletion')
    add('deletion-fft', '#13', 'Does full fine-tuning (lr 2e-4) lower the loss on unseen text?', 'inconclusive',
        f"Δtarget {f(A['fft']['dtarget'])}; off-domain {f(A['fft']['doff'])}; one seed", 'deletion')
    # ---- pre-registered seed wave: Welch 95% interval over 5 seeds; 'effect' = interval excludes 0 (lower loss = wins)
    for c in sw['comparisons']:
        if c['verdict'] == 'not run':
            continue
        v = {'effect': 'wins' if c['mean_delta'] < 0 else 'loses'}.get(c['verdict'], 'inconclusive')
        issue, q = {'rt-hash': ('#10', 'Does a fixed hash of the token id match a learned router?'),
                    'rt-group-g8-m4': ('#9', 'Limit each token to 4 of 8 expert groups: is the loss cost small?'),
                    'df-1': ('#19', 'Should the first layer be dense?'), 'df-3': ('#19', 'Should the first 3 layers be dense?'),
                    'shared-rs1': ('#18', 'Does one shared expert with routed scale 1 lower the loss?'),
                    'shared-rs2.5': ('#18', 'Does one shared expert with routed scale 2.5 lower the loss?')}[c['arm']]
        add(f"seedwave-{c['arm']}", issue, f"Pre-registered, 5 seeds: {q}", v,
            f"Δval {f(c['mean_delta'])} [{f(c['ci_lo'])}, {f(c['ci_hi'])}] (Welch 95% interval of arm minus {c['baseline']}, 5 seeds each)", 'seedwave')
    # ---- #11 expert choice: the pre-declared comparisons (docs/learn/expert-choice.md) against the matched raw-gate controls
    P_ = ec['pairs']
    rr = ec['runs']
    for k, ctl, nm in (('cf1_vs_k8', 'ec-ctl-k8', 'at capacity factor 1 change the loss against the matched raw-gate top-8 token-choice control (ec-ctl-k8)'),
                       ('cf2_vs_k16', 'ec-ctl-k16', 'at capacity factor 2 change the loss against the compute-matched raw-gate top-16 token-choice control (ec-ctl-k16)')):
        x = P_[k]
        add(f"ec-{k.split('_')[0]}", '#11', f'Does expert choice {nm}, on the causal evaluation?', x['loss_verdict'],
            f"Δval {f(x['dval'][0])} / {f(x['dval'][1])} against {ctl} (lower on both seeds, but both under 0.09); the leaky-versus-causal measurement was not run", 'expert_choice')
    g = P_['gate_k8_vs_aux']
    add('ec-gate', '#11', 'Do raw gates (no renormalisation of the kept scores) change the loss of softmax + aux top-8 token choice?', g['loss_verdict'],
        f"Δval {f(g['dval'][0])} / {f(g['dval'][1])} (ec-ctl-k8 against bal-aux-1e-3, one change: norm_topk); seed 1 clears 0.09 by {g['dval'][1] - THRESH:.3f}", 'expert_choice')
    k8, k16 = P_['cf1_vs_k8'], P_['cf2_vs_k16']
    add('ec-mech', '#11', 'Does the expert-choice training path even out expert load at least 2× better than token choice with an aux loss?',
        'met (by construction)' if k8['maxvio']['direction'] == k16['maxvio']['direction'] == 'lower' else 'inconclusive',
        f"MaxVio {rr['ec-cf1']['maxvio']:.3f} / {rr['ec-cf1-s1']['maxvio']:.3f} (cf1) against {rr['ec-ctl-k8']['maxvio']:.3f} / {rr['ec-ctl-k8-s1']['maxvio']:.3f} (ec-ctl-k8), "
        f"{rr['ec-cf2']['maxvio']:.3f} / {rr['ec-cf2-s1']['maxvio']:.3f} (cf2) against {rr['ec-ctl-k16']['maxvio']:.3f} / {rr['ec-ctl-k16-s1']['maxvio']:.3f} (ec-ctl-k16); "
        'zero by construction on the training path; the serving path was not measured', 'expert_choice')
    # ---- #15 ReMoE: loss gated by the sparsity target, and the load mechanism
    b, a = rm['vs']['bias'], rm['seeds']
    add('relu-loss', '#15', 'Does ReMoE (ReLU routing, sparsity target 0.875) match the loss of sign bias, with the sparsity on target?', b['verdict'],
        f"Δval {f(b['dval'][0])} / {f(b['dval'][1])} against bal-bias; achieved sparsity {a[0]['sparsity_last_third']:.3f} / {a[1]['sparsity_last_third']:.3f} over the last third "
        f"(inconclusive: both gaps are under 0.09, and the sparsity target was also missed on seed 0, against the 0.875 ± 0.05 band)" if not rm['hits_all'] else f"Δval {f(b['dval'][0])} / {f(b['dval'][1])} against bal-bias; sparsity on target", 'remoe')
    add('relu-mech', '#15', 'Does ReMoE keep expert load as even as sign bias?', 'loses' if b['maxvio']['direction'] == 'higher' else 'inconclusive',
        f"MaxVio {a[0]['maxvio']:.3f} / {a[1]['maxvio']:.3f} against {rm['baselines']['bias'][0]['maxvio']:.3f} / {rm['baselines']['bias'][1]['maxvio']:.3f}; dead experts at the last log "
        f"{a[0]['dead']} / {a[1]['dead']} against {rm['baselines']['bias'][0]['dead']} / {rm['baselines']['bias'][1]['dead']}; lambda sat at its floor from "
        f"{a[0]['lambda_floor_first_tokens'] / 1e6:.1f}M tokens on both seeds", 'remoe')
    assert all(x['verdict'] != 'check' for x in rows), [x for x in rows if x['verdict'] == 'check']
    rows.sort(key=lambda x: int(x['issue'][1:]))
    return rows


def build_facts():
    """Small derived numbers that the README quotes and that are not a column of any other block: the seam table's scratch-versus-dense
    gap, the capacity-factor drop shares under three definitions, the loss rise when a checkpoint is served with more experts than it was
    trained with (results/full/ana_model_*.json, 262,144 held-out tokens), and the rank of the first MoE layer's MaxVio in the dense-first runs."""
    sc, df = J(R / 'run_moe-scratch.json')['final_val'], J(R / 'run_dense-full.json')['final_val']
    cap = {}
    for n in ('bal-cf1', 'bal-cf125'):
        d = np.asarray(J(R / f'run_{n}.json')['curve']['dropped'])
        cap[n] = dict(last=r6(d[-1]), last9=r6(d[-9:].mean()), last10=r6(d[-10:].mean()), last20=r6(d[-20:].mean()), logs=len(d))
    more = {}
    for p in sorted(R.glob('ana_model_*.json')):
        t = J(p).get('topk_infer')
        if t and 16 in t['k'] and 24 in t['k'] and 8 in t['k']:
            base = t['loss'][t['k'].index(8)]
            more[p.stem[len('ana_model_'):]] = dict(k16=r6(t['loss'][t['k'].index(16)] - base), k24=r6(t['loss'][t['k'].index(24)] - base))
    scratch = [n for n in more if not n.startswith(('rt-hash', 'up-'))]
    first = {}
    for n in ('df-1', 'df-1-s1', 'df-1-s2', 'df-1-s3', 'df-1-s4', 'df-3', 'df-3-s1', 'df-3-s2', 'df-3-s3', 'df-3-s4'):
        rows = [json.loads(l) for l in (ROOT / 'logs' / 'full' / f'{n}.jsonl').read_text().splitlines() if l.strip()]
        mv = np.array([[l['maxvio'] for l in row['layers']] for row in rows])[-20:].mean(0)
        first[n] = dict(first_moe_layer=r6(mv[0]), largest=r6(mv.max()), rank_of_first=int((mv > mv[0]).sum()) + 1, moe_layers=len(mv))
    return dict(
        moe_scratch_vs_dense_full=r6(sc - df),
        capacity=cap,
        more_experts_at_serving=dict(per_checkpoint=more, scratch_learned=sorted(scratch),
                                     k16=dict(min=r6(min(more[n]['k16'] for n in scratch)), max=r6(max(more[n]['k16'] for n in scratch))),
                                     k24=dict(min=r6(min(more[n]['k24'] for n in scratch)), max=r6(max(more[n]['k24'] for n in scratch)))),
        first_moe_layer_maxvio=dict(runs=first, first_is_largest=sum(v['rank_of_first'] == 1 for v in first.values()), n_runs=len(first)))


def build():
    t = build_training()
    ep = build_ep()
    st = build_studies()
    shoot, mu, dp, pub = build_shootout(), build_muon(), build_dispatch(), build_public()
    sk, dl = build_sinkhorn(), build_deletion()
    ec, rm = build_expert_choice(), build_remoe()
    sw = build_seedwave()
    noise = build_noise(t, shoot, mu, sk)
    ec['seed_noise_sd'], rm['seed_noise_sd'] = noise['sigma'], noise['sigma']
    # the runs that were not run, at the logged mean of a 30M-token H100 run (an estimate, never a billed amount)
    sw['cost']['remaining_estimate_usd'] = r6(sw['runs_not_run'] * noise['logged_usd_per_run_h100_30m'])
    sw['cost']['mean_logged_usd_per_run'] = r6(sw['cost']['cost_usd'] / sw['cost']['runs'])        # this wave's own logged mean
    tb = [J(R / f'run_{a}{s}.json')['cost_usd'] for a in ('df-alt', 'gran-256x32', 'gran-128x64', 'rt-sinkhorn') for s in ('', '-s1')]
    sw['cost']['tier_b_existing'] = dict(runs=len(tb), min_usd=r6(min(tb)), max_usd=r6(max(tb)), sum_usd=r6(sum(tb)), mean_usd=r6(sum(tb) / len(tb)),
                                         estimate_not_run_usd=r6(sw['runs_not_run'] * sum(tb) / len(tb)))   # seeds 0 and 1 of the Tier B arms, as logged
    return dict(
        rule=dict(threshold=THRESH, text='A loss difference counts if |dval| > 0.09 and both seeds agree in sign; a mechanism metric counts if it changes at least 2x on both seeds.',
                  maxvio='mean of the last 20 logged values of the layer-averaged MaxVio'),
        train=t, ep=ep, studies=st, shootout=shoot, muon=mu, dispatch=dp, public=pub, sinkhorn=sk, deletion=dl, noise=noise, expert_choice=ec, remoe=rm,
        cost=build_cost(), seedwave=sw, monitoring=build_monitoring(), checks=build_checks(), facts=build_facts(), scoreboard=build_scoreboard(t, ep, st, shoot, mu, dp, pub, sk, dl, sw, ec, rm))


def main():
    data = build()
    js = 'window.MOELAB_P2 = ' + json.dumps(data, separators=(',', ':')) + ';\n'
    js_json = json.dumps(data, indent=1) + '\n'
    out = {ROOT / 'docs' / 'phase2.json': js_json, ROOT / 'docs' / 'phase2.js': js}
    if '--check' in sys.argv:
        bad = [p.name for p, v in out.items() if not p.exists() or p.read_text(encoding='utf-8') != v]
        print('docs/phase2 files stale: ' + ', '.join(bad) if bad else 'phase2 ok')
        sys.exit(1 if bad else 0)
    for p, v in out.items():
        p.write_text(v, encoding='utf-8')
        print('wrote', p.relative_to(ROOT))


if __name__ == '__main__':
    main()
