"""How much a GPU-card offset on loss could move the seed-wave shared-expert intervals (results/seedwave/card_sensitivity_v2.json).

    python tools/seedwave_card_sensitivity.py [--results results/full] [--out results/seedwave/card_sensitivity_v2.json]

No same-seed run exists on both an H100 and an H200, so a small effect of the card on final validation loss is not excluded.  The three
`shared-rs1` seeds 2 to 4 ran on an H200 (3 of its 5 seeds); every `bal-bias-seq` seed and every `shared-rs2.5` seed ran on an H100.  This
tool assumes, for illustration only, that an H200 run's final validation loss is higher than the same run on an H100 by `offset`, subtracts
`offset` from every H200 run in the comparison (arm and baseline) and recomputes the pre-registered Welch 95% interval and verdict
(`tools/seedwave_report.py`, rule unchanged).  The offsets are not estimates of the card effect: nothing in the repo measures it.
"""
import argparse
import json
from pathlib import Path

import seedwave_report as W

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = (-0.02, -0.01, 0.0, 0.01, 0.02)
ARMS = ('shared-rs1', 'shared-rs2.5')
BASE = 'bal-bias-seq'


def analyse(results):
    out = dict(offsets=list(OFFSETS), note='H200 final_val minus offset, then the pre-registered Welch 95% interval; illustrative, not a measured card effect',
               baseline=BASE, arms={})
    base = W.load(results, BASE)
    for arm in ARMS:
        a = W.load(results, arm)
        h200 = sorted(s for s, (_, g) in list(a.items()) if g and 'H200' in g)
        h200_base = sorted(s for s, (_, g) in base.items() if g and 'H200' in g)
        rows = []
        for off in OFFSETS:
            av = [v - (off if g and 'H200' in g else 0.0) for v, g in a.values()]
            bv = [v - (off if g and 'H200' in g else 0.0) for v, g in base.values()]
            m, lo, hi, _ = W.welch(av, bv)
            rows.append(dict(offset=off, mean_delta=round(m, 6), ci_lo=round(lo, 6), ci_hi=round(hi, 6), verdict=W.verdict(lo, hi)))
        out['arms'][arm] = dict(seeds=len(a), h200_seeds=h200, h200_baseline_seeds=h200_base, rows=rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(ROOT / 'results' / 'full'))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'seedwave' / 'card_sensitivity_v2.json'))
    a = ap.parse_args()
    res = analyse(a.results)
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
    for arm, d in res['arms'].items():
        print(arm, d['h200_seeds'])
        for r in d['rows']:
            print(f"  offset {r['offset']:+.2f}: {r['mean_delta']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] {r['verdict']}")


if __name__ == '__main__':
    main()
