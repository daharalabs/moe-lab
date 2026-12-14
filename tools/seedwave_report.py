"""Pre-registered analysis of the seed wave (docs/PREREGISTRATION_seedwave.md).

    python tools/seedwave_report.py [--results results/full] [--out results/seedwave] [--fig figures/seedwave_forest.png]
                                    [--tag v2]

`--tag v2` writes summary_v2.json, SUMMARY_v2.md and figures/seedwave_forest_v2.png instead, so a later batch of runs is added
as new files: the files without a tag are the published 18-run snapshot and are never rewritten.

For each comparison (arm vs baseline) the Welch two-sample 95% CI of mean(arm) - mean(baseline) of the final validation
loss over seeds 0-4, and the verdict: 'effect' (CI excludes 0), 'no effect larger than 0.05' (CI inside [-0.05, 0.05]),
else 'inconclusive'.  The two-seed rule (|dval| > 0.09 and both seeds agree in sign) is reported alongside.  Arms with only
the two old seeds are 'not run'.  Every number is read from results/<dir>/run_<name>[-s<k>].json.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HALF = 0.05
THRESH = 0.09
SEEDS = range(5)
COMPARISONS = [  # (arm, baseline)
    ('rt-group-g8-m4', 'bal-bias'), ('rt-hash', 'bal-bias'), ('rt-sinkhorn', 'bal-bias'),
    ('shared-rs1', 'bal-bias-seq'), ('shared-rs2.5', 'bal-bias-seq'), ('df-1', 'bal-bias-seq'), ('df-3', 'bal-bias-seq'),
    ('df-alt', 'bal-bias-seq'), ('gran-256x32', 'bal-bias-seq'), ('gran-128x64', 'bal-bias-seq'),
]


def rname(name, seed):
    return name if seed == 0 else f'{name}-s{seed}'


def load(results, name):
    """{seed: (final_val, gpu)} for the seeds whose result file exists."""
    out = {}
    for s in SEEDS:
        p = Path(results) / f'run_{rname(name, s)}.json'
        if p.exists():
            d = json.loads(p.read_text())
            out[s] = (d['final_val'], d.get('gpu'))
    return out


def welch(a, b):
    """(mean(a) - mean(b), lo, hi, df) of the two-sided 95% Welch interval."""
    from scipy import stats
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se2 = va / na + vb / nb
    se = math.sqrt(se2)
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if se2 > 0 else na + nb - 2
    h = stats.t.ppf(0.975, df) * se
    return ma - mb, ma - mb - h, ma - mb + h, df


def verdict(lo, hi):
    if lo > 0 or hi < 0:
        return 'effect'
    if lo >= -HALF and hi <= HALF:
        return 'no effect larger than 0.05'
    return 'inconclusive'


def two_seed_rule(arm, base):
    if not all(s in arm and s in base for s in (0, 1)):
        return None
    d = [arm[s][0] - base[s][0] for s in (0, 1)]
    return bool(all(abs(x) > THRESH for x in d) and d[0] * d[1] > 0), d


def analyse(results):
    rows, gpus = [], set()
    for a, b in COMPARISONS:
        A, B = load(results, a), load(results, b)
        gpus |= {g for _, g in list(A.values()) + list(B.values()) if g}
        row = dict(arm=a, baseline=b, n_arm=len(A), n_base=len(B), seeds_arm=sorted(A), seeds_base=sorted(B))
        rule = two_seed_rule(A, B)
        row['two_seed_dval'] = None if rule is None else [round(x, 6) for x in rule[1]]
        row['two_seed_rule'] = None if rule is None else ('passes' if rule[0] else 'does not pass')
        if len(A) <= 2 or len(B) <= 2:
            row['verdict'] = 'not run'
        else:
            m, lo, hi, df = welch([v for v, _ in A.values()], [v for v, _ in B.values()])
            row.update(mean_delta=round(m, 6), ci_lo=round(lo, 6), ci_hi=round(hi, 6), df=round(df, 3), verdict=verdict(lo, hi))
            if len(A) < 5 or len(B) < 5:
                row['partial'] = True
        rows.append(row)
    return dict(comparisons=rows, gpus=sorted(gpus), rule=f'Welch 95% CI of arm minus baseline; effect: excludes 0; '
                f'no effect larger than {HALF}: inside [-{HALF}, +{HALF}]; else inconclusive')


def markdown(res):
    f = lambda x: '' if x is None else f'{x:+.3f}'
    L = ['# Seed wave summary', '', res['rule'] + '.', '', f"GPUs seen: {', '.join(res['gpus']) or 'none'}.", '',
         '| arm | baseline | seeds (arm/base) | mean delta | 95% CI | verdict | two-seed rule (dval s0, s1) |', '|---|---|---|---|---|---|---|']
    for r in res['comparisons']:
        ci = f"[{f(r['ci_lo'])}, {f(r['ci_hi'])}]" if 'ci_lo' in r else ''
        old = '' if r['two_seed_rule'] is None else f"{r['two_seed_rule']} ({', '.join(f(x) for x in r['two_seed_dval'])})"
        L.append(f"| {r['arm']} | {r['baseline']} | {r['n_arm']}/{r['n_base']} | {f(r.get('mean_delta'))} | {ci} | "
                 f"{r['verdict']}{' (partial)' if r.get('partial') else ''} | {old} |")
    return '\n'.join(L) + '\n'


def forest(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in res['comparisons'] if 'ci_lo' in r]
    fig, ax = plt.subplots(figsize=(7, 0.45 * max(len(rows), 1) + 1.4))
    ax.axvspan(-HALF, HALF, color='0.9', label='[-0.05, +0.05]')
    ax.axvline(0, color='k', lw=0.8)
    for i, r in enumerate(rows):
        c = {'effect': 'tab:red', 'inconclusive': 'tab:gray'}.get(r['verdict'], 'tab:blue')
        ax.plot([r['ci_lo'], r['ci_hi']], [i, i], color=c, lw=2)
        ax.plot(r['mean_delta'], i, 'o', color=c)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['arm']} vs {r['baseline']}" for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('final validation loss: arm minus baseline (Welch 95% CI)')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(ROOT / 'results' / 'full'))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'seedwave'))
    ap.add_argument('--fig', default=None)
    ap.add_argument('--tag', default='', help="file-name tag for an additive re-run, e.g. 'v2'")
    a = ap.parse_args()
    sfx = f'_{a.tag}' if a.tag else ''
    fig = a.fig or str(ROOT / 'figures' / f'seedwave_forest{sfx}.png')
    res = analyse(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'summary{sfx}.json').write_text(json.dumps(res, indent=1) + '\n')
    (out / f'SUMMARY{sfx}.md').write_text(markdown(res))
    forest(res, fig)
    print(markdown(res))


if __name__ == '__main__':
    main()
