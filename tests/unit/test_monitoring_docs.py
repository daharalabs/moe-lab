"""docs/learn/monitoring-metrics.md cannot drift from the code or the results: all 14 handbook items are present with the
same fields, every worked example is recomputed from the function it names (float64, CPU), every function, arm, file and
issue it cites exists, and every number taken from a results file is recomputed from that file."""
import glob
import importlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from moelab import experiments
from moelab import metrics as M
from moelab import monitoring as MON
from moelab.moe import _switch_loss

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / 'docs' / 'learn' / 'monitoring-metrics.md').read_text(encoding='utf-8')
FIELDS = ['Definition', 'Formula as implemented', 'Worked example', 'Healthy or unhealthy', 'Where used', 'Pitfalls']
D = torch.float64
NOT_IMPLEMENTED = (10, 11)


def t(x):
    return torch.tensor(x, dtype=D)


def sections():
    out = {}
    for m in re.finditer(r'^### (\d+)\. (.+?)\n(.*?)(?=^### |^## )', PAGE, re.M | re.S):
        fields = {}
        for f in FIELDS:
            g = re.search(rf'^- \*\*{re.escape(f)}\.\*\* (.+)$', m.group(3), re.M)
            fields[f] = g.group(1) if g else None
        out[int(m.group(1))] = {'title': m.group(2), **fields}
    return out


S = sections()


def curve(run):
    return json.loads((ROOT / 'results' / 'full' / f'run_{run}.json').read_text())['curve']


def last20(run, key='maxvio'):
    return float(np.mean(curve(run)[key][-20:]))


def has(item, *strings, field='Worked example'):
    text = S[item][field].replace('−', '-')
    for s in strings:
        assert s in text, f'item {item}: {s!r} not in the {field} text: {text}'


# ------------------------------------------------------------------ structure
def test_all_fourteen_items_have_every_field():
    assert sorted(S) == list(range(1, 15))
    for n, sec in S.items():
        for f in FIELDS:
            assert sec[f] and len(sec[f]) > 8, f'item {n} ({sec["title"]}): missing {f}'


def test_items_10_and_11_are_honestly_not_implemented():
    for n in NOT_IMPLEMENTED:
        assert 'not implemented, follow-up' in S[n]['Formula as implemented'].lower()
        assert 'None (no code)' in S[n]['Worked example']
    assert 'items 10' in PAGE.lower() or 'Items 10' in PAGE
    for n in set(S) - set(NOT_IMPLEMENTED):
        assert 'not implemented' not in S[n]['Formula as implemented'].lower()
        used = S[n]['Where used'].lower()
        assert 'not run yet' in used or 'measured once' in used, f'item {n} must say it was not run, or that it was measured once in mon-ref'


def test_cheat_sheet_has_a_row_per_item_and_names_real_functions():
    rows = [l for l in PAGE.split('## The cheat-sheet')[1].split('**Where each key lands')[0].splitlines()
            if re.match(r'\| \d+ \|', l)]
    assert [int(r.split('|')[1]) for r in rows] == list(range(1, 15))
    for r in rows:
        cells = [c.strip() for c in r.strip('|').split('|')]
        assert len(cells) == 6
        n = int(cells[0])
        if n in NOT_IMPLEMENTED:
            assert 'not implemented' in cells[5]
            continue
        assert cells[5] in ('implemented, not run yet', 'measured once (`mon-ref`)', 'measured once (`mon-ref`); `mon-forced-even` not run yet')
        assert (cells[5] == 'implemented, not run yet') == (n in (5, 9, 14))     # items 5, 9 and 14 were not exercised by mon-ref
        for fn in re.findall(r'`([\w.]+)`', cells[2]):
            name = fn.split('.')[-1]
            if name == 'py':                                  # a file name such as `monitoring.py`
                continue
            assert hasattr(M, name) or hasattr(MON, name) or name in ('observe', 'run', 'aux'), (n, fn)


def test_cited_functions_arms_files_and_issues_exist():
    for mod_name, ref in re.findall(r'`(metrics|monitoring|analysis|moe)\.(\w+)`', PAGE):
        if ref == 'py':
            continue
        mod = importlib.import_module(f'moelab.{mod_name}')
        assert hasattr(mod, ref), f'{mod_name}.{ref}'
    runs = set(experiments.all_runs())
    for tok in re.findall(r'`([a-z]+(?:-[a-z0-9.]+)+)`', PAGE):
        if re.match(r'(bal|sh|rt|mon|rn|up|shared|df|gran|ec|mod|mtp|stable)-', tok):
            assert tok in runs, f'unknown arm {tok}'
    for tok in re.findall(r'`((?:moelab|tests|tools|docs|results|logs|references|papers)/[\w./\-<>]+)`', PAGE):
        if '<' in tok:
            continue
        assert glob.glob(str(ROOT / tok)), f'missing path {tok}'
    for rel in re.findall(r'\]\((\.\./[\w./\-#]+|[\w\-]+\.md)\)', PAGE):
        assert (ROOT / 'docs' / 'learn' / rel.split('#')[0]).resolve().exists(), rel
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    top = max(int(n) for n in re.findall(r'#(\d+)\b', readme))
    assert all(int(n) <= max(top, 85) for n in re.findall(r'(?<![\w&/])#(\d+)\b', PAGE))


def test_page_has_no_math_dollars_except_escaped_currency():
    prose = re.sub(r'\$`[^`]+`\$', '', PAGE)
    assert not re.search(r'(?<!\\)\$(?=\d)', prose), 'unescaped currency dollar'
    assert '\\$' in PAGE


# ------------------------------------------------------------------ worked examples, recomputed
def test_item_1_maxvio_scopes_and_summary():
    assert float(M.maxvio(t([40, 30, 20, 10]))) == pytest.approx(0.6)
    has(1, '0.6', 'mean 25')
    mb, seq = M.maxvio_by_scope(torch.tensor([[0, 1], [0, 1], [2, 3], [2, 3]]), 2, 2, 4)
    assert float(mb) == 0.0 and seq.tolist() == [1.0, 1.0]
    has(1, '[2,2,2,2]', 'MaxVio 0.0', 'MaxVio 1.0 each')
    mean, p95, mx = M.summarize(torch.arange(11, dtype=D))
    has(1, f'mean {float(mean):.1f}', f'p95 {float(p95):.1f}', f'max {float(mx):.1f}')
    # the two noise-floor values quoted in the healthy-or-unhealthy text
    has(1, f'{M.maxvio_noise_floor(1024, 64, 8):.3f}', f'{M.maxvio_noise_floor(32768, 64, 8):.3f}', field='Healthy or unhealthy')


def test_item_1_pitfall_numbers_noise_floor_overstatement():
    g = torch.Generator().manual_seed(0)

    def sim(N, E, k, trials):
        v = []
        for _ in range(trials):
            idx = torch.rand(N, E, generator=g).topk(k, -1).indices
            v.append(float(M.maxvio(torch.bincount(idx.reshape(-1), minlength=E).double())))
        return float(np.mean(v))
    f_small, s_small = M.maxvio_noise_floor(256, 16, 4), sim(256, 16, 4, 1500)
    assert round(f_small, 3) == 0.255 and 0.19 < s_small < 0.21 and 1.2 < f_small / s_small < 1.32      # "up to about 27%", "about 0.20"
    f_big, s_big = M.maxvio_noise_floor(32768, 64, 8), sim(32768, 64, 8, 100)
    assert round(f_big, 3) == 0.042 and 0.033 < s_big < 0.037                                           # "about 0.035"
    assert 'up to about 27%' in S[1]['Pitfalls'] and 'formula 0.255, simulated about 0.20' in S[1]['Pitfalls']


def test_item_1_results_cited():
    text = S[1]['Where used']
    for run, shown in (('bal-bias', '1.22'), ('bal-aux-1e-3', '0.95'), ('bal-bias-seq', '0.53'), ('sh-quantile-lag', '0.13')):
        assert f'{last20(run):.2f}' == shown, (run, last20(run))
        assert f'`{run}`' in text and shown in text
    dead = float(np.mean(curve('bal-none')['dead'][-10:]))
    assert round(dead) == 246 and '246 of 768' in text


def test_item_2_selected_weight_stats_and_topk_mass():
    st = M.selected_weight_stats(t([[2.0, 1.0, 1.0]]))
    has(2, '[0.5,0.25,0.25]', f'max q {float(st["max_q"]):.1f}', f'entropy {float(st["ent_q"]):.4f}',
        f'Max1/Max2 {float(st["max1_max2"]):.1f}', f'RMS {float(st["rms"]):.4f}')
    Pn = t([[0.5, 0.3, 0.2, 0.0], [0.25, 0.25, 0.25, 0.25]])
    idx = torch.tensor([[0, 2], [1, 3]])
    per = [float(Pn[0, [0, 2]].sum()), float(Pn[1, [1, 3]].sum())]
    assert per == [0.7, 0.5] and float(M.topk_mass(Pn, idx)) == pytest.approx(0.6)
    has(2, 'mass is 0.7', 'it is 0.5', 'it is 0.6')


def test_item_3_param_norm_and_zero_fraction():
    has(3, f'norm {float(M.param_norm([t([3.0, 4.0]), t([12.0])])):.0f}')
    z = float(M.zero_fraction([t([0.0, 1.0, 0.0, 2.0]), t([0.0])]))
    has(3, '3 zeros in 5 entries', f'fraction of {z:.1f}')


def test_item_4_switch_loss_example():
    Pn = t([[[0.8, 0.2], [0.6, 0.4], [0.7, 0.3], [0.2, 0.8]]])
    idx = torch.tensor([[[0], [0], [0], [1]]])
    loss = float(_switch_loss(Pn, idx, 2, 1))
    assert loss == pytest.approx(1.075)
    has(4, '[0.75,0.25]', '[0.575,0.425]', '0.5375', f'{loss:.3f}', f'{loss * 1e-3:.6f}')


def test_item_5_shared_routed_ratio():
    r = M.shared_routed_ratio(t([[3.0, 4.0], [0.0, 5.0], [6.0, 8.0]]), t([[0.0, 2.0], [0.0, 0.0], [3.0, 4.0]]))
    mean_ratio = float(r['sum_ratio'] / r['n_valid'])
    ratio_of_means = float(r['sum_shared'] / r['sum_routed'])
    has(5, 'norms 5, 5, 10', 'norms 2, 0, 5', f'{mean_ratio:.2f}', f'count {int(r["n_zero"])}', f'{ratio_of_means:.3f}')
    assert 'has no shared expert' in S[5]['Where used'] and 'not run yet' in S[5]['Where used']
    for arm in ('mon-ref', 'mon-forced-even'):
        assert experiments.all_runs()[arm].get('d_shared', 0) == 0


def test_item_6_flip_rates_and_related_numbers():
    A = torch.tensor([[0, 1], [2, 3], [4, 5]])
    B = torch.tensor([[1, 0], [2, 4], [6, 7]])
    r = M.topk_flip_rates(A, B)
    has(6, f'slot flip $`1-3/6={float(r["slot_flip"]):.1f}`$'.replace('$`1-3/6', '$`1-3/6'), 'token flip $`2/3`$')
    assert float(r['token_flip']) == pytest.approx(2 / 3)
    p2 = json.loads((ROOT / 'docs' / 'phase2.json').read_text())['studies']['flips_summary']
    assert f'{100 * p2["bf16_min"]:.1f}% to {100 * p2["bf16_max"]:.1f}%' in S[6]['Where used']


def test_item_7_expert_norms():
    o = t([[3.0, 4.0], [0.0, 5.0], [0.0, 0.0], [6.0, 8.0]])
    sums = M.segment_norm_sums(o, torch.tensor([2, 0, 2])).double().tolist()
    assert sums == [10.0, 0.0, 10.0]
    r = M.expert_norm_ratios(t([1.0, 2.0, 4.0, 0.0]), torch.tensor([5, 5, 5, 0]))
    has(7, 'sums 10, 0, 10', f'max/median {r["max_over_median"]:.1f}', f'min/median {r["min_over_median"]:.1f}')
    a = json.loads((ROOT / 'results' / 'full' / 'ana_model_moe-scratch.json').read_text())['super']
    assert round(max(a['maxabs'])) == 2464 and 'up to 2,464' in S[7]['Where used']
    assert f'+{a["loss_removed"] - a["base"]:.4f}' in S[7]['Where used']


def test_item_8_rank_metrics_and_placement_numbers():
    counts = [4, 4, 1, 1]
    cont = M.rank_loads(counts, M.contiguous_placement(4, 2), 2)
    greedy = M.rank_loads(counts, M.greedy_placement(counts, 2), 2)
    assert cont.tolist() == [8.0, 2.0] and greedy.tolist() == [5.0, 5.0]
    has(8, '[8,2]', f'{M.rank_maxvio(cont):.1f}', '[5,5]', f'MaxVio {M.rank_maxvio(greedy):.0f}')
    pl = json.loads((ROOT / 'docs' / 'phase2.json').read_text())['studies']['placement']
    six = ('bal-bias', 'bal-bias-s1', 'bal-aux-1e-3', 'bal-aux-1e-3-s1', 'bal-bias-seq', 'bal-bias-seq-s1')      # the README placement table
    inorder = [pl[n]['8']['inorder']['same_mean'] for n in six]
    greedy_same = [pl[n]['8']['greedy']['same_mean'] for n in six]
    text = S[8]['Where used']
    assert f'{min(inorder):.3f} to {max(inorder):.3f} in order' in text
    assert f'{min(greedy_same):.3f} to {max(greedy_same):.3f}' in text
    assert f'{min(inorder) - 1:.3f} to {max(inorder) - 1:.3f}' in text and f'{min(greedy_same) - 1:.3f} to {max(greedy_same) - 1:.3f}' in text


def test_item_9_guard_example_and_no_divergence_claim():
    assert [bool(M.is_finite_scalar(t(x))) for x in (1.0, float('nan'), float('inf'))] == [True, False, False]
    has(9, 'True for 1.0', 'False for `nan`', 'False for `inf`')
    files = glob.glob(str(ROOT / 'results' / 'full' / 'run_*.json'))
    assert sum(bool(json.loads(Path(f).read_text())['diverged']) for f in files) == 0
    assert f'0 of {len(files)} result files' in S[9]['Where used'] and 'ran with the guard off' in S[9]['Where used']
    assert 'one scalar host read per step' in S[9]['Pitfalls']


def test_item_12_fanout_and_group_limited_numbers():
    mean, mx = M.fanout(torch.tensor([[0, 1], [0, 2]]), torch.tensor([0, 0, 1, 1]), 2)
    has(12, f'mean {float(mean):.1f}', f'max {float(mx):.0f}')
    g = json.loads((ROOT / 'docs' / 'phase2.json').read_text())['train']['group']
    text = S[12]['Where used']
    for a in ('m4', 'm2', 'm1'):
        assert f'`rt-group-g8-{a}`' in text
    shown = [f'{g["baseline"]["gpus_per_token"][1]:.2f}'] + [f'{g["arms"][a]["gpus_per_token"][1]:.2f}' for a in ('m4', 'm2', 'm1')]
    assert shown == ['5.40', '3.97', '2.00', '1.00'] and all(s in text for s in shown)


def test_item_13_uniform_reference_and_floor():
    assert round(M.maxvio_noise_floor(100, 4, 2), 4) == 0.1665
    has(13, '0.1665', '1.6651')
    ref = M.uniform_reference(64, 8)
    has(13, f'max q {ref["max_q"]}', f'{ref["ent_q"]:.4f}', f'RMS {ref["rms"]:.4f}', f'{ref["entropy"]:.4f}', f'top-k mass {ref["topk_mass"]}')
    forced = curve('sh-forced-even')
    run = json.loads((ROOT / 'results' / 'full' / 'run_sh-forced-even.json').read_text())
    text = S[13]['Where used']
    assert f'{last20("sh-forced-even"):.3f}' == '0.013' and f'val {run["final_val"]:.4f}' in text
    assert f'{run["tok_per_s"]:,.0f}' in text
    window = 10 * run['tokens_per_step']                      # log_every = 10 steps
    assert window == 327_680 and f'{M.maxvio_noise_floor(window, 64, 8):.3f}' == '0.013' and '327,680' in text
    assert f'{last20("sh-quantile"):.3f}' == '0.009' and '0.009' in S[13]['Pitfalls']
    assert forced['maxvio'] and 'sampling simulation gives about 0.010' in text


def test_item_13_sampling_simulation_at_the_window_scale_is_below_the_formula():
    g = torch.Generator().manual_seed(1)
    v = []
    for _ in range(3):
        idx = torch.rand(327_680, 64, generator=g).topk(8, -1).indices
        v.append(float(M.maxvio(torch.bincount(idx.reshape(-1), minlength=64).double())))
    assert 0.008 < float(np.mean(v)) < 0.012 < M.maxvio_noise_floor(327_680, 64, 8)


def test_item_14_capacity_overflow_and_windows():
    r = M.capacity_overflow(torch.tensor([10, 2, 0, 4]), 4)
    has(14, f'{float(r["dropped"]):.0f} assignments dropped of 16', f'{float(r["dropped_frac"]):.3f}', f'{float(r["n_over"]):.0f} expert over',
        f'demand $`10/4={float(r["demand_over_cap"]):.1f}`$')
    d1, d125 = curve('bal-cf1')['dropped'], curve('bal-cf125')['dropped']
    assert len(d1) == 92
    text = S[14]['Where used'] + S[14]['Pitfalls']
    assert f'{100 * np.mean(d1[-9:]):.1f}%' == '4.6%' and f'{100 * np.mean(d125[-9:]):.1f}%' == '0.3%'
    assert f'{100 * d1[-1]:.1f}%' == '3.9%' and f'{100 * d125[-1]:.1f}%' == '0.2%' and f'{100 * np.mean(d1[-20:]):.1f}%' == '5.4%'
    for s in ('4.6%', '0.3%', '3.9%', '0.2%', '5.4%'):
        assert s in text


def test_item_9_and_14_sanity_of_the_cited_math():
    assert math.isclose(math.log(8), 2.0794, abs_tol=1e-4) and math.isclose(math.log(64), 4.1589, abs_tol=1e-4)
