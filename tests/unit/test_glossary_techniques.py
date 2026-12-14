"""The glossary entries for the techniques and monitoring metrics that are implemented but not run yet: every worked example is
recomputed from the code, every arm and wave they cite exists and has no result file (so "not run yet" is true), and the README
table "Implemented, not run yet" matches the arm registry (arms, run counts, launch commands)."""
import glob
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

import make_glossary as MG  # noqa: E402

from moelab import arms, experiments  # noqa: E402
from moelab import metrics as M  # noqa: E402
from moelab import mod, mtp, stablemoe  # noqa: E402
from moelab.moe import MoE, MoECfg, _switch_loss, ec_capacity, expert_choice_select, relu_reg  # noqa: E402
from moelab.softmoe import soft_moe_forward  # noqa: E402

pytestmark = pytest.mark.unit
DATA = MG.parse((ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8'))
E = {e['id']: e for e in DATA['entries']}
README = (ROOT / 'README.md').read_text(encoding='utf-8')
D = torch.float64
GROUPS = {'g10': 'Newer techniques', 'g11': 'Monitoring metrics'}
NEW = [e for e in DATA['entries'] if e['group'] in GROUPS]
MEASURED = {'mon-ref', 'ec-cf1', 'ec-cf2', 'ec-ctl-k8', 'ec-ctl-k16', 'rt-relu-s1'}   # arms that have result files: the monitored reference run (its entries say 'measured once') and the expert-choice and ReMoE wave
MEASURED_ENTRIES = {'remoe-relu-routing'}      # a newer-technique entry that now reports a result (README, ReMoE: ReLU routing (#15))


def field(slug, name='Worked example'):
    return E[slug]['f'][MG.FIELDS.index(name)].replace('−', '-')


def has(slug, *strings, name='Worked example'):
    t = field(slug, name)
    for s in strings:
        assert s.replace('−', '-') in t, f'{slug}: {s!r} not in the {name} paragraph'


def t(x):
    return torch.tensor(x, dtype=D)


def f4(x):
    return f'{float(x):.4f}'


# ------------------------------------------------------------------ structure and honesty of the status
def test_two_new_groups_and_their_entry_count():
    assert [g['title'] for g in DATA['groups'][-2:]] == ['Newer techniques (implemented; ReMoE run, the rest not run yet)',
                                                         'Monitoring metrics (issue #23, partly run)']
    assert len(NEW) == 23 and len(E) == 141
    assert '141 entries' in (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')


def test_new_entries_say_not_run_yet_or_not_implemented():
    for e in NEW:
        where = ' '.join(e['f'][4:5] + e['f'][1:2] + e['f'][3:4]).lower()
        if e['id'] in MEASURED_ENTRIES:
            assert 'inconclusive' in where and 'sparsity target' in where, e['term']
            continue
        if e['id'] == 'max-attention-logit-and-routing-trace-not-implemented':
            assert e['f'][6].lower().startswith('none') and 'not implemented' in e['f'][1].lower()
            continue
        assert 'not run yet' in where or 'not run' in where or 'no training arm' in where or 'measured once' in where, e['term']


def test_cited_arms_exist_and_have_no_results():
    runs = set(experiments.all_runs())
    waves = arms.waves()
    results = {Path(f).stem[4:] for f in glob.glob(str(ROOT / 'results' / 'full' / 'run_*.json'))}
    pattern = re.compile(r'^(rn|ec|mod|mon|mtp|stable|rt-relu)-')
    cited = set()
    for e in NEW + [E['expert-choice-routing']]:
        for tok in re.findall(r'`([a-z][\w.\-]+)`', e['f'][4] + ' ' + e['f'][2]):
            if pattern.match(tok) and not tok.endswith(('.md', '.py')):
                cited.add(tok)
    assert {'rn-softcap-3', 'ec-cf1', 'mon-ref', 'mtp-d1', 'stable-f6m', 'mod-c125'} <= cited
    for tok in sorted(cited):
        assert tok in runs or tok in waves, f'unknown arm or wave {tok}'
        assert tok not in results or tok in MEASURED, f'{tok} has a result file: update the glossary entry and the concept map'


def test_waves_cited_in_the_glossary_exist():
    waves = arms.waves()
    for e in NEW + [E['expert-choice-routing']]:
        for w in re.findall(r'waves? `([\w\-]+)`(?:, `([\w\-]+)`)?', e['f'][4]):
            for name in w:
                if name:
                    assert name in waves, (e['term'], name)


def test_every_new_entry_has_a_code_reference_or_says_none():
    for e in NEW:
        code = e['f'][6]
        assert code.lower().startswith('none') or '::' in code, e['term']


# ------------------------------------------------------------------ worked examples: techniques
def test_expert_choice_example():
    sc = t([[.9, .05, .05], [.8, .1, .1], [.7, .2, .1], [.6, .3, .1], [.2, .5, .3], [.1, .2, .7]])
    c = ec_capacity(6, 3, 2, 1.0)
    sel = expert_choice_select(sc, c)
    assert c == 4 and sel.tolist() == [[0, 1, 2, 3], [4, 3, 2, 5], [5, 4, 1, 2]]
    per_token = torch.bincount(sel.reshape(-1), minlength=6).tolist()
    assert per_token == [1, 2, 3, 2, 2, 2]
    has('expert-choice-routing', 'c = 4', 'expert 0 takes tokens 0 to 3', 'expert 1 takes 4, 3, 2, 5', 'expert 2 takes 5, 4, 1, 2',
        '[1, 2, 3, 2, 2, 2]', 'exactly 4 tokens')


def test_remoe_examples():
    g = torch.relu(t([1.2, -0.4, 0.3, -2.0, 0.8]))
    assert g.tolist() == [1.2, 0.0, 0.3, 0.0, 0.8] and int((g > 0).sum()) == 3
    has('remoe-relu-routing', '[1.2, −0.4, 0.3, −2.0, 0.8]'.replace('−', '-'), '[1.2, 0, 0.3, 0, 0.8]', '3 of 5 active')
    gates = t([[1.0, 0, 2], [0, 0, 3]])
    assert float(relu_reg(gates, 1, True)) == 8.25 and float(relu_reg(gates, 1, False)) == 3.0
    has('remoe-relu-routing', '[1, 0, 2]', 'f = [1.5, 0, 3]', '8.25', '3.0')
    cfg = MoECfg(n_experts=4, top_k=2, d_expert=2, router='relu', balance='none', seq_aux=0.0, router_init=0.02)
    assert MoE(2, cfg).c.router == 'relu'


def test_soft_moe_example_leaks_the_future():
    x = t([[[1.0, 0], [0, 1], [1, 1]]])
    y, si, _ = soft_moe_forward(x, x.clone(), lambda s: s, return_slots=True)
    x2 = t([[[1.0, 0], [0, 1], [5, -3]]])
    y2, si2, _ = soft_moe_forward(x2, x2.clone(), lambda s: s, return_slots=True)
    has('soft-moe', f'[{si[0, 0, 0]:.4f}, {si[0, 0, 1]:.4f}]', f'[{si[0, 1, 0]:.4f}, {si[0, 1, 1]:.4f}]', f'[{si2[0, 0, 0]:.4f}, {si2[0, 0, 1]:.4f}]',
        f'[{y[0, 0, 0]:.4f}, {y[0, 0, 1]:.4f}]', f'[{y2[0, 0, 0]:.4f}, {y2[0, 0, 1]:.4f}]')
    assert not torch.allclose(y[0, 0], y2[0, 0])                       # an earlier output moved though no earlier token changed
    yc, _, _ = soft_moe_forward(x, x.clone(), lambda s: s, causal=True, return_slots=True)
    yc2, _, _ = soft_moe_forward(x2, x2.clone(), lambda s: s, causal=True, return_slots=True)
    torch.testing.assert_close(yc[0, :2], yc2[0, :2])                  # the prefix variant is causal


def test_mod_example_and_flop_saving():
    assert mod.mod_k(4, 0.5) == 2 and mod.select_topk(t([[.9, .2, .6, .1]]), 2).tolist() == [[0, 2]]
    assert mod.mod_k(1024, 0.125) == 128
    has('mixture-of-depths-mod', 'c = 2', 'tokens 0 and 2', '128 tokens')
    from moelab.arms.mod import flop_matched_tokens
    for moe in (False, True):
        assert 0.26 < 1 - flop_matched_tokens(moe) / 30_000_000 < 0.28          # "about 27% fewer FLOPs per token"
    assert 'about 27% fewer FLOPs per token' in field('mixture-of-depths-mod', 'What it tells you')


def test_stablemoe_and_fluctuation_examples():
    assert [stablemoe.freeze_step(n, 32768) for n in (6_000_000, 15_000_000, 0)] == [184, 458, None]
    has('stablemoe-router-freeze', 'step ceil(6,000,000 / 32,768) = 184', 'step 458')
    a, b = [[0, 1], [2, 3], [4, 5]], [[1, 0], [2, 6], [7, 8]]
    assert stablemoe.routing_fluctuation(a, b, 'set') == pytest.approx(2 / 3)
    assert stablemoe.routing_fluctuation(a, b, 'slot') == pytest.approx(0.5)
    has('routing-fluctuation', '2/3', '(0 + 0.5 + 1) / 3 = 0.5')


def test_mtp_example():
    assert float(mtp.combine(t(4.0), [t(4.6)], 0.3)) == pytest.approx(5.38)
    assert float(mtp.combine(t(4.0), [t(4.6)], 0.1)) == pytest.approx(4.46)
    has('multi-token-prediction-mtp', '5.38', '4.46')


def test_softcap_and_normalisation_examples():
    cap = [30 * math.tanh(v / 30) for v in (5, 30, 100)]
    has('router-soft-cap', *[f'{v:.3f}' for v in cap])
    m = MoE(2, MoECfg(n_experts=4, top_k=2, d_expert=2, balance='none', seq_aux=0.0, router_softcap=30.0))
    out = m._shape_logits(t([100.0, 5.0]))
    assert float(out[0]) == pytest.approx(cap[2]) and float(out[1]) == pytest.approx(30 * math.tanh(5 / 30))
    m2 = MoE(2, MoECfg(n_experts=4, top_k=2, d_expert=2, balance='none', seq_aux=0.0, logit_norm=1.0, router_in_norm=True))
    ln = m2._shape_logits(t([1.0, 2.0, 3.0, 4.0]))
    has('router-input-and-logit-normalisation', *[f'{float(v):.4f}' for v in ln])
    xin = m2._router_input(t([3.0, 4.0]))
    has('router-input-and-logit-normalisation', *[f'{float(v):.4f}' for v in xin], 'mean square 12.5')


def test_raw_vs_renormalised_example():
    s = torch.softmax(t([2.0, 1, 0, -1]), 0)[:2]
    has('raw-vs-renormalised-gates', *[f'{float(v):.4f}' for v in s], f'{float(s.sum()):.4f}', *[f'{float(v):.4f}' for v in s / s.sum()])
    for arm in ('ec-cf1', 'ec-ctl-k8', 'ec-ctl-k16', 'ec-cf2'):
        assert experiments.all_runs()[arm]['norm_topk'] is False
    assert experiments.all_runs()['rn-nonorm']['norm_topk'] is False


# ------------------------------------------------------------------ worked examples: monitoring metrics
def test_monitoring_entries_examples():
    mb, seq = M.maxvio_by_scope(torch.tensor([[0, 1], [0, 1], [2, 3], [2, 3]]), 2, 2, 4)
    assert float(mb) == 0.0 and seq.tolist() == [1.0, 1.0]
    has('maxvio-scopes-micro-batch-and-per-sequence', '[2, 2, 2, 2]', 'MaxVio 0.0', '1.0 each', 'mean 5.0, p95 9.5, max 10.0')
    assert round(M.maxvio_noise_floor(100, 4, 2), 4) == 0.1665
    has('maxvio-noise-floor', '0.1665', '0.1', '1.6651', f'{M.maxvio_noise_floor(1024, 64, 8):.3f}', f'{M.maxvio_noise_floor(32768, 64, 8):.3f}')
    st = M.selected_weight_stats(t([[2.0, 1.0, 1.0]]))
    has('selected-weight-statistics', f'max q {float(st["max_q"]):.1f}', f4(st['ent_q']), f'Max1/Max2 {float(st["max1_max2"]):.1f}', f4(st['rms']))
    has('top-k-mass', '0.7', '0.5', '0.6')
    assert float(M.topk_mass(t([[.5, .3, .2, 0.0], [.25, .25, .25, .25]]), torch.tensor([[0, 2], [1, 3]]))) == pytest.approx(0.6)
    assert float(M.param_norm([t([3.0, 4.0]), t([12.0])])) == pytest.approx(13.0)
    assert float(M.zero_fraction([t([0.0, 1.0, 0.0, 2.0]), t([0.0])])) == pytest.approx(0.6)
    has('parameter-norm-and-zero-gradient-fraction', 'norm 13', '3 zeros in 5 entries: 0.6')
    loss = float(_switch_loss(t([[[.8, .2], [.6, .4], [.7, .3], [.2, .8]]]), torch.tensor([[[0], [0], [0], [1]]]), 2, 1))
    has('per-layer-auxiliary-loss', '[0.75, 0.25]', '[0.575, 0.425]', '2 · 0.5375', f'{loss:.3f}', f'{loss * 1e-3:.6f}')
    r = M.shared_routed_ratio(t([[3.0, 4.0], [0.0, 5.0], [6.0, 8.0]]), t([[0.0, 2.0], [0.0, 0.0], [3.0, 4.0]]))
    has('shared-to-routed-norm-ratio', f'{float(r["sum_ratio"] / r["n_valid"]):.2f}', f'count {int(r["n_zero"])}', f'{float(r["sum_shared"] / r["sum_routed"]):.3f}')
    en = M.expert_norm_ratios(t([1.0, 2.0, 4.0, 0.0]), torch.tensor([5, 5, 5, 0]))
    has('expert-output-norm-ratios', 'sums 10, 0, 10', f'max/median {en["max_over_median"]:.1f}', f'min/median {en["min_over_median"]:.1f}')
    cont = M.rank_loads([4, 4, 1, 1], M.contiguous_placement(4, 2), 2)
    gr = M.rank_loads([4, 4, 1, 1], M.greedy_placement([4, 4, 1, 1], 2), 2)
    has('simulated-per-rank-load-rank-maxvio', '[8, 2]', f'{M.rank_maxvio(cont):.1f}', '[5, 5]', f'MaxVio {M.rank_maxvio(gr):.0f}')
    mean, mx = M.fanout(torch.tensor([[0, 1], [0, 2]]), torch.tensor([0, 0, 1, 1]), 2)
    has('fan-out-distinct-units-per-token', f'mean {float(mean):.1f}', f'max {float(mx):.0f}')
    ref = M.uniform_reference(64, 8)
    has('uniform-reference-forced-uniform-comparison', f'max q {ref["max_q"]}', f'{ref["ent_q"]:.4f}', f'{ref["rms"]:.4f}', f'{ref["entropy"]:.4f}', f'top-k mass {ref["topk_mass"]}')
    co = M.capacity_overflow(torch.tensor([10, 2, 0, 4]), 4)
    has('intended-demand-over-capacity', f'{float(co["dropped"]):.0f} of 16', f'{float(co["dropped_frac"]):.3f}', f'demand 10 / 4 = {float(co["demand_over_cap"]):.1f}')
    assert [bool(M.is_finite_scalar(t(v))) for v in (1.0, float('nan'), float('inf'))] == [True, False, False]
    has('non-finite-gradient-guard', 'True for 1.0, False for nan and False for inf')


def test_forced_even_numbers_in_the_noise_floor_entry():
    import json
    run = json.loads((ROOT / 'results' / 'full' / 'run_sh-forced-even.json').read_text())
    mv = float(np.mean(run['curve']['maxvio'][-20:]))
    window = 10 * run['tokens_per_step']
    assert f'{mv:.3f}' == '0.013' and f'{M.maxvio_noise_floor(window, 64, 8):.3f}' == '0.013' and window == 327_680
    assert 'logged 0.013' in field('maxvio-noise-floor', 'What it tells you') and '327,680' in field('maxvio-noise-floor', 'What it tells you')


# ------------------------------------------------------------------ README: "Implemented, not run yet"
def readme_section():
    i = README.index('### Implemented, not run yet (needs GPU time)')
    return README[i:README.index('\n### ', i + 5)]


def table_rows():
    return [[c.strip() for c in l.strip().strip('|').split('|')] for l in readme_section().splitlines()
            if l.startswith('|') and not l.startswith('|---') and not l.startswith('| Technique')]


def test_readme_table_matches_the_arm_registry():
    waves = arms.waves()
    runs = set(experiments.all_runs())
    results = {Path(f).stem[4:] for f in glob.glob(str(ROOT / 'results' / 'full' / 'run_*.json'))}
    rows = table_rows()
    assert len(rows) == 5
    total = 0
    for r in rows:
        tech, issue, arm_cell, n_runs, cost, cmd = r
        cmd_names = re.search(r'--names ([\w,\-.]+)', cmd).group(1).split(',')
        if '--task wave' in cmd:
            names = [n for w in cmd_names for n in waves[w]]
        else:
            assert '--task train' in cmd
            names = cmd_names
        assert all(n in runs for n in names), (tech, names)
        assert len(names) == int(n_runs), (tech, len(names), n_runs)
        assert not set(names) & results, f'{tech}: some arms now have results, update the table'
        for tok in re.findall(r'`([\w.\-]+)`', arm_cell):
            if tok in runs:
                assert tok in names or tok + '-s1' in names, (tech, tok)
        total += int(n_runs) if 'minimal slice' not in tech else 0
    assert total == 38 and 'is 38 runs' in readme_section()                # 48 before the expert-choice and ReMoE runs (8 + 2) left the table
    lows = [5.4, 2.3, 8.4, 0.34]
    highs = [5.55, 2.8, 9.9, 0.34]
    assert 16 <= sum(lows) < 17 and 18 <= sum(highs) < 19                # "about $16 to $19" (16.44 and 18.59)
    assert 'about \\$16 to \\$19' in readme_section()


def test_readme_arm_names_all_exist():
    runs = set(experiments.all_runs())
    for tok in re.findall(r'`([a-z]+(?:-[a-z0-9.]+)+)`', readme_section()):
        if re.match(r'(rn|ec|mod|mon|mtp|stable|rt-relu)-', tok):
            assert tok in runs or tok in arms.waves(), tok


def test_readme_costs_match_the_pull_request_figures():
    sec = readme_section()
    for s in ('about \\$5.4 to \\$5.5', 'cost guard\'s \\$5.55', 'about \\$2.3 to \\$2.8', '\\$1.74',
              'about \\$2.6 to \\$3.1', 'about \\$8.4 to \\$9.9', 'about \\$0.34'):
        assert s in sec, s
    assert round(16 * 0.34, 1) == 5.4 and round(3.53 + 1.34, 2) == 4.87 and round(0.94 + 0.80, 2) == 1.74
