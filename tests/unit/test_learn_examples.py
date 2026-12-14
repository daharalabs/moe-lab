"""The rewritten technique pages (docs/learn) cannot drift from the code or the results.

Every worked example is a real function applied to a real tiny tensor (``tools/learn_examples.py``, float64, CPU): this file
recomputes it, asserts the property the page claims (an exact decomposition, an exact conversion, a zero gradient, ...), and
checks that each number the page quotes is in the page text.  Numbers taken from ``results/full`` are recomputed from the files.
Also checked: the seven-part layout of every rewritten page, that every "Glossary links" entry is a real glossary term, that
every link and figure resolves, and that the pages say "not run yet" only for arms that have no result file.
"""
import glob
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

import learn_examples as X  # noqa: E402
import make_glossary as MG  # noqa: E402

from moelab import arms, experiments  # noqa: E402

pytestmark = pytest.mark.unit
LEARN = ROOT / 'docs' / 'learn'
PAGES = {n: (LEARN / f'{n}.md').read_text(encoding='utf-8') for n in (
    '00-what-is-an-moe-layer', '01-router-scoring', '02-load-balancing', '03-upcycling-and-growth', 'expert-choice',
    'soft-moe-and-remoe', 'mixture-of-depths', 'stablemoe-and-mtp', 'router-numerics', 'monitoring-metrics', 'muon', 'shared-experts')}
SEVEN = ['Intuition', 'Mechanism', 'Math', 'Worked example', 'What we measured here', 'Common mistakes', 'Where it is in the code']
SPECIAL = {'monitoring-metrics': ['Intuition', 'How it works', 'Common mistakes', 'Where it is in the code']}   # its items carry the formulas
GLOSS = {e['id']: e['term'] for e in MG.parse((ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8'))['entries']}


def norm(s):
    return s.replace('−', '-').replace('{,}', ',')


def has(page, *strings):
    text = norm(PAGES[page])
    for s in strings:
        assert norm(s) in text, f'{page}: {s!r} is not in the page'


def f(x, n=4):
    return f'{float(x):.{n}f}'


def run(name):
    return X.run(name)


# ------------------------------------------------------------------ layout
def test_rewritten_pages_have_the_seven_parts_in_order():
    for name, text in PAGES.items():
        heads = re.findall(r'^## (.+)$', text, re.M)
        want = SPECIAL.get(name, SEVEN)
        pos = [heads.index(h) for h in want]
        assert pos == sorted(pos), f'{name}: sections out of order: {heads}'
        assert re.search(r'^\*\*Glossary links:\*\* ', text, re.M), f'{name}: no Glossary links line'


def test_glossary_links_are_real_terms():
    for name, text in PAGES.items():
        line = re.search(r'^\*\*Glossary links:\*\* (.+)$', text, re.M).group(1)
        links = re.findall(r'\[([^\]]+)\]\(\.\./GLOSSARY\.md#([\w\-]+)\)', line)
        assert len(links) >= 4, name
        for label, slug in links:
            assert slug in GLOSS, f'{name}: {slug} is not a glossary entry'
            assert label.lower() in GLOSS[slug].lower(), f'{name}: link text {label!r} for {GLOSS[slug]!r}'


def test_links_and_figures_resolve_and_have_alt_text():
    for name, text in PAGES.items():
        for rel in re.findall(r'\]\(((?:\.\./|\./)?[\w./\-]+\.(?:md|py|json|js))(?:#[\w\-]*)?\)', text):
            assert (LEARN / rel).resolve().exists(), f'{name}: {rel}'
        for srcset in re.findall(r'srcset="([^"]+)"', text):
            assert (LEARN / srcset).exists(), f'{name}: {srcset}'
        for src, alt in re.findall(r'<img src="([^"]+)" alt="([^"]*)"', text):
            assert (LEARN / src).exists() and len(alt) > 40, f'{name}: {src}'
        for m in re.finditer(r'<picture><source media="\(prefers-color-scheme: dark\)" srcset="figures/([\w\-]+)-dark\.svg"><img src="figures/([\w\-]+)-light\.svg"', text):
            assert m.group(1) == m.group(2), name


def test_arms_named_in_the_pages_exist_and_not_run_yet_means_no_result_file():
    runs = set(experiments.all_runs())
    results = {Path(p).stem[4:] for p in glob.glob(str(ROOT / 'results' / 'full' / 'run_*.json'))}
    for name, text in PAGES.items():
        for tok in re.findall(r'`([a-z]+(?:-[a-z0-9.]+)+)`', text):
            if re.match(r'(bal|sh|rt|mon|rn|up|grow|opt|shared|df|gran|ec|mod|mtp|stable|stageA|moe|dense)-', tok):
                assert tok in runs or tok in arms.waves(), f'{name}: unknown arm or wave {tok}'
    for arm in ('ec-cf1', 'ec-cf2', 'rt-relu', 'rt-relu-s1'):                # these have results now (README, expert choice and ReMoE sections)
        assert arm in runs and arm in results, arm
    for arm in ('mod-c125', 'mod-moe-c125', 'stable-f6m', 'stable-f15m', 'stable-ctl', 'mtp-d1',
                'mtp-d2', 'mtp-d1-w01', 'rn-nonorm', 'rn-scale-0p5', 'rn-scale-2p83', 'rn-scale-8', 'rn-softcap-3', 'rn-innorm',
                'rn-lognorm', 'rn-bf16', 'mon-forced-even'):
        assert arm in runs and arm not in results, f'{arm}: "not run yet" requires a registered arm and no result file'
    assert 'ec' in arms.waves() and 'relu' in arms.waves()


# ------------------------------------------------------------------ 00 what is an MoE layer
def test_dense_ffn_shapes_and_counts():
    d = X.dims()
    assert d['gate_up'] == (2048, 384) and d['down'] == (384, 1024)
    assert d['ffn_params'] == 3 * 384 * 1024 == 1_179_648
    assert d['expert_w_gu'] == (64, 384, 256) and d['expert_w_d'] == (64, 128, 384) and d['router'] == (64, 384)
    assert d['expert_params'] == 3 * 384 * 128 == 147_456
    assert d['layer_expert_params'] == 64 * 147_456 == 9_437_184
    assert d['dense_ffn_total'] == d['dense_ffn_active'] == d['moe_ffn_active'] == 12 * 1_179_648 == 14_155_776
    assert d['moe_ffn_total'] == 8 * d['dense_ffn_total'] == 113_246_208
    assert d['moe_active'] == d['dense_total'] + 64 * 384 * 12 == 40_854_912        # the experts add storage, not per-token FFN work
    assert d['dense_total'] == 40_560_000 and d['moe_total'] == 139_945_344
    assert 8 * 128 == 1024 == 64 * 128 // 8
    has('00-what-is-an-moe-layer', *(f'{v:,}' for v in (14_155_776, 113_246_208, 40_560_000, 139_945_344, 40_854_912, 147_456, 9_437_184, 294_912)))


def test_the_ffn_is_a_sum_over_hidden_units_and_any_split_is_exact():
    n = X.neuron_sum()
    assert n['max_gap'] < 1e-12 and n['max_gap_halves'] < 1e-12                      # sum of the units' contributions == the dense output
    assert [round(v, 4) for v in n['a']] == [2.1932, -1.7616, 1.4289, 2.9242]
    assert n['g'] == [1, 2, 3, 1] and n['u'] == [3, -1, 0.5, 4]
    p = PAGES['00-what-is-an-moe-layer']
    vec = lambda v: '[' + ', '.join(f'{a:.3f}' for a in v) + ']'                      # noqa: E731
    for j in range(4):
        assert vec(n['cols'][j]).replace('-0.000', '0.000') in norm(p), j
    has('00-what-is-an-moe-layer', '2.1932', '-1.7616', '1.4289', '2.9242')
    short = lambda v: '[' + ','.join(f'{a:.3f}' for a in v) + ']'                    # noqa: E731
    has('00-what-is-an-moe-layer', short(n['yA']), short(n['yB']), short(n['y']))


def test_router_step_numbers():
    r = X.router_scores()['softmax']
    assert [round(v, 3) for v in r['scores']] == [0.644, 0.237, 0.087, 0.032]
    assert [round(v, 3) for v in r['renorm']] == [0.731, 0.269]
    has('00-what-is-an-moe-layer', '[0.644,0.237,0.087,0.032]', '`0.731`', '`0.269`')


def test_00_results_quoted():
    scratch, dense = run('moe-scratch')['final_val'], run('dense-full')['final_val']
    assert f(scratch) == '4.0022' and f(dense) == '4.0288' and f(scratch - dense) == '-0.0266'
    g0 = run('up-shared')['final_val'] - run('dense-cont')['final_val']
    g1 = run('up-shared-s1')['final_val'] - run('dense-cont-s1')['final_val']
    assert (f(g0), f(g1)) == ('0.0057', '0.0054') and abs(g0 - g1) < 0.0004
    assert abs(scratch - dense) < 0.09 and abs(g0) < 0.09 and abs(g1) < 0.09           # so "inconclusive" is the right word
    has('00-what-is-an-moe-layer', '4.0022', '4.0288', '-0.0266', '+0.0057', '+0.0054', '*inconclusive*')


# ------------------------------------------------------------------ 03 upcycling
def test_every_conversion_on_the_toy():
    v = X.variants()
    for name in ('copy', 'copy_k2_random_router', 'copy_switch_zero_router', 'slice'):
        assert v[name]['max_gap'] < 1e-12, name                                      # exact: any router, any k for copy; zero router for the raw gate
    assert v['slice_noscale']['max_gap'] > 1 and all(abs(r - 0.5) < 1e-9 for r in v['slice_noscale']['ratio'])   # exactly dense / S, S = 2
    ratio = v['copy_switch_random_router']['ratio']
    assert abs(ratio[0] - ratio[1]) < 1e-9 and f(ratio[0]) == '1.5423' and f(v['copy_switch_random_router']['max_gap'], 2) == '2.99'
    assert f(v['drop']['ratio'][0], 1) == '-91.8' and f(v['drop']['ratio'][1], 2) == '2.52' and f(v['drop']['max_gap'], 1) == '10.8'
    has('03-upcycling-and-growth', '1.5423, 1.5423', '| 2.99 |', '-91.8, 2.52', '| 10.8 |', '0.5000, 0.5000', '| 2.76 |',
        '$`[-0.1165,5.5157]`$')
    assert [round(x, 4) for x in v['dense']] == [-0.1165, 5.5157]


def test_slice_layout_and_the_tie_break():
    s = X.slice_layout()
    assert s['family'] == [0, 1, 0, 1] and s['scores'] == [0.5] * 4 and s['chosen'] == [0, 1] and s['weights'] == [1.0, 1.0]
    assert s['bias'][2] == s['bias'][3] == -1e-6 and s['bias'][0] == s['bias'][1] == 0       # clone 1 loses every tie


def test_partition_and_shared_are_exact_only_on_average():
    p = X.partition_expectation()
    assert p['n_subsets'] == math.comb(4, 2) == 6
    assert p['partition_gap'] < 1e-12 and p['shared_gap'] < 1e-12
    assert f(p['worst_single'], 2) == '9.04'
    has('03-upcycling-and-growth', '9.04', '(gap below $`10^{-12}`$)', 'all 6 ways')


def test_scale_example_numbers():
    s = X.scale_example()
    assert (s['dense'], s['noscale'], s['scaled']) == (3.5, 0.4375, 3.5)
    has('03-upcycling-and-growth', '0.5,-1,2,0.25,1,-0.5,0.75,0.5', '0.4375', '3.5')
    sl = X.scale_example()['slices']
    assert sum(sl) == 3.5 and sum(x / 8 for x in sl) == 0.4375


def test_raw_gate_against_renormalised_gate():
    r = X.raw_vs_renormalised()
    assert f(r['top_raw']) == '0.1606' and f(r['top_raw_x8']) == '1.2852' and r['top_renorm'] == 1.0
    has('03-upcycling-and-growth', '0.1606', '1.2852', '29%')


def test_renormalised_top1_gives_the_router_no_gradient():
    s = X.starvation()
    # orders of magnitude only: the renormalised value is floating-point noise around an exact zero and its mantissa differs by platform
    assert s['renormalised']['router_grad'] < 1e-20 < 1e-10 < s['raw']['router_grad'] < 1e-8
    assert 1e-9 < s['renormalised']['expert_grad'] < 1e-5 and 1e-9 < s['raw']['expert_grad'] < 1e-5
    has('03-upcycling-and-growth', 'below $`10^{-20}`$ with the renormalised weight', 'about $`10^{-9}`$ with the raw gate', 'of order $`10^{-7}`$')
    r = X.starvation_results()
    assert f(r['up_copy'], 6) == '0.000110' and f(r['up_copy_switch'], 3) == '0.126' and round(r['ratio']) == 1152
    has('03-upcycling-and-growth', '0.000110', '0.126', '1,152 times smaller')


def test_seam_table_matches_the_results_files():
    t = X.seam_table()
    dense = t['dense-cont']['final']
    for arm, (seam, jump, final, gap) in {
            'up-copy': ('4.4555', '0.0000', '4.1404', '+0.110'), 'up-copy-switch': ('4.4582', '+0.0026', '4.1199', '+0.089'),
            'up-slice': ('4.4555', '0.0000', '4.0913', '+0.060'), 'up-slice-noscale': ('8.4994', '+4.0439', '4.0439', '+0.013'),
            'up-partition': ('4.8430', '+0.3875', '4.0499', '+0.019'), 'up-drop': ('5.4908', '+1.0353', '4.0681', '+0.037'),
            'up-shared': ('4.6207', '+0.1651', '4.0365', '+0.006')}.items():
        assert f(t[arm]['seam']) == seam, arm
        j = t[arm]['jump']
        assert (f'{j:+.4f}' if abs(j) > 5e-5 else '0.0000') == jump, arm
        assert f(t[arm]['final']) == final and f'{t[arm]["final"] - dense:+.3f}' == gap, arm
        has('03-upcycling-and-growth', f'| `{arm}` | {seam} | {jump} | {final} | {gap} |')
    assert f(dense) == '4.0308' and f(t['dense-cont']['seam']) == '4.4555'
    ranked = sorted((a for a in t if a.startswith('up-')), key=lambda a: t[a]['final'])                           # fifth and seventh of seven
    assert ranked.index('up-slice') == 4 and ranked.index('up-copy') == 6
    assert f(t['up-slice']['final'] - t['up-slice-noscale']['final'], 3) == '0.047'
    assert abs(t['up-slice']['final'] - t['up-slice-noscale']['final']) < 0.09 and max(a['final'] for a in t.values()) - dense > 0.09
    has('03-upcycling-and-growth', '(0.047)', 'fifth (`up-slice`) and seventh (`up-copy`) of seven', '8.499383 - 4.455521 = 4.043862 and 4.043931')
    seam = run('up-slice-noscale')['seam']
    assert round(seam['val'][seam['step'].index(100)], 2) == 4.54


def test_second_seed_and_learning_rate_numbers():
    assert f(run('up-shared-s1')['final_val']) == '4.0370' and f(run('dense-cont-s1')['final_val']) == '4.0316'
    assert f(run('up-slice-lr0.001')['final_val']) == '4.0552' and f(run('up-slice-lr0.0005')['final_val']) == '4.0893'
    assert f(run('up-slice-lr0.001')['final_val'] - run('up-slice')['final_val'], 3) == '-0.036'
    has('03-upcycling-and-growth', '4.0370 and 4.0316', '4.0552', '4.0893', '(-0.036)')


def test_maxvio_below_one_after_the_seam():
    m = X.maxvio_below_one()
    got = {a: round(v / 1e6, 1) for a, v in m.items()}
    assert got == {'up-slice': 36.4, 'up-slice-noscale': 22.9, 'up-partition': 36.4, 'up-drop': 35.1, 'up-shared': 44.2}
    has('03-upcycling-and-growth', '22.9M (`up-slice-noscale`), 35.1M (`up-drop`), 36.4M (`up-partition` and `up-slice`) and 44.2M (`up-shared`)')


def test_growth_toy_and_results():
    g = X.growth()
    assert g['family_of_expert'] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert 2.0 <= g['top8']['families'] < 2.1 and 1e-5 < g['top8']['gap'] < 1e-2            # top-8 over clones: two families, function changed
    assert g['top32']['families'] == 8.0 and g['top32']['gap'] < 1e-12                # top-32 = 4 x 8: every old pick, exact
    has('03-upcycling-and-growth', 'about **2** distinct families per token', 'by about $`10^{-3}`$ (order of magnitude)', '**8.00** families', 'matches to below $`10^{-12}`$')
    fam = X.growth_results()
    first = {a: v['families_per_token'][0] for a, v in fam.items()}
    assert f(first['grow-clone'], 2) == '2.01' and f(first['grow-noise'], 2) == '2.18' and f(first['grow-clone-k32'], 2) == '8.00'
    top8 = [fam[a]['families_per_token'][-1] for a in fam if a != 'grow-clone-k32']
    assert 5.9 <= min(top8) and max(top8) <= 6.65 and f(fam['grow-clone']['families_per_token'][2], 1) == '5.6'
    stage_a = run('stageA-cont')['final_val']
    rows = {'stageA-cont': ('4.2894', '4.0363'), 'grow-clone': ('5.8749', '4.0961'), 'grow-noise': ('5.7812', '4.0899'),
            'grow-clone-k32': ('4.2894', '4.0238')}
    for arm, (growth_val, final) in rows.items():
        r = run(arm)
        assert f(r['seam']['val'][0]) == growth_val and f(r['final_val']) == final, arm
    assert f(run('grow-clone')['seam']['val'][0] - run('stageA-cont')['seam']['val'][0], 2) == '1.59'
    assert abs(run('grow-clone-k32')['seam']['val'][0] - run('stageA-cont')['seam']['val'][0]) < 2e-5       # exact: 4.2894 and 4.2894
    assert f(stage_a - run('grow-clone-k32')['final_val']) == '0.0124'
    assert max(abs(run(a)['final_val'] - stage_a) for a in ('grow-clone', 'grow-noise')) < 0.09
    has('03-upcycling-and-growth', '| `grow-clone-k32` | exact copies | **32** | **4.2894** | **4.0238**', '+1.59', '2.01 for `grow-clone`', '0.0124 lower')


# ------------------------------------------------------------------ 01 router scoring and 02 load balancing
def test_router_scoring_examples():
    r = X.router_scores()
    assert [round(v, 3) for v in r['sigmoid']['scores']] == [0.881, 0.731, 0.5, 0.269]
    assert [round(v, 3) for v in r['sigmoid']['renorm']] == [0.546, 0.454]
    has('01-router-scoring', '0.644, 0.237, 0.087, 0.032', '0.731, 0.269', '0.881, 0.731, 0.500, 0.269', '0.546, 0.454')
    b = X.bias_selection()
    assert b['before']['chosen'] == [0, 1] and b['after']['chosen'] == [2, 0]
    assert [round(v, 3) for v in b['after']['weights']] == [0.362, 0.638] and [round(v, 3) for v in b['before']['weights']] == [0.546, 0.454]
    assert b['scores'][2] + 0.5 == 1.0 > b['scores'][1]                                # the bias is added to the SELECTION score only
    has('01-router-scoring', '$`0.362`$ and $`0.638`$', '0.546 and 0.454', '$`0.5+0.5=1.0`$')
    v = X.scale_variance()
    assert f(v['std']) == '0.3536' and f(v['gamma'], 2) == '2.83'
    has('01-router-scoring', '$`0.3536`$', '$`\\sqrt8=2.83`$')


def test_router_scoring_results():
    val = lambda n: run(n)['final_val']                                               # noqa: E731
    assert (f(val('bal-bias-softmax')), f(val('bal-bias-seq')), f(val('bal-bias-softmax') - val('bal-bias-seq'))) == ('4.6623', '4.6569', '0.0054')
    assert run('bal-bias-softmax')['cfg']['seq_aux'] == run('bal-bias-seq')['cfg']['seq_aux'] == 1e-4                  # the pair differs only in the score
    assert run('bal-bias')['cfg']['seq_aux'] == 0
    assert (f(val('bal-none')), f(val('bal-none-sigmoid'))) == ('4.6670', '4.6540')
    assert f(val('bal-zloss')) == '4.9426' and f(val('bal-zloss') - val('bal-bias-seq'), 3) == '0.286'
    d, s = (sum(run(n)['curve']['dead'][-9:]) / 9 for n in ('bal-none', 'bal-none-sigmoid'))
    assert round(d) == 246 and round(s) == 112 and round(d / s, 1) == 2.2
    for a, b, d0, d1 in (('sh-zloss-softmax', 'bal-bias', '+0.186', '+0.174'),):
        assert f'{val(a) - val(b):+.3f}' == d0 and f'{val(a + "-s1") - val(b + "-s1"):+.3f}' == d1
    assert f(val('bal-bf16-router')) == '4.6248' and f(val('bal-bf16-router') - val('bal-bias-seq'), 3) == '-0.032'
    has('01-router-scoring', '4.6623', '4.6569', '+0.0054', '4.6670', '4.6540', '246 against 112', '2.2x', '4.9426', '+0.286', '+0.186 and +0.174',
        '4.6248', '-0.032')


def test_load_balancing_examples():
    b = X.balance_example()
    assert b['maxvio'] == 0.6 and round(b['switch'], 1) == 1.2 and b['uniform'] == 1.0 and round(b['collapse'], 1) == 2.8
    assert b['bias_step'] == [-0.001, -0.001, 0.001, 0.001]
    assert X.aux_gradient()['grad'] == pytest.approx([1.6, 1.2, 0.8, 0.4])
    has('02-load-balancing', '$`\\text{MaxVio}=(40-25)/25=0.6`$', '$`E\\sum f_iP_i=1.2`$', '2.8', '[1.6,1.2,0.8,0.4]',
        '$`[-0.001,-0.001,+0.001,+0.001]`$')
    loop = X.bias_loop()
    assert [loop[s]['loads'] for s in (0, 10, 50)] == [[159, 88, 2, 7], [128, 65, 36, 27], [69, 57, 64, 66]]
    assert [f(loop[s]['maxvio'], 3) for s in (0, 10, 50)] == ['1.484', '1.000', '0.078'] and loop[0]['maxvio'] > loop[10]['maxvio'] > loop[50]['maxvio']
    assert [round(v, 2) for v in loop[50]['bias']] == [-0.22, -0.09, 0.13, 0.24]
    has('02-load-balancing', '| 0 | 159, 88, 2, 7 | 1.484 |', '| 10 | 128, 65, 36, 27 | 1.000 |', '| 50 | 69, 57, 64, 66 | 0.078 |', '$`[-0.22,-0.09,+0.13,+0.24]`$')


def test_load_balancing_results():
    val = lambda n: run(n)['final_val']                                               # noqa: E731
    assert round(sum(run('bal-none')['curve']['dead'][-9:]) / 9) == 246
    assert round(run('bal-none')['tok_per_s']) == 47650 and round(run('bal-bias-seq')['tok_per_s']) == 103028 and round(run('bal-aux')['tok_per_s']) == 137185
    assert f(val('bal-bias-fast')) == '4.7899' and f(val('bal-bias')) == '4.6067' and f'{val("bal-bias-fast") - val("bal-bias"):+.3f}' == '+0.183'
    assert f'{val("bal-bias-fast") - val("bal-bias-seq"):+.3f}' == '+0.133' and run('bal-bias-fast')['cfg']['seq_aux'] == run('bal-bias-seq')['cfg']['seq_aux'] == 1e-4
    assert (f(val('bal-aux-1e-1')), f(val('bal-aux')), f(val('bal-aux-1e-3'))) == ('4.7187', '4.7074', '4.6393')
    assert f(val('bal-none')) == '4.6670' and f(val('bal-bias-seq')) == '4.6569'
    has('02-load-balancing', '246 of 768', '47,650', '103,028', '137,185', '4.7899', '4.6067', '+0.133', '+0.183', '4.7187', '4.7074', '4.6393', '4.6569')


# ------------------------------------------------------------------ priority 2 pages
def test_expert_choice_example():
    e = X.expert_choice()
    assert e['c'] == math.ceil(6 * 2 / 3) == 4
    assert e['picks'] == [[0, 1, 2, 3], [4, 3, 2, 5], [5, 4, 2, 3]] and all(len(p) == 4 for p in e['picks'])       # exactly c tokens per expert
    assert e['experts_per_token'] == [1, 1, 3, 3, 2, 2] and sum(e['experts_per_token']) == 12
    assert e['token_choice_load'] == [4, 6, 2] and all(len(r) == 2 for r in e['token_choice'])
    import torch
    by_topk = torch.tensor(e['scores']).topk(2, dim=-1).indices                          # the loads do not depend on the tie rule
    assert torch.bincount(by_topk.reshape(-1), minlength=3).tolist() == [4, 6, 2]
    assert all(len(set(col)) == 4 for col in e['picks'])
    has('expert-choice', '$`c=\\lceil6\\cdot2/3\\rceil=4`$', 'Expert 0 takes tokens 0, 1, 2, 3', 'expert 1 takes tokens 4, 3, 2, 5', 'expert 2 takes tokens 5, 4, 2, 3',
        '$`[1,1,3,3,2,2]`$', '$`[4,6,2]`$')


def test_mixture_of_depths_example():
    m = X.mixture_of_depths()
    assert m['k'] == 2 and m['idx'] == [[0, 2]]
    assert all(m['skipped_unchanged']) and all(m['processed_changed']) and len(m['skipped_unchanged']) == 2        # skipped tokens: bit for bit
    fl = X.mod_flops()
    assert f'{100 * fl["dense"]["saved"]:.1f}' == '27.4' and f'{100 * fl["moe"]["saved"]:.1f}' == '27.5'
    assert (fl['dense']['base'], round(fl['dense']['mod'])) == (299_925_504, 217_665_828)
    assert (fl['moe']['base'], round(fl['moe']['mod'])) == (301_694_976, 218_661_156)
    has('mixture-of-depths', '299,925,504', '217,665,828', '27.4% fewer', '301,694,976', '218,661,156', '27.5% fewer', '$`[0.9,0.2,0.6,0.1]`$')


def test_remoe_and_soft_moe_examples():
    r = X.relu_routing()
    assert r['gates'] == [1.2, 0.0, 0.3, 0.0, 0.8] and r['active'] == 3 and r['reg'] == 8.25 and r['plain'] == 3.0
    assert (r['lam']['below'], round(r['lam']['above'], 4), r['lam']['on']) == (1.2, 0.8333, 1.0)
    has('soft-moe-and-remoe', '$`[1.2,0,0.3,0,0.8]`$', '$`L_{reg}=\\frac12(1.5\\cdot1+3\\cdot2+3\\cdot3)=8.25`$', '$`(3+3)/2=3`$', '0.8333')
    s = X.soft_moe_leak()
    assert [round(v, 3) for v in s['slots_before'][0]] == [0.845, 0.578] and [round(v, 3) for v in s['slots_before'][1]] == [0.578, 0.845]
    assert [round(v, 3) for v in s['slots_after'][0]] == [4.896, -2.920] and [round(v, 3) for v in s['slots_after'][1]] == [0.331, 0.682]
    assert [round(v, 3) for v in s['first_output_before']] == [0.773, 0.649] and [round(v, 3) for v in s['first_output_after']] == [3.668, -1.951]
    assert f(s['first_output_moved'], 3) == '2.895' and s['causal_first_two_moved'] == 0.0                       # the leak, and the causal fix
    has('soft-moe-and-remoe', '$`[0.845,0.578]`$', '$`[0.578,0.845]`$', '$`[4.896,-2.920]`$', '$`[0.331,0.682]`$', '$`[0.773,0.649]`$',
        '$`[3.668,-1.951]`$', '2.895', '(change 0.0)')


def test_stablemoe_and_mtp_examples():
    s = X.stable_freeze()
    assert round(s['set'], 4) == 0.6667 and s['slot'] == 0.5
    assert s['frozen'] == 0.0 < s['trainable'] and 1e-8 < s['trainable'] < 1e-3
    has('stablemoe-and-mtp', '$`2/3`$', '$`(0+0.5+1)/3=0.5`$', 'about $`10^{-6}`$')
    m = X.mtp_shift()
    assert m['y'] == list(range(101, 108))
    assert m['rows'][1] == {'embeds': list(range(101, 107)), 'predicts': list(range(102, 108))}
    assert m['rows'][2] == {'embeds': list(range(102, 107)), 'predicts': list(range(103, 108))}
    assert f(m['total'][0.3], 2) == '5.38' and f(m['total'][0.1], 2) == '4.46'
    has('stablemoe-and-mtp', '$`4.00+0.3\\cdot4.60=5.38`$', '$`4.46`$', '$`[102,\\dots,107]`$', '$`[103,\\dots,107]`$')


def test_router_numerics_examples():
    s = X.soft_cap_and_bf16()
    assert [f(v, 3) for v in s['capped']] == ['4.954', '22.848', '29.924'] and all(v < 30 for v in s['capped'])
    assert s['bf16'] == [3.140625, 3.140625] and s['bf16_spacing'] == 2 ** -6 == 0.015625
    assert round(100 * (1 - s['capped'][0] / 5), 1) == 0.9
    has('router-numerics', '4.954, 22.848, 29.924', '3.140625', '0.015625', '5 loses 0.9%')
    assert f(run('bal-bf16-router')['final_val']) == '4.6248' and f(run('bal-init-big')['final_val'] - run('bal-bias-seq')['final_val'], 3) == '-0.056'
    has('router-numerics', '4.6248', '4.6569', '-0.032', '4.6004', '-0.056')


def test_muon_example_and_results():
    m = X.muon_example()
    assert [round(v, 3) for v in m['sv']] == [3.208, 0.031] and round(m['sv'][0] / m['sv'][1]) == 103
    assert all(abs(v - 1) < 1e-12 for v in m['exact_sv'])
    assert [round(v, 3) for v in m['ns_sv']] == [0.696, 0.688] and f(m['ns_sv'][0] / m['ns_sv'][1], 2) == '1.01'
    assert [[round(v, 3) for v in r] for r in m['exact']] == [[0.988, 0.154], [-0.154, 0.988]]
    has('muon', '$`3.208`$', '$`0.031`$', 'ratio of 103', '$`0.696`$', '$`0.688`$', 'a ratio of 1.01 instead of 103', '0.988&0.154')
    for arm, ref, lr in (('opt-muon', 'bal-bias-seq', '-0.310 / -0.337'), ('opt-muon-lr1e-3', 'bal-bias-seq', '-0.173 / -0.208')):
        d = [run(arm if s == '' else arm + s)['final_val'] - run(ref + s)['final_val'] for s in ('', '-s1')]
        assert ' / '.join(f'{x:+.3f}' for x in d) == lr and all(x < -0.09 for x in d)
        has('muon', lr)


def test_shared_expert_share():
    s = X.shared_share()
    assert f(s[2.5]) == '0.2857' and f(s[1.0]) == '0.5000' and abs(s[2.5] - 1 / 3.5) < 1e-12
    assert math.comb(31, 3) == 4495 and math.comb(32, 4) == 35960 and math.comb(32, 3) == 4960
    has('shared-experts', '$`0.2857`$', '$`0.5000`$', '28.6\\%', '$`\\binom{31}{3}=4{,}495`$', '$`\\binom{32}{4}=35{,}960`$')
    val = lambda n: run(n)['final_val']                                               # noqa: E731
    for arm, want in (('shared-rs1', '-0.024 / -0.089'), ('shared-rs2.5', '-0.055 / -0.105')):
        d = [val(arm if s_ == '' else arm + s_) - val('bal-bias-seq' + s_) for s_ in ('', '-s1')]
        assert ' / '.join(f'{x:+.3f}' for x in d) == want
        assert not all(x < -0.09 for x in d)                                          # so "inconclusive"
        has('shared-experts', want)
    cfg = run('shared-rs1')['cfg']
    assert (cfg['n_experts'], cfg['top_k'], cfg['d_shared'], cfg['d_expert']) == (63, 7, 128, 128)
    has('shared-experts', '4.6334 / 4.5964', '4.6021 / 4.5803', '(4.6569 / 4.6852 on the two seeds)')


def test_monitoring_scopes_example():
    r = X.maxvio_scopes()
    assert r['micro'] == 0.0 and r['per_sequence'] == [1.0, 1.0] and r['per_sequence_counts'] == [[2, 2, 0, 0], [0, 0, 2, 2]]
    has('monitoring-metrics', 'MaxVio 0.0', 'MaxVio 1.0', 'Intuition')


def test_aux_alpha_gaps_are_all_under_the_bar():
    v = [run(n)['final_val'] for n in ('bal-aux-1e-1', 'bal-aux', 'bal-aux-1e-3')]
    assert max(v) - min(v) < 0.09                                                          # every pairwise gap is under the bar
    has('02-load-balancing', 'all under 0.09')


def test_readme_seam_wording_matches_the_results():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    t = X.seam_table()
    gap = t['up-slice']['final'] - t['up-slice-noscale']['final']
    assert f(gap, 3) == '0.047' and gap < 0.09
    ranked = sorted((a for a in t if a.startswith('up-')), key=lambda a: t[a]['final'])
    assert ranked.index('up-slice') == 4 and ranked.index('up-copy') == 6                   # fifth and seventh of seven
    for s in ('finished 0.047 ahead of the exact slice, one seed and under the 0.09 bar, so inconclusive',
              'the two exact arms finished fifth and seventh of seven',
              'finished seventh and fifth of seven', 'I cannot say the no-scale arm is better',
              'cannot attribute it to renormalisation alone', "I do not attribute `up-copy`'s last place (+0.110) to it",
              'that is my leading explanation for the ranking, and no run isolates it',
              'consistent with load evening out setting the ranking (one seed, not isolated)', 'tie at the growth step', '| bias γ = 1e-2 + seq 1e-4 |'):
        assert s in readme, s
    for s in ('does not decide the outcome', 'finished *behind* the inexact ones', 'relearns faster from the shock', 'that, not the seam, decided',
              '23–45M'):
        assert s not in readme, s
    m = {a: round(v / 1e6, 1) for a, v in X.maxvio_below_one().items()}
    assert (m['up-slice-noscale'], m['up-drop'], m['up-partition'], m['up-slice'], m['up-shared']) == (22.9, 35.1, 36.4, 36.4, 44.2)
    for s in ('no-scale slice at 72.9M, drop at 85.1M, partition and exact slice at 86.4M, shared at 94.2M', '23M to 44M'):
        assert s in readme, s
    # the second seed of the pair that was repeated agrees within 0.001
    assert abs(run('up-shared')['final_val'] - run('up-shared-s1')['final_val']) < 0.001 and abs(run('dense-cont')['final_val'] - run('dense-cont-s1')['final_val']) < 0.001


def test_stale_seam_wording_is_gone_from_the_site_and_the_glossary():
    docs = ROOT / 'docs'
    for name in ('index.html', 'GLOSSARY.md', 'glossary.js', 'learn.js', 'CONCEPT_MAP.md'):
        text = (docs / name).read_text(encoding='utf-8')
        for old in ('not the seam', 'relearns faster', '23–45M', 'finished behind the inexact', '10⁻⁴, a thousand times'):
            assert old not in text, (name, old)
    gloss = (docs / 'GLOSSARY.md').read_text(encoding='utf-8')
    assert gloss.count('not attributable to renormalisation alone') == 2 and '23M to 44M' in gloss
    assert 'that is my leading explanation for the ranking, and no run isolates it' in (docs / 'index.html').read_text(encoding='utf-8')
