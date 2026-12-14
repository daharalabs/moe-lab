"""docs/phase2.json (the numbers quoted in README Part II and drawn on the companion page) equals the source results."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import export_phase2  # noqa: E402

J = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731


@pytest.fixture(scope='module')
def P():
    return J('docs/phase2.json')


def test_committed_files_are_fresh():
    data = export_phase2.build()
    assert json.loads(json.dumps(data)) == J('docs/phase2.json')
    js = (ROOT / 'docs' / 'phase2.js').read_text()
    assert json.loads(js[len('window.MOELAB_P2 = '):].rstrip().rstrip(';')) == J('docs/phase2.json')


def test_training_values_equal_the_run_files(P):
    for study, arm, n0, n1, base in [('group', 'm2', 'rt-group-g8-m2', 'rt-group-g8-m2-s1', ('bal-bias', 'bal-bias-s1')),
                                     ('gran', 'e256', 'gran-256x32', 'gran-256x32-s1', ('bal-bias-seq', 'bal-bias-seq-s1')),
                                     ('hash', 'hash', 'rt-hash', 'rt-hash-s1', ('bal-bias', 'bal-bias-s1'))]:
        for i, n in enumerate((n0, n1)):
            r = J(f'results/full/run_{n}.json')
            b = J(f'results/full/run_{base[i]}.json')
            s = P['train'][study]['arms'][arm]
            assert s['seeds'][i]['val'] == pytest.approx(r['final_val'], abs=1e-6)
            assert s['seeds'][i]['maxvio'] == pytest.approx(np.mean(r['curve']['maxvio'][-20:]), abs=1e-6)
            assert s['seeds'][i]['gpu'] == r['gpu']
            assert s['dval'][i] == pytest.approx(r['final_val'] - b['final_val'], abs=2e-6)
            assert P['train'][study]['baseline']['seeds'][i]['val'] == pytest.approx(b['final_val'], abs=1e-6)


def test_pass_rule_verdicts(P):
    assert export_phase2.loss_verdict(0.1, 0.2) == 'loses'
    assert export_phase2.loss_verdict(-0.1, -0.2) == 'wins'
    assert export_phase2.loss_verdict(0.2, -0.2) == 'inconclusive'
    assert export_phase2.loss_verdict(0.2, 0.05) == 'inconclusive'
    assert P['train']['group']['arms']['m1']['loss_verdict'] == 'loses'
    assert P['train']['gran']['arms']['e8']['loss_verdict'] == 'loses'
    assert P['train']['shared']['arms']['rs2p5']['loss_verdict'] == 'inconclusive'
    assert export_phase2.mech([2, 2], [1, 1])['counts'] and not export_phase2.mech([2, 2], [1, 1.5])['counts']


def test_ep_values_equal_the_benchmark_file(P):
    d = J('results/ep/bench_h100x8.json')
    for sh in ('tier0', 'large'):
        for e in (1, 2, 4, 8):
            r = [x for x in d['runs'] if (x['shape'], x['ep'], x['routing'], x['overlap'], x['backend']) == (sh, e, 'collapsed', False, 'bmm')][0]
            got = P['ep']['rows'][f'{sh}_ep{e}_collapsed']
            assert got['step_ms'] == pytest.approx(r['step_ms'], abs=1e-5)
            assert got['a2a_bwd'] == pytest.approx(r['breakdown_ms']['a2a_bwd'], abs=1e-5)
    v2 = J('results/ep/overlap_v2_h100x8.json')
    off = [x['step_ms'] for x in v2['runs'] if (x['shape'], x['ep'], x['routing'], x['overlap']) == ('large', 8, 'even', False)]
    on = [x['step_ms'] for x in v2['runs'] if (x['shape'], x['ep'], x['routing'], x['overlap']) == ('large', 8, 'even', True)]
    assert len(off) == len(on) == 3
    assert P['ep']['overlap_v2']['large_ep8']['ratio'] == pytest.approx(statistics.median(on) / statistics.median(off), abs=1e-6)
    assert P['ep']['overlap_v2_slower'] == dict(pairs=12, slower=12)


def test_ep_cost_is_container_seconds_times_gpus_times_rate(P):
    m = J('results/ep/bench_h100x8.json')['meta']
    assert P['ep']['cost']['files']['bench_h100x8'] == pytest.approx(m['container_wall_s'] * m['world'] * m['price_per_gpu_hour'] / 3600, abs=1e-5)


def test_study_values_equal_the_study_files(P):
    e = J('results/studies/ep_bal-bias_v2.json')['result']['8']
    assert P['studies']['placement']['bal-bias']['8']['greedy']['same_mean'] == pytest.approx(e['greedy']['summary']['same_mean'], abs=1e-6)
    k = J('results/studies/k_bal-bias_v2.json')['grid']['renorm']
    assert P['studies']['k']['bal-bias']['delta']['4'] == pytest.approx(k['4'] - k['8'], abs=1e-6)
    q = J('results/studies/quant_bal-bias_v2.json')
    assert P['studies']['quant']['bal-bias']['delta']['int4/experts'] == pytest.approx(q['loss']['int4/experts'] - q['baseline'], abs=1e-6)
    f = J('results/studies/flips_bal-bias_v2.json')['variants']['bf16_router']
    assert P['studies']['flips']['bal-bias']['flip']['bf16_router'] == pytest.approx(f['flip_mean'], abs=1e-6)


def test_cost_counts_only_runs_outside_the_original_study(P):
    orig = {Path(x).stem for x in (ROOT / 'results' / 'ORIGINAL_STUDY.txt').read_text().split()}
    new = [p for p in (ROOT / 'results' / 'full').glob('run_*.json') if p.stem not in orig and not p.stem.startswith('run_rt-sinkhorn') and not export_phase2.is_seedwave(p.stem[4:])
           and p.stem[4:] != export_phase2.MONITOR_RUN and not export_phase2.is_wave(p.stem[4:])]
    assert P['cost']['runs'] == len(new)
    assert P['cost']['cost_usd'] == pytest.approx(sum(json.loads(p.read_text())['cost_usd'] for p in new), abs=1e-5)


def test_cost_has_a_separate_block_for_the_monitored_run():
    m = J('docs/phase2.json')['cost']['monitor']
    d = J('results/full/run_mon-ref.json')
    assert m['runs'] == 1 and m['cost_usd'] == pytest.approx(d['cost_usd'], abs=1e-5) and m['h200_runs'] == 0


def test_readme_quotes_at_least_forty_phase2_numbers_from_the_derived_file():
    import yaml
    claims = yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    assert sum(c.get('file') == 'docs/phase2.json' for c in claims) >= 40


def test_companion_page_keeps_every_old_section_and_adds_part_ii():
    html = (ROOT / 'docs' / 'index.html').read_text()
    for sec in ('seam', 'balance', 'grow', 'inside', 'place', 'claims', 'guide', 'part2'):
        assert f'<section id="{sec}"' in html
    # data.js and phase2.js are loaded after first paint by editorial.js, which starts app.js's charts once they have arrived
    ed = (ROOT / 'docs' / 'editorial.js').read_text()
    assert '<script src="app.js" defer></script>' in html and "'phase2.js'" in ed and ed.index("'data.js'") < ed.index("'phase2.js'")
    assert 'MOELAB_START' in ed and 'MOELAB_START' in (ROOT / 'docs' / 'app.js').read_text()
    assert 'href="#guide"' in html.split('id="part2"')[1]


def _readme():
    return (ROOT / 'README.md').read_text(encoding='utf-8').replace('\\$', '$')


def _sections(text):
    """README split on '## ' and '### ' headings: {heading: body}."""
    import re
    parts = re.split(r'^(#{2,3} .*)$', text, flags=re.M)
    return {parts[i].lstrip('# ').strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _nums(s):
    import re
    return re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?', s.replace('−', '-'))


def test_readme_scoreboard_rows_match_the_derived_scoreboard(P):
    sec = _sections(_readme())['Scoreboard']
    rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in sec.splitlines()
            if ln.startswith('|') and not ln.startswith('|---') and not ln.startswith('| Question')]
    assert len(rows) == len(P['scoreboard'])
    for got, want in zip(rows, P['scoreboard']):
        assert got[0] == want['question']
        assert got[1] == want['issue']
        assert got[2].replace('*', '') == want['verdict'], want['question']
        # every exported headline number appears in the README row (wording and order may differ, e.g. '+4%' is spelled out)
        from collections import Counter
        missing = Counter(_nums(want['headline'])) - Counter(_nums(got[3]))
        assert not missing, (want['question'], got[3], want['headline'])


def test_each_phase2_claim_text_sits_in_its_own_section():
    import yaml
    own = [('train.gb', ['Global-batch balancing (#8)']), ('train.group', ['Group-limited routing (#9)']), ('train.hash', ['Hash routing (#10)']),
           ('train.gran', ['Expert granularity (#17)']), ('train.shared', ['Shared experts (#18)']), ('train.densefirst', ['Dense-first layers (#19)']),
           ('ep.', ['Real expert parallelism: measured vs simulated', 'What it cost']), ('studies.', ['Placement and serving studies (#26, #27)']),
           ('cost.', ['What it cost']), ('shootout.', ['Balancer shootout (#20)']), ('muon.', ['Muon against AdamW (#22)']),
           ('dispatch.', ['Dispatch backends and capacity factor (#28)']), ('public.', ['Public models (#30)']),
           ('sinkhorn.', ['Sinkhorn routing (#12)']), ('deletion.', ['Deletion tuning on an MoE (#13)']), ('noise.', ['Why so many results are inconclusive', 'What it cost']),
           ('expert_choice.', ['Expert-choice routing (#11)']), ('remoe.', ['ReMoE: ReLU routing (#15)']),
           ('seedwave.', ['Seed wave: five seeds for the pre-registered comparisons', 'What it cost']),
           ('monitoring.', ['Monitoring metrics (#23): the first monitored run']),
           ('checks.', None),   # checks.: README wording that names a window or a definition; the sentence sits in any section
           ('facts.', None)]    # facts.: derived numbers quoted in Part I and Part II prose (seam table, capacity, serving, dense-first)
    secs = _sections(_readme())
    claims = yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    bad = []
    for c in claims:
        if c.get('file') != 'docs/phase2.json':
            continue
        names = next(n for k, n in own if c['key'].startswith(k))
        names = (names or list(secs)) + ['Scoreboard', 'Honest limitations']
        if not any(c['text'] in secs[n] for n in names):
            bad.append((c['id'], c['text'], names[0]))
    assert not bad, bad[:10]


# ---------------------------------------------------------------- phase-2b: shootout, Muon, dispatch, public models
def test_shootout_equals_the_shootout_report(P):
    rep = J('results/studies/shootout.json')
    for n, r in rep['rows'].items():
        if n == 'sh-forced-even':
            got = P['shootout']['forced_even']
        elif n.startswith('bal-'):
            b = n[:-3] if n.endswith('-s1') else n
            got = P['shootout']['baselines'][b]['seeds'][n.endswith('-s1')]
        else:
            a = n[:-3] if n.endswith('-s1') else n
            got = P['shootout']['arms'][a]['seeds'][n.endswith('-s1')]
        assert got['val'] == pytest.approx(r['val'], abs=1e-6) and got['maxvio'] == pytest.approx(r['maxvio'], abs=1e-6)
        assert got['dead_max_last20'] == r['dead_max_last20'] and got['dead'] == r['dead']
        if r['tok_s_vs_forced_even'] is None:
            assert got['tok_s_vs_forced_even'] is None
        else:
            assert got['tok_s_vs_forced_even'] == pytest.approx(r['tok_s_vs_forced_even'], abs=1e-6)
    assert P['shootout']['cost_usd'] == pytest.approx(rep['shootout_cost_usd'], abs=1e-3)
    for a, v in rep['verdicts'].items():
        for b, x in v.items():
            mine = P['shootout']['arms'][a]['vs'][b[3:]]
            assert mine['dval'] == pytest.approx(x['dval_seed0_seed1'], abs=1e-4)
            assert {'inconclusive': 'inconclusive', 'worse': 'loses', 'better': 'wins'}[x['loss_verdict']] == mine['loss_verdict']
            assert (x['mechanism_verdict'] == 'maxvio lower >=2x') == (mine['mechanism'] == 'lower')


def test_shootout_zloss_runs_are_on_another_gpu_model_so_no_throughput_ratio(P):
    z = P['shootout']['arms']['sh-zloss-softmax']
    assert all('H200' in s['gpu'] for s in z['seeds']) and all(s['tok_s_vs_forced_even'] is None for s in z['seeds'])
    assert P['shootout']['arms']['sh-zloss-softmax']['vs']['bal-bias']['loss_verdict'] == 'loses'
    assert P['shootout']['arms']['sh-quantile-lag']['vs']['bal-bias']['mechanism'] == 'lower'


def test_muon_equals_the_muon_summary_and_effect_sizes(P):
    m = J('results/full/muon_summary.json')
    for arm, k in (('opt-muon', 'lr2e-3'), ('opt-muon-lr1e-3', 'lr1e-3')):
        got = P['muon']['arms'][k]
        for i, sd in enumerate(('seed0', 'seed1')):
            x = m['arms'][arm]['seeds'][sd]
            assert got['dval'][i] == pytest.approx(x['dval'], abs=2e-6)
            assert got['seeds'][i]['maxvio'] == pytest.approx(x['muon']['maxvio_last20'], abs=1e-6)
            assert got['dead_max_last20'][i] == x['muon']['dead_max_last20']
            assert got['slowdown_pct'][i] == pytest.approx(x['slowdown_pct'], abs=1e-4)
        assert got['loss_verdict'] == 'wins' and not got['maxvio_mech']['counts']
    e = P['muon']['effect']
    assert e['seed_gap'] == pytest.approx(0.028334, abs=1e-6)
    assert e['over_seed_gap'][0] == pytest.approx(e['gain_min'] / e['seed_gap'], abs=1e-4)
    assert e['over_threshold'][1] == pytest.approx(e['gain_max'] / 0.09, abs=1e-4)
    assert P['muon']['cost_usd'] == pytest.approx(sum(J(f'results/full/run_{n}.json')['cost_usd'] for n in
                                                      ('opt-muon', 'opt-muon-s1', 'opt-muon-lr1e-3', 'opt-muon-lr1e-3-s1')), abs=1e-5)


def test_dispatch_equals_the_benchmark_rows(P):
    rows = [json.loads(x) for x in (ROOT / 'results' / 'dispatch' / 'run1.jsonl').read_text().splitlines()]

    def step(E, b, r, cf=0.0, rc=False):
        return statistics.median(x['step_ms'] for x in rows if x.get('status') == 'ok' and (x['E'], x['backend'], x['routing'], x['cf'], x['recompute']) == (E, b, r, cf, rc))
    d = P['dispatch']
    for E in (16, 64, 256):
        assert d['loop_over_bmm'][str(E)] == pytest.approx(step(E, 'loop', 'balanced') / step(E, 'bmm', 'balanced'), abs=1e-5)
    assert d['gmm_unavailable'] == [['collapsed', 64], ['collapsed', 256]]
    assert d['cf']['compared'] == 100 and d['cf']['nodrop']['cells'] == 63 and d['cf']['dropped'] == dict(cells=37, faster=31)
    assert d['recompute']['cells'] == 25 and d['recompute']['step_all_slower']
    assert d['cost_usd'] is None and d['container_wall_s'] == pytest.approx(281.079376, abs=1e-5)
    assert d['verify']['effective'] == ['gmm'] and d['verify']['within_5pct']


def test_public_models_equal_the_study_files(P):
    for name in ('olmoe', 'qwen4'):
        r = J(f'results/public/{name}/{name}_study.json')
        o = P['public'][name]
        assert o['base_nll'] == pytest.approx(r['base']['nll'], abs=1e-6)
        assert o['router']['maxvio_mean'] == pytest.approx(np.mean(r['A_router']['maxvio']), abs=1e-6)
        assert o['router']['dead_total'] == sum(r['A_router']['dead'])
        assert o['ep']['greedy']['mean'] == pytest.approx(r['C_ep']['greedy']['mean'], abs=1e-6)
        for row in o['prune']['rows'].values():
            res = r['D_prune']['results'][str(row['frac'])]
            assert row['reap'] == pytest.approx(res['reap']['delta_nll'], abs=1e-6)
            assert row['frequency'] == pytest.approx(res['frequency']['delta_nll'], abs=1e-6)
    q = P['public']['qwen4']
    assert q['ep']['slots_per_gpu'] == dict(greedy=32, rep_m_G=33, rep_m_2G=34)
    assert P['public']['olmoe']['ep']['slots_per_gpu'] == dict(greedy=8, rep_m_G=9, rep_m_2G=10)
    # the removed-routing-mass finding (recomputed from calibration_counts, A_router.counts and the REAP score)
    rm = q['prune']['rows']['p250']
    assert rm['removed']['frequency']['mass_held_mean'] < 0.02 < 0.09 < rm['removed']['reap']['mass_held_mean']
    assert rm['removed']['frequency']['near_dead_share'] > 0.7 > 0.3 > rm['removed']['reap']['near_dead_share']
    assert rm['overlap']['mean'] == pytest.approx(0.44, abs=0.01)
    # the verdict rule (below the lowest random seed by more than the random spread) on hand-made numbers
    assert P['public']['olmoe']['prune']['rows']['p250']['verdict']['frequency']['kind'] == 'loses'
    assert P['public']['olmoe']['prune']['rows']['p125']['verdict']['frequency']['margin'] < 3
    assert q['prune']['rows']['p250']['verdict']['frequency']['kind'] == 'wins'


def test_cost_groups_add_up_and_unrecorded_costs_stay_null(P):
    c = P['cost']
    assert sum(g['runs'] for g in c['by_group'].values()) == c['runs'] == 51
    assert sum(g['cost_usd'] for g in c['by_group'].values()) == pytest.approx(c['cost_usd'], abs=1e-5)
    assert all(j['cost_usd'] is None for j in c['jobs_without_recorded_cost'].values())
    assert c['h200_runs'] == 7


def test_scoreboard_is_ordered_by_issue_and_covers_the_new_studies(P):
    issues = [int(r['issue'][1:]) for r in P['scoreboard']]
    assert issues == sorted(issues)
    assert {'#20', '#22', '#28', '#30'} <= {r['issue'] for r in P['scoreboard']}
    assert all(r['verdict'] in ('wins', 'loses', 'inconclusive', 'met (by construction)') for r in P['scoreboard'])


# ---------------------------------------------------------------- phase-2c: Sinkhorn (#12), deletion tuning (#13), seed noise
def test_sinkhorn_equals_the_result_files(P):
    sk = P['sinkhorn']
    for i, n in enumerate(('rt-sinkhorn', 'rt-sinkhorn-s1')):
        r = J(f'results/full/run_{n}.json')
        assert sk['seeds'][i]['val'] == pytest.approx(r['final_val'], abs=1e-6)
        assert sk['seeds'][i]['val_train_gap'] == pytest.approx(r['final_val'] - r['final_train'], abs=1e-6)
        assert sk['seeds'][i]['maxvio'] == pytest.approx(np.mean(r['curve']['maxvio'][-20:]), abs=1e-6)
    ev = J('results/sinkhorn/sinkhorn_evalpath.json')['models']
    for n, m in sk['evalpath']['models'].items():
        assert m['maxvio_mean'] == pytest.approx(ev[n]['maxvio_mean'], abs=1e-6) and m['dead_total'] == sum(ev[n]['dead_per_layer'])
    assert [sk['evalpath']['models'][n]['dead_total'] for n in ('rt-sinkhorn', 'rt-sinkhorn-s1', 'bal-aux-1e-3')] == [4, 2, 0]
    ab = J('results/sinkhorn/sinkhorn_ab.json')
    assert sk['ab']['ratio_mean'] == pytest.approx(ab['ratio_mean'], abs=1e-6)
    assert sk['ab']['ratio'] == pytest.approx([a / b for a, b in zip(ab['step_s_iters8'], ab['step_s_iters0'])], abs=1e-6)


def test_sinkhorn_verdicts_are_the_ones_in_the_notes(P):
    sk = P['sinkhorn']
    assert sk['vs']['aux']['loss_verdict'] == 'inconclusive' and sk['vs']['aux']['dval'][0] * sk['vs']['aux']['dval'][1] < 0   # signs disagree
    assert sk['vs']['bias']['loss_verdict'] == 'inconclusive' and min(abs(x) for x in sk['vs']['bias']['dval']) < 0.09
    assert sk['vs']['bias']['train_maxvio_mech']['counts']                      # the training path passes the 2x rule ...
    assert sk['evalpath']['vs_aux']['mech'] == 'higher'                         # ... but the deployed router is worse than the baseline
    sb = {r['id']: r for r in P['scoreboard']}
    assert sb['sinkhorn-mech']['verdict'] == 'loses' and sb['sinkhorn-loss-aux']['verdict'] == 'inconclusive'


def test_deletion_equals_the_result_files_and_every_arm_is_one_seed(P):
    dl = P['deletion']
    b = J('results/deletion/v2/base.json')
    for k, f in (('dt_e32', 'dt_e32_mlr2e-3_s0'), ('fft', 'fft_lr2e-4_s0'), ('reap_oneshot', 'expert_reap_oneshot'), ('wanda_e32', 'wanda_e32')):
        d = J(f'results/deletion/v2/{f}.json')
        assert dl['arms'][k]['dtarget'] == pytest.approx(d['target'] - b['target'], abs=1e-6)
        assert dl['arms'][k]['doff'] == pytest.approx(d['off'] - b['off'], abs=1e-6)
    assert all(a['seeds'] == 1 and a['verdict'] == 'inconclusive (one seed)' for a in dl['arms'].values())
    assert all(r['verdict'] == 'inconclusive' for r in P['scoreboard'] if r['issue'] == '#13')
    d = J('results/deletion/v2/dt_e32_mlr2e-3_s0.json')
    first = [h for h in d['hist'] if 'dynamics' in h]
    assert dl['arms']['dt_e32']['dynamics']['0']['share_trainable'] == 1.0
    assert dl['arms']['dt_e32']['dynamics']['100']['share_trainable'] == pytest.approx(first[1]['dynamics']['share_trainable'], abs=1e-6)
    assert first[1]['dynamics']['share_trainable'] < 0.0111
    assert dl['oneshot_max_abs'] <= 0.003 + 1e-9
    assert dl['cost_usd'] is None and dl['v1']['arms']['dt_routed']['dtarget'] == pytest.approx(-0.008216, abs=1e-6)


def test_seed_noise_pairs_and_pooled_sd(P):
    sys.path.insert(0, str(ROOT / 'tools'))
    import seed_noise
    ps = [p for p in seed_noise.pairs() if not export_phase2.is_wave(p['name'])]          # the published estimate: the five pairs of the expert-choice and ReMoE wave are listed apart
    assert len(ps) == P['noise']['summary']['all']['n'] == len(P['noise']['pairs']) == 32
    assert all(p['name'] + '-s1' for p in ps) and {'bal-bias', 'bal-bias-seq', 'bal-aux-1e-3', 'dense', 'rt-hash', 'rt-sinkhorn'} <= {p['name'] for p in ps}
    d30 = [p['d'] for p in ps if p['tokens_m'] < 40]
    assert P['noise']['sigma'] == pytest.approx(np.sqrt(np.mean(np.square(d30) / 2)), abs=1e-6)
    for c in P['noise']['comparisons']:
        assert c['n_est'] == pytest.approx(2 * (2.8 * P['noise']['sigma'] / abs(c['mean'])) ** 2, rel=1e-4)
        assert c['cost_usd'] == pytest.approx(c['runs_total'] * 0.4, abs=1e-6)
        assert c['seeds_per_arm'] >= c['n_est'] and c['seeds_per_arm'] - c['n_est'] < 1 + 1e-9 or c['seeds_per_arm'] == 1


def test_seeds_counts_separate_rule_resolved_from_mean_difference_sizing(P):
    N = P['noise']
    cs = N['comparisons']
    assert all(c['resolved_by_rule'] == (c['verdict'] in ('wins', 'loses')) for c in cs)
    assert N['resolved_with_two'] == sum(c['seeds_per_arm'] <= 2 for c in cs)
    assert N['two_seed_resolved_by_rule'] + N['two_seed_inconclusive'] == N['resolved_with_two']
    assert N['two_seed_resolved_by_rule'] == sum(c['seeds_per_arm'] <= 2 and c['resolved_by_rule'] for c in cs)
    assert N['resolved_by_rule'] == sum(c['resolved_by_rule'] for c in cs)


def test_cost_has_a_separate_sinkhorn_block_and_the_51_run_total_is_unchanged(P):
    assert P['cost']['runs'] == 51 and P['cost']['sinkhorn']['runs'] == 2
    assert P['cost']['sinkhorn']['cost_usd'] == pytest.approx(sum(J(f'results/full/run_{n}.json')['cost_usd'] for n in ('rt-sinkhorn', 'rt-sinkhorn-s1')), abs=1e-5)


def test_readme_has_the_new_sections_and_keeps_the_old_ones():
    secs = _sections(_readme())
    for h in ('Sinkhorn routing (#12)', 'Deletion tuning on an MoE (#13)', 'Why so many results are inconclusive', 'Scoreboard', 'Honest limitations', 'Public models (#30)'):
        assert h in secs
    assert 'one seed' in secs['Deletion tuning on an MoE (#13)'] and 'non-causal' in secs['Sinkhorn routing (#12)']


# ---------------------------------------------------------------- pre-registered seed wave
def test_seedwave_block_equals_the_summary_file_and_the_run_files(P):
    sw, sm = P['seedwave'], J('results/seedwave/summary_v2.json')
    for got, want in zip(sw['comparisons'], sm['comparisons']):
        for k in want:
            assert got[k] == want[k], (got['arm'], k)
    for c in sw['comparisons']:
        for s, v in zip(c['seeds_arm'], c['vals_arm']):
            assert v == pytest.approx(J(f"results/full/run_{c['arm'] if s == 0 else c['arm'] + '-s' + str(s)}.json")['final_val'], abs=1e-6)


def test_seedwave_counts_cost_and_verdicts(P):
    sw = P['seedwave']
    files = sorted(p for p in (ROOT / 'results' / 'full').glob('run_*.json') if export_phase2.is_seedwave(p.stem[4:]))
    assert sw['runs_done'] == len(files) == 24 and sw['runs_not_run'] == 12 and sw['runs_planned'] == 36
    assert sw['cost']['cost_usd'] == pytest.approx(sum(json.loads(p.read_text())['cost_usd'] for p in files), abs=1e-5)
    assert sw['batch1']['runs'] == 18 and sw['batch2']['runs'] == 6
    assert sw['batch1']['cost_usd'] + sw['batch2']['cost_usd'] == pytest.approx(sw['cost']['cost_usd'], abs=1e-5)
    b2 = [J(f'results/full/run_{a}-s{k}.json') for a in ('shared-rs1', 'shared-rs2.5') for k in (2, 3, 4)]
    assert sw['batch2']['cost_usd'] == pytest.approx(sum(d['cost_usd'] for d in b2), abs=1e-5)
    assert sw['batch2']['h200_runs'] == sorted(f'shared-rs1-s{k}' for k in (2, 3, 4)) and sw['batch1']['h200_runs'] == []
    assert sw['new_run_gpus'] == ['NVIDIA H100 80GB HBM3', 'NVIDIA H200']
    v = {c['arm']: c['verdict'] for c in sw['comparisons']}
    assert v['rt-hash'] == 'effect' and v['df-1'] == 'effect'
    assert v['rt-group-g8-m4'] == v['df-3'] == v['shared-rs1'] == v['shared-rs2.5'] == 'inconclusive'
    assert sorted(a for a, x in v.items() if x == 'not run') == sorted(sw['arms_not_run']) and len(sw['arms_not_run']) == 4
    assert sw['equivalence_reached'] is False
    for c in sw['comparisons']:
        assert c['two_seed_rule'] == 'does not pass'
    sb = {r['id']: r['verdict'] for r in P['scoreboard'] if r['id'].startswith('seedwave-')}
    assert sb == {'seedwave-rt-group-g8-m4': 'inconclusive', 'seedwave-rt-hash': 'loses', 'seedwave-df-1': 'wins', 'seedwave-df-3': 'inconclusive',
                  'seedwave-shared-rs1': 'inconclusive', 'seedwave-shared-rs2.5': 'inconclusive'}


def test_seedwave_outcome_numbers_are_in_the_summary_note(P):
    c, txt = P['seedwave']['cost'], (ROOT / 'results' / 'seedwave' / 'SUMMARY.md').read_text()   # the published first-stage note, unchanged
    assert f"Credits used {c['credits_used']:.2f} against the planned {c['stop_line']:.2f}" in txt
    assert f"{c['cancelled_runs']} runs, about ${c['cancelled_credit_about']} of credit" in txt


def test_page_has_a_data_driven_seed_wave_section_with_a_table_and_shape_legend():
    js = (ROOT / 'docs' / 'app.js').read_text(encoding='utf-8')
    assert "id=\"p2-sw-h\"" in js and 'P.seedwave' in js and "dataTable(h, 'Seed wave" in js and "$('#p2-sw-f-lg')" in js
    assert 'not run' in js and 'seedwave-' in js


def test_readme_seed_wave_section_quotes_the_derived_numbers(P):
    sec = _sections(_readme())['Seed wave: five seeds for the pre-registered comparisons']
    for c in P['seedwave']['comparisons']:
        if c['verdict'] != 'not run':
            assert f"{c['mean_delta']:+.3f}" in sec and f"{c['ci_lo']:+.3f}" in sec and f"{c['ci_hi']:+.3f}" in sec
    for arm in P['seedwave']['arms_not_run']:
        assert f'`{arm}`' in sec


def test_seedwave_summary_file_is_what_the_report_tool_computes_from_the_run_files():
    pytest.importorskip('scipy')
    import seedwave_report
    now = seedwave_report.analyse(str(ROOT / 'results' / 'full'))
    assert now == J('results/seedwave/summary_v2.json')
    assert (ROOT / 'results' / 'seedwave' / 'SUMMARY_v2.md').read_text().startswith(seedwave_report.markdown(now))
    # the published 18-run snapshot is unchanged: every comparison it completed has the same numbers now, and the two it lacked are new
    old = J('results/seedwave/summary.json')
    new = {c['arm']: c for c in now['comparisons']}
    for c in old['comparisons']:
        if c['verdict'] != 'not run':
            assert new[c['arm']] == c, c['arm']
    assert {c['arm'] for c in old['comparisons'] if c['verdict'] == 'not run'} - {c['arm'] for c in now['comparisons'] if c['verdict'] == 'not run'} \
        == {'shared-rs1', 'shared-rs2.5'}


def test_preregistration_addendum_2_and_summary_v2_quote_the_derived_numbers(P):
    add = (ROOT / 'docs' / 'PREREGISTRATION_seedwave.md').read_text().split('## Addendum 2')[1]
    notes = (ROOT / 'results' / 'seedwave' / 'SUMMARY_v2.md').read_text().split('## Outcome notes')[1]
    sw = P['seedwave']
    for c in sw['comparisons']:
        if c['arm'] in ('shared-rs1', 'shared-rs2.5'):
            row = f"| `{c['arm']}` vs `bal-bias-seq` | {c['mean_delta']:+.3f} | [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}] | {c['verdict']} |"
            assert row in add
            assert f"{c['mean_delta']:+.3f}, 95% interval [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}], {c['verdict']}" in notes or \
                f"{c['mean_delta']:+.3f}, [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}], {c['verdict']}" in notes
        if c['verdict'] != 'not run':
            assert f"{c['half_width']:.3f}" in notes
    assert f"\\${sw['batch2']['cost_usd']:.2f}" in add and f"${sw['batch2']['cost_usd']:.2f}" in notes and f"${sw['cost']['cost_usd']:.2f}" in notes
    assert f"{sw['batch2']['gpu_hours']:.2f} GPU-hours" in notes and f"{sw['cost']['gpu_hours']:.2f} GPU-hours" in notes
    assert sw['batch2']['h200_runs'] == [f'shared-rs1-s{k}' for k in (2, 3, 4)] and 'three `shared-rs1` seeds (2, 3, 4) ran on an H200' in add
    assert f"{sw['runs_done']} of {sw['runs_planned']}" in notes and f"{sw['runs_not_run']} runs" in notes
