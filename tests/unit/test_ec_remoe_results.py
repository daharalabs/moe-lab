"""The expert-choice (#11) and ReMoE (#15) results: every verdict is recomputed here from results/full/run_*.json and logs/full/*.jsonl with
plain numpy (not with tools/export_phase2.py), and the README sections, guide pages, glossary, concept map and page data are checked against it."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import export_phase2  # noqa: E402

pytestmark = pytest.mark.unit
R = ROOT / 'results' / 'full'
WAVE = [a + s for a in ('ec-cf1', 'ec-cf2', 'ec-ctl-k8', 'ec-ctl-k16', 'rt-relu') for s in ('', '-s1')]


def run(n):
    return json.loads((R / f'run_{n}.json').read_text())


def rows(n):
    return [json.loads(x) for x in (ROOT / 'logs' / 'full' / f'{n}.jsonl').read_text().splitlines() if x.strip()]


def val(n):
    return run(n)['final_val']


def word(d0, d1):
    """The two-seed pass rule, written out again here."""
    if d0 > 0.09 and d1 > 0.09:
        return 'loses'
    if d0 < -0.09 and d1 < -0.09:
        return 'wins'
    return 'inconclusive'


def delta(arm, base):
    return [val(arm) - val(base), val(arm + '-s1') - val(base + '-s1')]


@pytest.fixture(scope='module')
def P():
    return json.loads((ROOT / 'docs' / 'phase2.json').read_text())


PAIRS = {'cf1_vs_k8': ('ec-cf1', 'ec-ctl-k8', 'inconclusive'), 'cf2_vs_k16': ('ec-cf2', 'ec-ctl-k16', 'inconclusive'),
         'gate_k8_vs_aux': ('ec-ctl-k8', 'bal-aux-1e-3', 'loses'), 'gate_k16_vs_aux': ('ec-ctl-k16', 'bal-aux-1e-3', 'inconclusive'),
         'cf1_vs_aux': ('ec-cf1', 'bal-aux-1e-3', 'inconclusive'), 'cf1_vs_bias': ('ec-cf1', 'bal-bias', 'loses'),
         'cf2_vs_aux': ('ec-cf2', 'bal-aux-1e-3', 'inconclusive'), 'cf2_vs_bias': ('ec-cf2', 'bal-bias', 'loses')}


def test_the_wave_is_ten_h100_runs_with_logs_and_no_divergence():
    for n in WAVE:
        d = run(n)
        assert d['gpu'].startswith('NVIDIA H100') and not d['diverged'] and d['steps'] == 915
        assert (ROOT / 'logs' / 'full' / f'{n}.jsonl').exists() and (ROOT / 'logs' / 'full' / f'{n}.log').exists()
        assert d['cfg']['tokens'] == 30_000_000


def test_one_change_each_the_configs_differ_where_the_pages_say():
    cfg = lambda n: run(n)['cfg']  # noqa: E731
    # the gate convention alone: ec-ctl-k8 against bal-aux-1e-3 differ only in norm_topk (every other differing key is a newer field with its default)
    a, b = cfg('ec-ctl-k8'), cfg('bal-aux-1e-3')
    assert (a['norm_topk'], b['norm_topk']) == (False, True)
    same = [k for k in b if k not in ('name', 'save', 'norm_topk')]
    assert all(a[k] == b[k] for k in same), [k for k in same if a[k] != b[k]]
    c1, k8 = cfg('ec-cf1'), cfg('ec-ctl-k8')
    assert (c1['router'], k8['router'], c1['balance'], k8['balance']) == ('expert_choice', 'learned', 'none', 'aux')
    assert c1['norm_topk'] is False and k8['norm_topk'] is False and c1['top_k'] == k8['top_k'] == 8 and c1['ec_capacity'] == 1.0
    c2, k16 = cfg('ec-cf2'), cfg('ec-ctl-k16')
    assert c2['ec_capacity'] == 2.0 and k16['top_k'] == 16 and k16['recompute'] is True and c2['recompute'] is False
    r = cfg('rt-relu')
    assert (r['router'], r['balance'], r['top_k'], r['n_experts'], r['relu_lambda0'], r['relu_alpha']) == ('relu', 'none', 8, 64, 1e-8, 1.2)


@pytest.mark.parametrize('key', sorted(PAIRS))
def test_expert_choice_loss_verdicts_recomputed(P, key):
    arm, base, want = PAIRS[key]
    d = delta(arm, base)
    assert word(*d) == want == P['expert_choice']['pairs'][key]['loss_verdict']
    assert P['expert_choice']['pairs'][key]['dval'] == pytest.approx(d, abs=2e-6)


def test_the_named_comparisons_say_what_the_pages_say():
    k8, k16, gate = delta('ec-cf1', 'ec-ctl-k8'), delta('ec-cf2', 'ec-ctl-k16'), delta('ec-ctl-k8', 'bal-aux-1e-3')
    assert all(x < 0 for x in k8 + k16) and max(abs(x) for x in k8 + k16) < 0.09        # lower on both seeds, but under 0.09: inconclusive
    assert all(x > 0.09 for x in gate) and gate[1] - 0.09 < 0.004                       # the gate convention loses; seed 1 clears the line by 0.003


def test_expert_choice_mechanism_numbers():
    for n in ('ec-cf1', 'ec-cf1-s1', 'ec-cf2', 'ec-cf2-s1'):
        rs = rows(n)
        assert all(l['maxvio'] == 0.0 and l['dead'] == 0 for r in rs for l in r['layers'])       # exactly c tokens per expert in every layer, every log
        c = run(n)['curve']
        assert np.mean(c['maxvio'][-20:]) == 0.0 and c['dead'][-1] == 0
    for n in ('ec-ctl-k8', 'ec-ctl-k8-s1', 'ec-ctl-k16', 'ec-ctl-k16-s1'):
        c = run(n)['curve']
        assert np.mean(c['maxvio'][-20:]) > 0.5 and set(c['zero_tok']) == {0.0}
    zt = np.mean(run('ec-cf1')['curve']['zero_tok'][-20:]), np.mean(run('ec-cf1-s1')['curve']['zero_tok'][-20:])
    assert 0 < zt[0] < zt[1] < 0.001                                                    # about 0.01% and 0.09% of tokens have no expert
    for n in ('ec-cf2', 'ec-cf2-s1'):
        assert np.mean(run(n)['curve']['zero_tok'][-20:]) < 1e-5


def test_mech_zero_counts_a_zero_arm_as_an_unbounded_improvement_and_two_zeros_as_no_change():
    m = export_phase2.mech_zero([0.85, 0.86], [0.0, 0.0])
    assert m['counts'] and m['direction'] == 'lower' and m['ratio'] == [None, None]
    z = export_phase2.mech_zero([0, 0], [0, 0])
    assert not z['counts'] and z['direction'] == 'none'
    assert export_phase2.mech_zero([1.2, 1.7], [26.0, 17.2])['direction'] == 'higher'
    assert not export_phase2.mech_zero([1.0, 1.0], [0.8, 3.0])['counts']


def relu_third(n):
    c = run(n)['curve']
    tok = np.array(c['tokens'], float)
    return np.array(c['sparsity'], float)[tok >= tok[-1] * 2 / 3]


def test_remoe_target_rule_miss_and_dead_gate_mode(P):
    th = [relu_third('rt-relu').mean(), relu_third('rt-relu-s1').mean()]
    off = [t - 0.875 for t in th]
    assert [abs(o) <= 0.05 for o in off] == [False, True]                              # seed 0 misses the band by 0.004, seed 1 is inside
    assert 0.054 < off[0] < 0.0545 and 0.041 < off[1] < 0.0415
    rm = P['remoe']
    assert rm['hits_target'] == [False, True] and not rm['hits_all']
    d = delta('rt-relu', 'bal-bias')
    assert word(*d) == 'inconclusive' and max(d) < 0.09 and min(d) > 0                # higher on both seeds, neither counts
    assert rm['vs']['bias']['verdict'] == 'inconclusive' == rm['vs']['bias']['loss_verdict']
    assert word(*delta('rt-relu', 'bal-aux-1e-3')) == 'inconclusive' and delta('rt-relu', 'bal-aux-1e-3')[0] * delta('rt-relu', 'bal-aux-1e-3')[1] < 0
    for n in ('rt-relu', 'rt-relu-s1'):
        c = run(n)['curve']
        lam = np.array(c['relu_lambda'])
        assert lam.min() == pytest.approx(1e-30) and lam[-1] == pytest.approx(1e-30)         # the controller's clamp
        floor = lam <= 1.0000001e-30
        assert floor.sum() == 52 and floor[-52:].all() and not floor[:40].any()           # at the floor from log 41 (13.4M tokens) to the end
        s = np.array(c['sparsity'])
        assert s.max() > 0.93 and s[-1] > 0.875                                          # above the target to the end
        assert c['tokens'][40] == 13_434_880


def test_remoe_mechanism_and_layers_recomputed(P):
    base = [np.mean(run(n)['curve']['maxvio'][-20:]) for n in ('bal-bias', 'bal-bias-s1')]
    arm = [np.mean(run(n)['curve']['maxvio'][-20:]) for n in ('rt-relu', 'rt-relu-s1')]
    assert all(b / a <= 0.5 for a, b in zip(arm, base))                                 # at least 2x worse on both seeds
    assert [run(n)['curve']['dead'][-1] for n in ('rt-relu', 'rt-relu-s1')] == [370, 322]
    assert [run(n)['curve']['dead'][-1] for n in ('bal-bias', 'bal-bias-s1')] == [1, 1]
    assert P['remoe']['vs']['bias']['maxvio']['direction'] == 'higher' and P['remoe']['vs']['bias']['maxvio']['counts']
    last = rows('rt-relu')[-20:]
    zt = np.array([[l['zero_tok'] for l in r['layers']] for r in last]).mean(0)
    act = np.array([[l['active_mean'] for l in r['layers']] for r in last]).mean(0)
    assert zt[5] > 0.99 and act[5] < 0.01 and act[0] > 28 and (act < 0.5).sum() == 3  # layer 5 is a skipped FFN; layer 0 stays near dense
    last1 = rows('rt-relu-s1')[-20:]
    act1 = np.array([[l['active_mean'] for l in r['layers']] for r in last1]).mean(0)
    assert (act1 < 0.5).sum() == 0
    # active experts per token: 64 x (1 - last-third sparsity), against 8 for top-8
    assert [round(64 * (1 - relu_third(n).mean()), 2) for n in ('rt-relu', 'rt-relu-s1')] == [4.54, 5.36]


def test_costs_run_counts_and_the_published_noise_estimate_are_unchanged_or_separate(P):
    cost = {a: sum(run(a + s)['cost_usd'] for s in ('', '-s1')) for a in ('ec-cf1', 'ec-cf2', 'ec-ctl-k8', 'ec-ctl-k16', 'rt-relu')}
    assert P['cost']['expert_choice']['cost_usd'] == pytest.approx(sum(v for k, v in cost.items() if k != 'rt-relu'), abs=1e-5)
    assert P['cost']['remoe']['cost_usd'] == pytest.approx(cost['rt-relu'], abs=1e-5)
    assert P['cost']['expert_choice']['runs'] == 8 and P['cost']['remoe']['runs'] == 2
    assert sum(cost.values()) == pytest.approx(4.2625, abs=1e-4)
    assert P['cost']['runs'] == 51                                                       # the phase-2a total is untouched
    assert P['checks']['runs']['total'] == len(list(R.glob('run_*.json'))) == 139 and P['checks']['runs']['main_study'] == 115
    n = P['noise']
    assert n['sigma'] == pytest.approx(0.028998, abs=1e-6) and n['summary']['horizon30m']['n'] == 29      # the pooled SD is the published 29-pair figure
    d30 = [val(a + '-s1') - val(a) for a in ('ec-cf1', 'ec-cf2', 'ec-ctl-k8', 'ec-ctl-k16', 'rt-relu')]
    assert {p['name'] for p in n['wave_pairs']} == {'ec-cf1', 'ec-cf2', 'ec-ctl-k8', 'ec-ctl-k16', 'rt-relu'}
    assert sorted(p['d'] for p in n['wave_pairs']) == pytest.approx(sorted(d30), abs=1e-5)
    all34 = [p['d'] for p in n['pairs'] if p['tokens_m'] < 40] + d30
    assert n['sigma_with_wave'] == pytest.approx(np.sqrt(np.mean(np.square(all34) / 2)), abs=1e-6) and len(all34) == 34 == n['n30_with_wave']
    assert n['logged_usd_per_run_h100_30m'] == pytest.approx(0.340726, abs=1e-6) and n['logged_runs_h100_30m'] == 66


def test_scoreboard_rows_and_words(P):
    sb = {r['id']: r for r in P['scoreboard']}
    assert {k: sb[k]['verdict'] for k in ('ec-cf1', 'ec-cf2', 'ec-gate', 'ec-mech', 'relu-loss', 'relu-mech')} == {
        'ec-cf1': 'inconclusive', 'ec-cf2': 'inconclusive', 'ec-gate': 'loses', 'ec-mech': 'met (by construction)', 'relu-loss': 'inconclusive', 'relu-mech': 'loses'}
    assert [r['id'] for r in P['scoreboard'] if r['issue'] == '#11'] == ['ec-cf1', 'ec-cf2', 'ec-gate', 'ec-mech']
    assert 'by construction' in sb['ec-mech']['headline'] and 'not measured' in sb['ec-mech']['headline']


def test_the_unrun_measurements_are_stated_as_not_run(P):
    assert P['expert_choice']['not_run'][:2] == ['route_mismatch', 'loss_gap'] and P['expert_choice']['checkpoints_local'] is False
    assert not list((ROOT / 'results').rglob('*route_mismatch*')) and not list((ROOT / 'results').rglob('*loss_gap*'))
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    sec = readme[readme.index('### Expert-choice routing (#11)'):readme.index('### ReMoE: ReLU routing (#15)')]
    assert 'were not run' in sec and 'not measured' in sec and 'not a measurement of the mismatch' in sec
    assert 'non-causal' in sec and 'norm_topk' in sec and 'Three Modal workspaces' in sec


def test_docs_carry_the_same_words_and_numbers(P):
    pr = P['expert_choice']['pairs']
    f = lambda x: f'{x:+.3f}'  # noqa: E731
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    ec = readme[readme.index('### Expert-choice routing (#11)'):readme.index('### ReMoE: ReLU routing (#15)')]
    rm = readme[readme.index('### ReMoE: ReLU routing (#15)'):readme.index('### Implemented, not run yet')]
    for k in ('cf1_vs_k8', 'cf2_vs_k16', 'gate_k8_vs_aux'):
        assert f"{f(pr[k]['dval'][0])} / {f(pr[k]['dval'][1])}" in ec
    assert '**Gate convention alone: loses.**' in ec and '**Selection effect, capacity factor 1: inconclusive.**' in ec
    assert 'Loss against `bal-bias`: inconclusive.' in rm and 'The dead-gate failure mode showed up.' in rm and 'it would be inconclusive even if seed 0 had hit the target' in rm
    for name in ('learn/expert-choice.md', 'learn/soft-moe-and-remoe.md'):
        t = (ROOT / 'docs' / name).read_text(encoding='utf-8')
        assert '**Result.**' in t and 'inconclusive' in t
        assert '**Not run yet' not in t and 'have no results yet' not in t and 'training arms not run yet' not in t     # the old status lines are gone
    js = (ROOT / 'docs' / 'learn.js').read_text(encoding='utf-8')
    for tid in ('expert-choice', 'soft-moe-and-remoe'):
        item = js[js.index(f'"id": "{tid}"'):]
        item = item[:item.index('"viz"')]
        assert '"status": "results"' in item and '"verdict"' in item
    gl = (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')
    cm = (ROOT / 'docs' / 'CONCEPT_MAP.md').read_text(encoding='utf-8')
    for text in (gl, cm):
        assert 'inconclusive' in text[text.index('Expert-choice routing'):]
    row = next(line for line in cm.splitlines() if line.startswith('| [Expert-choice routing]'))
    assert row.split('|')[5].strip().startswith('tested')
    row = next(line for line in cm.splitlines() if line.startswith('| [ReMoE (ReLU routing)]'))
    assert row.split('|')[5].strip().startswith('tested')
    sec = readme[readme.index('### Implemented, not run yet'):]
    sec = sec[:sec.index('\n### ', 5)]
    assert '`ec-cf1`' not in sec.split('\n\n', 2)[2] and '`rt-relu`' not in sec.split('\n\n', 2)[2]    # the two rows left the not-run table


def test_review_wording_facts(P):
    """Facts behind the wording: the last third starts at 19,988,480 tokens (32 of 92 logs); the controls had dead experts early, none at the end;
    the ReMoE loss row is inconclusive on the loss gaps alone (both under 0.09), the missed target is a second reason."""
    c = run('rt-relu')['curve']
    tok = np.array(c['tokens'])
    third = tok >= tok[-1] * 2 / 3
    assert tok[third][0] == 19_988_480 and third.sum() == 32 and len(tok) == 92 == P['remoe']['seeds'][0]['log_points']
    assert P['remoe']['seeds'][0]['third_first_tokens'] == 19_988_480
    peak = {n: max(run(n)['curve']['dead']) for n in ('ec-ctl-k8', 'ec-ctl-k8-s1', 'ec-ctl-k16', 'ec-ctl-k16-s1')}
    assert max(peak.values()) == 174 and all(run(n)['curve']['dead'][-1] == 0 for n in peak)
    assert all(max(run(n)['curve']['dead']) == 0 for n in ('ec-cf1', 'ec-cf1-s1', 'ec-cf2', 'ec-cf2-s1'))
    assert P['remoe']['vs']['bias']['loss_verdict'] == 'inconclusive' and max(delta('rt-relu', 'bal-bias')) < 0.09
    sb = {r['id']: r for r in P['scoreboard']}
    assert 'both gaps are under 0.09' in sb['relu-loss']['headline'] and sb['ec-mech']['verdict'] == 'met (by construction)'
