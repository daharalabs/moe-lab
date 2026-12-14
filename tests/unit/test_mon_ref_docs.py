"""The first monitored run (mon-ref, issue #23): every number the README, the monitoring guide, the glossary and the concept map quote
about it equals results/full/ana_mon_ref.json, which tools/monitor_report.py recomputes from the run file, the log and the five
bal-bias-seq runs; and the report says what it should about the run (default dispatch backend, no verdict)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import monitor_report  # noqa: E402

pytestmark = pytest.mark.unit
A = json.loads((ROOT / 'results' / 'full' / 'ana_mon_ref.json').read_text())
R = (ROOT / 'README.md').read_text(encoding='utf-8')
SEC = R[R.index('### Monitoring metrics (#23): the first monitored run'):R.index('### Implemented, not run yet')]
GUIDE = (ROOT / 'docs' / 'learn' / 'monitoring-metrics.md').read_text(encoding='utf-8')
GLOSS = (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')
F, L = A['first_row'], A['final_row']


def test_file_is_what_the_report_tool_computes():
    assert monitor_report.analyse(str(ROOT / 'results' / 'full'), str(ROOT / 'logs' / 'full')) == A


def test_run_facts_the_readme_states():
    assert A['backend'] == 'bmm' and A['monitor_ranks'] == 8 and A['monitor_nodes'] == 0 and A['nonfinite_guard'] == 'off' and A['seed'] == 0
    assert A['vs_bal_bias_seq']['config_differences'] == {} and A['vs_bal_bias_seq']['same_eval_tokens'] is True
    assert A['vs_bal_bias_seq']['throughput']['gpu'] == A['vs_bal_bias_seq']['throughput']['ref_gpu'] == 'NVIDIA H100 80GB HBM3'
    assert A['final_step'] == 915 and A['n_rows'] == 92 and A['probe_n_eval_windows'] == 4 and len(A['probe_tokens']) == 20
    assert 'backend: bmm' in SEC and '`gmm` backend was not run on a GPU' in SEC and '`mon-forced-even`' in SEC and 'has **not** been run' in SEC
    for k in ('mon_shared_ratio', 'mon_cap_demand', 'mon_shared_zero_den'):
        assert L[k] is None
    assert L['dead'] == 0.0 and F['dead'] == 0.0


def test_the_overhead_percentage_and_the_throughput_pair():
    t = A['vs_bal_bias_seq']['throughput']
    assert f"({100 * (1 - t['tok_per_s'] / t['ref_tok_per_s']):.1f}% lower)" in SEC
    assert 'not a measured overhead' in SEC
    assert f"{100 * (1 - t['tok_per_s'] / t['ref_tok_per_s']):.1f}% lower tokens per second" in GUIDE


def test_positions_against_the_five_unmonitored_seeds():
    pos = A['vs_bal_bias_seq']['position_in_five_seeds']
    inside = {k for k, v in pos.items() if v['position'] == 'inside'}
    below = {k for k, v in pos.items() if v['position'] == 'below'}
    above = {k for k, v in pos.items() if v['position'] == 'above'}
    assert inside == {'final_val', 'maxvio', 'gnorm'}
    assert below == {'entropy', 'z', 'tok_per_s'} and above == {'maxvio_max', 'aux'}
    assert '**Three training-curve keys lie outside the five-seed range: entropy and z below, maxvio_max above.**' in SEC
    assert 'Three training-curve keys lie outside the five-seed range' in GUIDE and 'Other shared curve keys' not in SEC
    assert round(pos['aux']['value'] - pos['aux']['seed_max'], 6) == 0.000004 and 'above the range by 0.000004' in SEC and 'above the range by 0.000004' in GUIDE
    assert f"{pos['tok_per_s']['value']:,.0f} against {pos['tok_per_s']['seed_min']:,.0f} to {pos['tok_per_s']['seed_max']:,.0f}" in SEC
    mv = pos['maxvio_max']
    assert f"{mv['value']:.3f} against {A['vs_bal_bias_seq']['shared_keys']['maxvio_max']['ref_last10']:.3f} ({mv['seed_min']:.3f} to {mv['seed_max']:.3f})" in SEC
    assert A['vs_bal_bias_seq']['n_evals'] == 20 and f"mon-ref` higher at {A['vs_bal_bias_seq']['n_evals_mon_ref_higher']} of 20" in SEC


def test_eval_difference_range_is_quoted():
    d = A['vs_bal_bias_seq']['eval_diff']
    assert f'ranges from {min(d):+.3f} to {max(d):+.3f}' in SEC


def test_layer_extremes_are_quoted():
    fl = A['final_layers']
    mb = fl['mv_mb_mean']
    assert mb.index(min(mb)) == 0 and mb.index(max(mb)) == 10
    assert f'from {min(mb):.3f} in layer 0 to {max(mb):.3f} in layer 10' in SEC and f'from {min(mb):.3f} (layer 0) to {max(mb):.3f} (layer 10' in GUIDE
    rm = fl['rank_maxvio']
    assert rm.index(max(rm)) == 10 and f'rank MaxVio ({max(rm):.3f}' in SEC
    load = fl['rank_load'][10]
    assert f'{max(load):,} of {sum(load):,} assignments' in SEC and f'the lightest {min(load):,}' in SEC and f'{max(load):,} of {sum(load):,} assignments' in GUIDE
    seq = fl['mv_seq_mean']
    assert seq.index(max(seq)) == 10 and f'({max(seq):.3f})' in SEC
    emax, emin = fl['en_max_med'], fl['en_min_med']
    assert emax.index(max(emax)) == 11 and emin.index(min(emin)) == 1
    assert f'layer 11 ({max(emax):.3f})' in SEC and f'smallest min/median in layer 1 ({min(emin):.3f})' in SEC
    assert round(max(fl['mv_seq_max']), 3) == round(L['mon_mv_seq_max'], 3)


def test_glossary_and_guide_numbers_equal_the_file():
    for key, fmt in (('mon_mv_mb_mean', '.3f'), ('mon_mv_seq_mean', '.3f'), ('mon_q_max', '.3f'), ('mon_q_ent', '.3f'), ('mon_q_max1_max2', '.3f'),
                     ('mon_q_rms', '.3f'), ('mon_topk_mass', '.3f'), ('mon_rank_maxvio', '.3f'), ('mon_rank_maxvio_greedy', '.3f'),
                     ('mon_fan_rank_mean', '.3f'), ('mon_en_max_med', '.3f'), ('mon_en_min_med', '.3f'), ('param_norm', '.1f'),
                     ('expert_param_norm', '.1f'), ('maxvio', '.3f')):
        for row in (F, L):
            shown = format(row[key], fmt)
            assert shown in GUIDE + GLOSS, (key, shown)
    for key, fmt in (('mon_aux', '.5f'),):
        assert format(F[key], fmt) in GLOSS and format(L[key], fmt) in GLOSS and format(F[key], fmt) in GUIDE
    pf = A['probe_final']
    for s in (f"{pf['actual']['mv_mb']:.3f}", f"{pf['uniform']['mv_mb']:.3f}", f"{pf['actual']['mv_seq_mean']:.3f}", f"{pf['uniform']['mv_seq_mean']:.3f}",
              f"{pf['floor_mb']:.3f}", f"{pf['floor_seq']:.3f}"):
        assert s in GLOSS and s in GUIDE, s
    for s in (f"{pf['actual']['q_max']:.3f}", f"{pf['uniform']['q_max']:.3f}"):
        assert s in GUIDE and s in SEC, s
    assert f"{100 * pf['flip_token_mean']:.2f}%" in GUIDE and f"{100 * A['probe_first']['flip_token_mean']:.2f}%" in GUIDE


def test_the_readme_does_not_claim_more_than_one_run():
    assert 'one run, one seed, no pass-rule verdict' in SEC
    assert 'is not known whether that is run-to-run variation or an effect' in SEC
