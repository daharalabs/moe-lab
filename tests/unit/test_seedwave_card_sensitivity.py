"""The H200 offset sensitivity of the shared-expert seed-wave comparisons: the committed file is what the tool computes from the run files, the
tool applies the pre-registered rule unchanged, and the README, the pre-registration addendum and SUMMARY_v2.md quote it."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip('scipy')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import seedwave_card_sensitivity as C  # noqa: E402
import seedwave_report as W  # noqa: E402

pytestmark = pytest.mark.unit
FILE = json.loads((ROOT / 'results' / 'seedwave' / 'card_sensitivity_v2.json').read_text())
README = (ROOT / 'README.md').read_text(encoding='utf-8')


def test_file_is_what_the_tool_computes():
    assert C.analyse(str(ROOT / 'results' / 'full')) == FILE


def test_zero_offset_equals_the_published_comparison_and_rs25_is_all_h100():
    now = {c['arm']: c for c in W.analyse(str(ROOT / 'results' / 'full'))['comparisons']}
    for arm in C.ARMS:
        r0 = next(r for r in FILE['arms'][arm]['rows'] if r['offset'] == 0.0)
        assert (r0['mean_delta'], r0['ci_lo'], r0['ci_hi'], r0['verdict']) == (now[arm]['mean_delta'], now[arm]['ci_lo'], now[arm]['ci_hi'], now[arm]['verdict'])
    assert FILE['arms']['shared-rs1']['h200_seeds'] == [2, 3, 4] and FILE['arms']['shared-rs1']['h200_baseline_seeds'] == []
    assert FILE['arms']['shared-rs2.5']['h200_seeds'] == []
    for r in FILE['arms']['shared-rs2.5']['rows']:
        assert (r['mean_delta'], r['verdict']) == (now['shared-rs2.5']['mean_delta'], 'inconclusive')


def test_plus_001_moves_shared_rs1_to_an_effect_by_a_hair():
    r = next(r for r in FILE['arms']['shared-rs1']['rows'] if r['offset'] == 0.01)
    assert round(r['ci_lo'], 3) == -0.079 and -0.0005 < r['ci_hi'] < 0 and r['verdict'] == 'effect'
    assert [x['verdict'] for x in FILE['arms']['shared-rs1']['rows']] == ['inconclusive'] * 3 + ['effect'] * 2


def test_the_documents_state_the_sensitivity_and_the_card_caveat():
    texts = [README, (ROOT / 'docs' / 'PREREGISTRATION_seedwave.md').read_text(encoding='utf-8'), (ROOT / 'results' / 'seedwave' / 'SUMMARY_v2.md').read_text(encoding='utf-8')]
    for t in texts:
        assert 'No same-seed run exists on both cards, so a small card effect on loss is not excluded.' in t
        assert 'An H200 offset of about +0.01 would move the `shared-rs1` interval to [-0.079, -0.000]' in t
        assert 'does not depend on the card' not in t
    for r in FILE['arms']['shared-rs1']['rows']:
        row = f"| {r['offset']:+.2f} | {r['mean_delta']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['verdict']} |"
        assert row in README and row in texts[2]
    assert 'Loss is unaffected' not in README and '10 runs landed on an H200' in README and 'and `shared-rs1` seeds 2 to 4' in README


def test_addendum_says_second_pass_and_launch_order():
    add = (ROOT / 'docs' / 'PREREGISTRATION_seedwave.md').read_text(encoding='utf-8').split('## Addendum 2')[1]
    assert 'second analysis pass' in add and 'It was applied once' not in add
    assert 'launched after the budget-guard stop, once credit was available' in add and 'next arms in the pre-registered Tier A priority order' in add
