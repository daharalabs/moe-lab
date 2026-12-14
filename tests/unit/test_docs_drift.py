"""Drift checks for the claims of the "Implemented, not run yet" docs: cost ranges against the cost guard, the capacity-factor window
against the results file, and the pull-request numbers the page data cites."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'skills' / 'moe-lab' / 'scripts'))
sys.path.insert(0, str(ROOT))

import _lib  # noqa: E402

pytestmark = pytest.mark.unit
README = (ROOT / 'README.md').read_text(encoding='utf-8')
MAP = (ROOT / 'docs' / 'CONCEPT_MAP.md').read_text(encoding='utf-8')
GLOSS = (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')
SEC = README[README.index('### Implemented, not run yet (needs GPU time)'):]
SEC = SEC[:SEC.index('\n### ', 5)]
USD = r'(?:\\\$|USD )(\d+(?:\.\d+)?)(?: to (?:\\\$)?(\d+(?:\.\d+)?))?'


def guard(*waves):
    return sum(_lib.estimate(_lib.waves()[w])[0] for w in waves)


def table_cost_pairs():
    pairs = {}
    for line in SEC.splitlines():
        if line.startswith('| ') and '--names' in line:
            cost = [c.strip() for c in line.strip('|').split('|')][4]
            m = re.search(USD, cost)
            pairs[line.split('|')[1].strip()[:30]] = (float(m.group(1)), float(m.group(2) or m.group(1)))
    return pairs


def test_cost_guard_figures_quoted_in_the_readme_equal_the_registry():
    assert f'cost guard\'s \\${guard("router-numerics"):.2f}' in SEC
    assert f'cost guard says \\${guard("mod", "mod-refs"):.2f}' in SEC


def test_every_estimate_range_covers_the_cost_guard_and_the_mean_run_cost():
    ranges = table_cost_pairs()
    assert len(ranges) == 5                                                   # expert choice and ReMoE left the table when their runs finished
    guards = {'Router numerics': guard('router-numerics'), 'Mixture-of-Depths': guard('mod', 'mod-refs')}
    for name, g in guards.items():
        lo, hi = next(v for k, v in ranges.items() if k.startswith(name))
        assert g <= 1.3 * hi, (name, lo, hi, g)                       # the guard carries a 1.3 margin: it may sit above the range, never far above
        if name == 'Mixture-of-Depths':
            assert g < lo and 'ignores the capacity' in SEC          # the one case where it under-estimates, and the README says why
        else:
            assert lo <= g, (name, lo, g)
    lo, hi = next(v for k, v in ranges.items() if k.startswith('The same, full'))
    assert (lo, hi) == (8.4, 9.9)


def test_costs_in_the_map_and_glossary_use_the_readme_ranges():
    known = set(table_cost_pairs().values()) | {(5.4, 6.3), (0.35, 0.35)}          # the MTP wave and one monitored run, from the PR bodies
    for text in (MAP, GLOSS):
        for line in text.splitlines():
            if 'not run yet' not in line:
                continue
            for m in re.finditer(USD, line):
                pair = (float(m.group(1)), float(m.group(2) or m.group(1)))
                assert pair in known or pair[0] == pair[1] and any(pair[0] in p for p in known), (pair, line[:80])


def test_capacity_window_and_sentence_match_the_results_file():
    run = json.loads((ROOT / 'results' / 'full' / 'run_bal-cf1.json').read_text())['curve']
    run125 = json.loads((ROOT / 'results' / 'full' / 'run_bal-cf125.json').read_text())['curve']
    n = len(run['dropped'])
    assert n == 92 and round(0.1 * n) == 9                                          # the last 10% of training is the last 9 of 92 logs
    sec = README[README.index('**Capacity (GShard'):]
    sec = sec[:sec.index('\n\n')]
    assert 'the last 9 of 92 logged values' in sec and 'last 10% of training' in sec
    assert f'dropped {100 * np.mean(run["dropped"][-9:]):.1f}%' in sec and f'dropped {100 * np.mean(run125["dropped"][-9:]):.1f}%' in sec
    assert f'reads {100 * run["dropped"][-1]:.1f}% and {100 * run125["dropped"][-1]:.1f}%' in sec
    assert f'{100 * np.mean(run["dropped"][-20:]):.1f}% and {100 * np.mean(run125["dropped"][-20:]):.1f}%' in sec
    row = next(line for line in README.splitlines() if line.startswith('| capacity factor 1.0 |'))
    assert f'{np.mean(run["maxvio"][-9:]):.2f}' in row and f'{100 * np.mean(run["dropped"][-9:]):.1f}%' in row
    dead = np.mean(json.loads((ROOT / 'results' / 'full' / 'run_bal-none.json').read_text())['curve']['dead'][-9:])
    assert round(dead) == 246 and 'mean of the last 9 logged values' in README


def test_pull_request_numbers_cited_by_the_page_data_are_cited_in_the_readme():
    js = (ROOT / 'docs' / 'learn.js').read_text(encoding='utf-8')
    cited = {int(n) for pr in re.findall(r'"pr": "([^"]*)"', js) for n in re.findall(r'PR #(\d+)', pr)}
    assert {77, 81, 82, 83} <= cited                                           # 79 and 80 (expert choice, ReMoE) now have results: cited as 'Part II'
    for n in cited:
        assert f'/pull/{n})' in README, f'PR #{n} is cited in docs/learn.js but has no link in the README'
    for item in re.findall(r'\{\s*"id": "([\w\-]+)".*?"status": "(\w+)",\s*"pr": "([^"]*)"', js, re.S):
        if item[1] == 'implemented':
            assert item[2].startswith('PR #') and f'/pull/{item[2][4:]})' in SEC, item
