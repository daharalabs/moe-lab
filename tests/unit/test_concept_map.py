"""docs/CONCEPT_MAP.md cannot drift: every term and metric is a glossary entry, every cited arm, wave, file and README heading
exists, every issue or pull request number is one the repository knows, every *tested* value is recomputed from its results file,
every arm of a row that says *not run yet* has no result file, and docs/concept_map.js is what the Markdown builds."""
import glob
import importlib.util
import json
import re
from pathlib import Path

import pytest

from moelab import arms, experiments

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'docs' / 'CONCEPT_MAP.md'
HEAD = ['Term', 'What it is', 'Metrics used to judge it', 'Where in moe-lab', 'Status', 'Why / how']
KIND_START = ('tested', 'implemented, not run yet', 'not done')


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MG = _load('make_glossary')
MC = _load('make_concept_map')
TEXT = SRC.read_text(encoding='utf-8')
GLOSS = {e['id']: e for e in MG.parse((ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8'))['entries']}
DATA = MC.parse(TEXT)
ROWS = DATA['rows']
RUNS = set(experiments.all_runs())
WAVES = set(arms.waves())
RESULTS = {Path(f).stem[4:] for f in glob.glob(str(ROOT / 'results' / 'full' / 'run_*.json'))}
README = (ROOT / 'README.md').read_text(encoding='utf-8')
HEADINGS = {re.sub(r'\s+', ' ', m.group(1)).strip() for m in re.finditer(r'^#{1,6} (.+)$', README, re.M)}
P2 = json.loads((ROOT / 'docs' / 'phase2.json').read_text(encoding='utf-8'))
TRIPLE = re.compile(r'`([^`]+\.json)` `([^`]+)` = (-?[\d.]+)')


def spans(cell):
    return re.findall(r'`([^`]+)`', cell)


def dig(obj, key):
    for part in key.split('.'):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


# ------------------------------------------------------------------ shape
def test_table_shape_and_size():
    assert MC.HEAD == HEAD and DATA['head'] == HEAD
    assert len(ROWS) >= 40
    terms = [r['term']['anchor'] for r in ROWS]
    assert len(set(terms)) == len(terms), 'a term appears twice'
    for r in ROWS:
        assert all([r['what'], r['metrics'], r['where'], r['status'], r['why']]), r['term']


def test_every_named_technique_has_a_row():
    anchors = {r['term']['anchor'] for r in ROWS}
    must = ['auxiliary-loss-switch', 'aux-loss-free-bias-balancing', 'quantile-balancing-lagged-vs-oracle', 'sinkhorn-routing', 'hash-routing',
            'group-limited-routing-and-gpus-per-token', 'shared-expert', 'dense-first-layers', 'fine-grained-experts', 'copy-upcycling',
            'slice-upcycling', 'partition-upcycling', 'drop-upcycling', 'shared-upcycling', 'muon', 'expert-parallelism-ep', 'expert-placement',
            'expert-pruning-reap-style-score-frequency-random', 'deletion-tuning', 'expert-quantisation-int8-int4-mxfp4', 'expert-choice-routing',
            'remoe-relu-routing', 'soft-moe', 'mixture-of-depths-mod', 'stablemoe-router-freeze', 'multi-token-prediction-mtp',
            'router-soft-cap', 'router-input-and-logit-normalisation', 'raw-vs-renormalised-gates', 'router-precision-and-flip-rate']
    assert [a for a in must if a not in anchors] == []


# ------------------------------------------------------------------ glossary
def test_terms_and_metrics_are_glossary_entries():
    for r in ROWS:
        assert r['term']['anchor'] in GLOSS, r['term']
        assert GLOSS[r['term']['anchor']]['term'] == r['term']['label'], (r['term'], GLOSS[r['term']['anchor']]['term'])
        for m in r['metrics']:
            assert m['anchor'] in GLOSS, (r['term']['label'], m)
            assert GLOSS[m['anchor']]['term'].startswith(m['label'].split(' (')[0]) or m['label'] in GLOSS[m['anchor']]['term'] \
                or m['label'].split(' (')[0] in GLOSS[m['anchor']]['term'], (m, GLOSS[m['anchor']]['term'])


def test_every_term_appears_in_the_glossary_page_data():
    js = (ROOT / 'docs' / 'glossary.js').read_text(encoding='utf-8')
    obj = json.loads(js[len('window.MOELAB_GLOSSARY = '):].rstrip().rstrip(';'))
    ids = {e['id'] for e in obj['entries']}
    for r in ROWS:
        assert r['term']['anchor'] in ids and all(m['anchor'] in ids for m in r['metrics'])


# ------------------------------------------------------------------ where
def test_cited_arms_waves_files_and_readme_headings_exist():
    for r in ROWS:
        where = r['where']
        for tok in spans(where):
            if '/' in tok or tok.endswith(('.py', '.md', '.json', '.jsonl')):
                assert glob.glob(str(ROOT / tok)), f"{r['term']['label']}: missing path {tok}"
            else:
                assert tok in RUNS or tok in WAVES, f"{r['term']['label']}: unknown arm or wave {tok}"
        for h in re.findall(r'README "([^"]+)"', where):
            assert h in HEADINGS, f"{r['term']['label']}: README has no heading {h!r}"
        assert spans(where) or re.search(r'README|#\d+', where), r['term']['label']


def test_issue_and_pr_numbers_are_known():
    top = 0
    for f in ('README.md', 'CHANGELOG.md', 'docs/GLOSSARY.md', 'docs/learn/monitoring-metrics.md'):
        top = max([top] + [int(n) for n in re.findall(r'#(\d+)\b', (ROOT / f).read_text(encoding='utf-8'))])
    cited = [int(n) for n in re.findall(r'(?<![\w&/])#(\d+)\b', TEXT)]
    assert cited and all(1 <= n <= top for n in cited), (max(cited), top)
    assert not re.findall(r'(?:issue|PR|pull)\s+\d+\b', TEXT)               # always written as #N


# ------------------------------------------------------------------ status
def test_status_is_one_of_three_kinds_and_is_checkable():
    for r in ROWS:
        label = r['term']['label']
        st = r['status']
        assert st.startswith(KIND_START), (label, st)
        if r['kind'] == 'tested':
            assert TRIPLE.search(st), f'{label}: a tested row cites a results file, a key and a value'
        if r['kind'] == 'not done' or 'not done' in st:
            assert re.search(r'#\d+', st), f'{label}: not done cites the issue'
        if r['kind'] == 'implemented':
            assert not TRIPLE.search(st), f'{label}: an implemented-not-run row states no result'


def test_tested_values_match_their_results_files():
    n = 0
    for r in ROWS:
        for path, key, shown in TRIPLE.findall(r['status']):
            actual = dig(json.loads((ROOT / path).read_text(encoding='utf-8')), key)
            decimals = len(shown.split('.')[1]) if '.' in shown else 0
            assert format(actual, f'.{decimals}f') == shown, f"{r['term']['label']}: {path} {key} is {actual}, the map says {shown}"
            n += 1
    assert n >= 30


def test_verdict_words_match_the_scoreboard():
    board = {}
    for row in P2['scoreboard']:
        board.setdefault(row['issue'], set()).add(row['verdict'])
    for r in ROWS:
        words = set(re.findall(r'\b(wins|loses|inconclusive)\b', r['status']))
        issues = {f'#{n}' for n in re.findall(r'(?<![\w&/])#(\d+)\b', r['where'])} & set(board)
        if words and issues:
            assert words <= set().union(*(board[i] for i in issues)), (r['term']['label'], words, issues)


def test_not_run_rows_have_no_result_file():
    for r in ROWS:
        if r['kind'] != 'implemented':
            continue
        for tok in spans(r['where']):
            if tok in RUNS:
                assert tok not in RESULTS, f"{r['term']['label']}: {tok} now has a result: change the status to tested and cite it"
            if tok in WAVES:
                assert not {a for a in arms.waves()[tok]} & RESULTS, f"{r['term']['label']}: wave {tok} has results"


# ------------------------------------------------------------------ links and freshness
def test_page_data_is_fresh_and_parses_back():
    assert MC.build() == (ROOT / 'docs' / 'concept_map.js').read_text(encoding='utf-8'), 'run `python tools/make_concept_map.py`'
    js = (ROOT / 'docs' / 'concept_map.js').read_text(encoding='utf-8')
    obj = json.loads(js[len('window.MOELAB_CONCEPTS = '):].rstrip().rstrip(';'))
    assert len(obj['rows']) == len(ROWS) and obj['head'] == HEAD


def test_linked_from_readme_glossary_and_page():
    assert 'docs/CONCEPT_MAP.md' in README
    assert 'CONCEPT_MAP.md' in (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')
    html = (ROOT / 'docs' / 'index.html').read_text(encoding='utf-8')
    assert 'id="conceptmap"' in html and 'concept_map.js' in html and 'concept-map-page.js' in html
    assert (ROOT / 'docs' / 'concept-map-page.js').exists()


def test_no_private_words_or_math_dollars():
    assert not re.search(r'\b(ERA|TSAI)\b', TEXT) and '/Users/' not in TEXT
    prose = re.sub(r'\$`[^`]+`\$', '', TEXT)
    assert not re.search(r'(?<!\\)\$(?=\d)', prose), 'unescaped currency dollar'


def test_github_blocks_are_fresh_and_cover_every_row():
    """GitHub squeezes the six-column table, so CONCEPT_MAP.md also carries one block per term, written from the table."""
    assert MC.build_md(TEXT) == TEXT, 'run `python tools/make_concept_map.py`'
    body = TEXT[TEXT.index(MC.BEGIN):TEXT.index(MC.END)]
    heads = re.findall(r'^### (.+)$', body, re.M)
    assert heads == [r['term']['label'] for r in ROWS]
    for r, block in zip(ROWS, body.split('\n### ')[1:]):
        for field in ('what', 'where', 'status', 'why'):
            assert r[field].rstrip('.') in block, (r['term']['label'], field)
        assert all(f"[{m['label']}](GLOSSARY.md#{m['anchor']})" in block for m in r['metrics'])
    assert '| Term |' not in body, 'the table must stay outside the generated blocks'
