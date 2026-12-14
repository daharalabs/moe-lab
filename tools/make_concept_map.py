"""Build docs/concept_map.js (the data behind the companion page's Concept map section) from docs/CONCEPT_MAP.md, and the
per-term blocks that GitHub shows in that same file.

    python tools/make_concept_map.py            write docs/concept_map.js and refresh the blocks in docs/CONCEPT_MAP.md
    python tools/make_concept_map.py --check    exit 1 if either is stale

docs/CONCEPT_MAP.md is the source of truth: one table whose columns are fixed (tests/unit/test_concept_map.py checks the
table, every glossary link, every cited arm, file, README heading and issue number, and every cited result value).  The Term
and Metrics cells are [label](GLOSSARY.md#anchor) links; the page script (docs/concept-map-page.js) renders the other cells'
inline Markdown (`code`, **bold**) itself, so that text is stored as written.

GitHub squeezes a six-column table of long cells to columns about 100 px wide, so the file also carries the same rows as one
block per term (a heading, then "Judged by", "Where", "Status" and "Why / how" lines).  The blocks sit between the two marker
comments below and are written by this script from the table; do not edit them by hand.  The table stays, in a collapsed
section, as the source of truth.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'docs' / 'CONCEPT_MAP.md'
OUT = ROOT / 'docs' / 'concept_map.js'
HEAD = ['Term', 'What it is', 'Metrics used to judge it', 'Where in moe-lab', 'Status', 'Why / how']
KINDS = (('tested', 'tested'), ('implemented, not run yet', 'implemented'), ('not done', 'not done'))


def cells(row):
    return [c.strip() for c in row.strip().strip('|').split('|')]


def link(cell):
    m = re.fullmatch(r'\[(.+?)\]\(GLOSSARY\.md#([\w-]+)\)', cell.strip())
    if not m:
        raise ValueError(f'expected a [label](GLOSSARY.md#anchor) cell, got {cell!r}')
    return {'label': m.group(1), 'anchor': m.group(2)}


def kind(status):
    for prefix, name in KINDS:
        if status.startswith(prefix):
            return name
    raise ValueError(f'status must start with one of {[k[0] for k in KINDS]}, got {status!r}')


def parse(md):
    lines = md.splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith('| Term |'))
    if cells(lines[i]) != HEAD:
        raise ValueError(f'table header is {cells(lines[i])}, expected {HEAD}')
    rows = []
    for l in lines[i + 2:]:
        if not l.startswith('|'):
            break
        term, what, metrics, where, status, why = cells(l)
        rows.append({'term': link(term), 'what': what, 'metrics': [link(m) for m in metrics.split('; ')],
                     'where': where, 'kind': kind(status), 'status': status, 'why': why})
    return {'head': HEAD, 'rows': rows}


def render(data):
    return 'window.MOELAB_CONCEPTS = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n'


BEGIN, END = '<!-- concept-blocks:begin (written by tools/make_concept_map.py) -->', '<!-- concept-blocks:end -->'


def blocks(data):
    out = []
    for r in data['rows']:
        t = r['term']
        judged = '; '.join(f"[{m['label']}](GLOSSARY.md#{m['anchor']})" for m in r['metrics'])
        out.append(f"### {t['label']}\n\n{r['what'].rstrip('.')}. [Glossary entry](GLOSSARY.md#{t['anchor']})\n\n"
                   f"- **Judged by:** {judged}\n- **Where:** {r['where']}\n- **Status:** {r['status']}\n- **Why / how:** {r['why']}\n")
    return '\n'.join(out)


def build_md(md):
    """`md` with the block section rewritten from its table."""
    i, j = md.index(BEGIN), md.index(END)
    return md[:i] + BEGIN + '\n\n' + blocks(parse(md)) + '\n' + md[j:]


def build():
    return render(parse(SRC.read_text(encoding='utf-8')))


def main(argv):
    text = build()
    src = SRC.read_text(encoding='utf-8')
    new_src = build_md(src)
    if '--check' in argv:
        ok = OUT.exists() and OUT.read_text(encoding='utf-8') == text and new_src == src
        print('concept_map.js and the blocks in CONCEPT_MAP.md ok' if ok else 'docs/concept_map.js or the blocks in docs/CONCEPT_MAP.md are stale: run `python tools/make_concept_map.py`')
        return 0 if ok else 1
    SRC.write_text(new_src, encoding='utf-8')
    OUT.write_text(text, encoding='utf-8')
    print(f'wrote {OUT.relative_to(ROOT)} ({len(text) // 1024} KiB)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
