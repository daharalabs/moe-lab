"""Companion-page checks that need no network.

    python tools/check_site.py

1. docs/data.js equals what tools/export_site.py builds from results/full + logs/full (parsed, so whitespace is irrelevant)
2. every script / local file docs/index.html loads exists
3. docs/phase2.json and docs/phase2.js equal what tools/export_phase2.py builds from results/ (Part II numbers)
4. every relative link and image in README.md points at a file in the repo
5. docs/glossary.js equals what tools/make_glossary.py builds from docs/GLOSSARY.md
6. docs/concept_map.js equals what tools/make_concept_map.py builds from docs/CONCEPT_MAP.md
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse(path):
    t = Path(path).read_text(encoding='utf-8')
    return json.loads(t[len('window.MOELAB = '):].rstrip().rstrip(';'))


def data_is_fresh():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'data.js'
        subprocess.run([sys.executable, str(ROOT / 'tools' / 'export_site.py'), 'full', '--out', str(out)],
                       check=True, capture_output=True, cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT)})
        return parse(out) == parse(ROOT / 'docs' / 'data.js')


def missing_local_files():
    bad = []
    html = (ROOT / 'docs' / 'index.html').read_text(encoding='utf-8')
    for ref in re.findall(r'(?:src|href)="([^"#?]+)"', html):
        if not re.match(r'(https?:)?//|mailto:|data:', ref) and not (ROOT / 'docs' / ref).exists():
            bad.append(f'docs/index.html -> {ref}')
    md = (ROOT / 'README.md').read_text(encoding='utf-8')
    refs = re.findall(r'\]\(([^)\s#]+)', md) + re.findall(r'<img[^>]*src="([^"]+)"', md)
    for ref in refs:
        if not re.match(r'(https?:)?//|mailto:', ref) and not (ROOT / ref).exists():
            bad.append(f'README.md -> {ref}')
    return bad


if __name__ == '__main__':
    problems = missing_local_files()
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'export_phase2.py'), '--check'], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, 'PYTHONPATH': str(ROOT)})
    if r.returncode:
        problems.append('docs/phase2.json / docs/phase2.js are stale: run `python tools/export_phase2.py`')
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'make_glossary.py'), '--check'], capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        problems.append('docs/glossary.js is stale: run `python tools/make_glossary.py`')
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'make_concept_map.py'), '--check'], capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        problems.append('docs/concept_map.js is stale: run `python tools/make_concept_map.py`')
    if not data_is_fresh():
        problems.append('docs/data.js is stale: run `python tools/export_site.py`')
    print('\n'.join(problems) or 'site ok')
    sys.exit(1 if problems else 0)
