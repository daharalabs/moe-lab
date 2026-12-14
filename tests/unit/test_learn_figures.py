"""The technique-guide figures (docs/learn/figures): fresh, in both themes, valid, and with text that cannot overflow.

For every committed SVG: it parses, has a title and a description, a viewBox of the generator's size, no label below 12 units
(about 6.5 px on a 360 px phone), every label inside the viewBox, no two labels overlapping, and a dark twin with the same text.
The text-width estimate is deliberately wide (``make_learn_figures.WIDTH_FACTOR``), and the generator itself refuses to draw a string
that leaves its box, so these checks are a second, independent pass over what is committed.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

import make_learn_figures as MF  # noqa: E402

pytestmark = pytest.mark.unit
OUT = ROOT / 'docs' / 'learn' / 'figures'
NS = '{http://www.w3.org/2000/svg}'
FAMILY = {MF.SERIF: 'serif', MF.SANS: 'sans', MF.MONO: 'mono'}


def texts(path):
    root = ET.parse(path).getroot()
    out = []
    for el in root.iter(NS + 'text'):
        size = float(el.get('font-size'))
        fam = FAMILY[el.get('font-family')]
        w = MF.est(el.text or '', size, fam, el.get('font-weight'))
        x, y, anchor = float(el.get('x')), float(el.get('y')), el.get('text-anchor', 'start')
        x0 = x if anchor == 'start' else x - w / 2 if anchor == 'middle' else x - w
        out.append((el.text or '', size, x0, x0 + w, y - size * 0.8, y + size * 0.25))
    return root, out


def test_every_figure_has_both_themes_and_is_fresh():
    for name in MF.FIGURES:
        for theme in ('light', 'dark'):
            assert (OUT / f'{name}-{theme}.svg').exists(), f'{name}-{theme}'
    assert sorted(p.name for p in OUT.glob('*.svg')) == sorted(f'{n}-{t}.svg' for n in MF.FIGURES for t in ('light', 'dark')), 'stray figure files'
    assert MF.main(['--check']) == 0, 'figures are stale: run python tools/make_learn_figures.py'


def test_figures_are_valid_accessible_and_inside_their_viewbox():
    for name, (W, H, _fn, title, desc) in MF.FIGURES.items():
        for theme in ('light', 'dark'):
            path = OUT / f'{name}-{theme}.svg'
            root, ts = texts(path)
            assert root.get('viewBox') == f'0 0 {W} {H}' and root.get('role') == 'img', path.name
            assert root.find(NS + 'title').text == title and len(root.find(NS + 'desc').text) > 60, path.name
            assert ts, path.name
            for s, size, x0, x1, y0, y1 in ts:
                assert size >= MF.MIN_FONT, (path.name, s)
                assert x0 >= 1.9 and x1 <= W - 1.9, (path.name, s, round(x0), round(x1), W)
                assert y0 >= 0 and y1 <= H, (path.name, s)
            assert W <= 700 and min(s[1] for s in ts) * 360 / W >= 6.0, f'{path.name}: text would be unreadable at 360 px'


def test_no_two_labels_overlap():
    for name in MF.FIGURES:
        _, ts = texts(OUT / f'{name}-light.svg')
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                dx = min(a[3], b[3]) - max(a[2], b[2])
                dy = min(a[5], b[5]) - max(a[4], b[4])
                assert not (dx > 1 and dy > 1), f'{name}: {a[0]!r} overlaps {b[0]!r}'


def test_dark_twin_has_the_same_text_and_a_dark_background():
    for name in MF.FIGURES:
        light = [t[0] for t in texts(OUT / f'{name}-light.svg')[1]]
        dark = [t[0] for t in texts(OUT / f'{name}-dark.svg')[1]]
        assert light == dark, name
        assert f'fill="{MF.PAL["dark"]["bg"]}"' in (OUT / f'{name}-dark.svg').read_text(encoding='utf-8')
        assert f'fill="{MF.PAL["light"]["bg"]}"' in (OUT / f'{name}-light.svg').read_text(encoding='utf-8')


def test_every_figure_is_used_by_a_page_and_every_page_figure_exists():
    used = set()
    for page in (ROOT / 'docs' / 'learn').glob('*.md'):
        used |= set(re.findall(r'figures/([\w\-]+)-(?:light|dark)\.svg', page.read_text(encoding='utf-8')))
    assert used == set(MF.FIGURES), (sorted(set(MF.FIGURES) - used), sorted(used - set(MF.FIGURES)))


def test_the_generator_refuses_text_that_overflows():
    g = MF.Fig('t', 200, 100, 't', 'd', 'light')
    before = len(MF.ERRORS)
    g.text(10, 50, 'x' * 60, 14, box=(10, 190))
    assert len(MF.ERRORS) == before + 1
    del MF.ERRORS[before:]
    with pytest.raises(ValueError):
        g.text(10, 50, 'tiny', 8)
