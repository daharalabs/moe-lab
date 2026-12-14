"""Figures of the technique guide (docs/learn/figures/*-light.svg and *-dark.svg).

    python tools/make_learn_figures.py          # rewrite every figure
    python tools/make_learn_figures.py --check  # fail if a committed figure differs from what this script writes

Same editorial style as docs/art (warm paper, ink, one red accent, a muted teal for data), plain SVG with a system serif and
sans stack (GitHub renders <img>/<picture> only: no web fonts, no CSS), one light and one dark file per figure, picked with
<picture>.  Every number in a figure comes from ``tools/learn_examples.py`` (the same code the pages and tests use).

Text cannot overflow: ``Fig.text`` estimates the width of every string with a deliberately wide per-character factor and refuses
to draw one that leaves its box; ``tests/unit/test_learn_figures.py`` re-checks every committed file (inside the viewBox, no
two labels overlapping, no label smaller than 12 units, which is about 7 px at a 360 px phone width).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import learn_examples as X  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'learn' / 'figures'
SERIF = "Georgia,'Iowan Old Style','Palatino Linotype',Palatino,'Times New Roman',serif"
SANS = "'Helvetica Neue',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace"
FAM = {'serif': SERIF, 'sans': SANS, 'mono': MONO}
WIDTH_FACTOR = {'serif': 0.52, 'sans': 0.54, 'mono': 0.62}      # average glyph width in em; wide on purpose
MIN_FONT = 12.0
ERRORS: list = []
PAL = {
    'light': dict(bg='#f5f0e6', panel='#faf6ee', ink='#1c1a16', ink2='#4a453a', mute='#6a6354', rule='#cfc6b3', acc='#a8321f',
                  data='#2d5f66', good='#2d6a4f', wash='#ebe4d3', datawash='#d9e6e3', accwash='#f1d9d3'),
    'dark': dict(bg='#151310', panel='#1c1a16', ink='#ece6d8', ink2='#c5bdab', mute='#a39b86', rule='#4a453a', acc='#e8836b',
                 data='#86b5b5', good='#7fc4a0', wash='#25221c', datawash='#21302f', accwash='#3b2620'),
}


def est(s, size, font='sans', weight=None):
    """Conservative width of a string in SVG units."""
    return len(s) * size * WIDTH_FACTOR[font] * (1.08 if weight in ('bold', '600', '700') else 1.0)


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


class Fig:
    def __init__(self, name, W, H, title, desc, theme):
        self.name, self.W, self.H, self.title, self.desc, self.c, self.theme = name, W, H, title, desc, PAL[theme], theme
        self.parts = []

    # -- primitives
    def col(self, k):
        return self.c.get(k, k)

    def rect(self, x, y, w, h, fill='panel', stroke='rule', sw=1, rx=3, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        s = f' stroke="{self.col(stroke)}" stroke-width="{sw}"{d}' if stroke else ''
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" fill="{self.col(fill)}"{s}/>')

    def line(self, x1, y1, x2, y2, stroke='rule', sw=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{self.col(stroke)}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, stroke='ink2', sw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{self.col(stroke)}" stroke-width="{sw}"{d} '
                          f'marker-end="url(#ah)"/>')

    def path(self, d, stroke='ink2', sw=1.6, fill='none', dash=None, arrow=False):
        da = f' stroke-dasharray="{dash}"' if dash else ''
        m = ' marker-end="url(#ah)"' if arrow else ''
        self.parts.append(f'<path d="{d}" fill="{self.col(fill) if fill != "none" else "none"}" stroke="{self.col(stroke)}" '
                          f'stroke-width="{sw}"{da}{m}/>')

    def circle(self, cx, cy, r, fill='acc', stroke=None):
        s = f' stroke="{self.col(stroke)}"' if stroke else ''
        self.parts.append(f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{self.col(fill)}"{s}/>')

    def text(self, x, y, s, size=14, fill='ink', anchor='start', font='sans', weight=None, italic=False, box=None):
        """Draw ``s`` at (x, y) (baseline).  ``box`` = (x0, x1): the string must fit inside it, else ValueError."""
        if size < MIN_FONT:
            raise ValueError(f'{self.name}: font {size} below {MIN_FONT}: {s!r}')
        w = est(s, size, font, weight)
        x0 = x if anchor == 'start' else x - w / 2 if anchor == 'middle' else x - w
        lo, hi = box if box else (2, self.W - 2)
        if x0 < lo - 0.01 or x0 + w > hi + 0.01:
            ERRORS.append(f'{self.name} ({self.theme}): {s!r} needs {w:.0f} units from {x0:.0f}, box is {lo:.0f} to {hi:.0f}')
        a = f' text-anchor="{anchor}"' if anchor != 'start' else ''
        wt = f' font-weight="{weight}"' if weight else ''
        it = ' font-style="italic"' if italic else ''
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-family="{FAM[font]}" font-size="{size:g}"{wt}{it}{a} '
                          f'fill="{self.col(fill)}">{esc(s)}</text>')

    def num(self, cx, cy, n, r=11):
        """A numbered step marker."""
        self.circle(cx, cy, r, 'acc')
        self.parts.append(f'<text x="{cx:g}" y="{cy + 4.5:g}" font-family="{SANS}" font-size="13" font-weight="700" text-anchor="middle" '
                          f'fill="{self.col("bg")}">{n}</text>')

    def svg(self):
        c = self.c
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.W} {self.H}" role="img" aria-labelledby="t d">'
                f'<title id="t">{esc(self.title)}</title><desc id="d">{esc(self.desc)}</desc>'
                f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                f'<path d="M0 0L10 5L0 10z" fill="{c["ink2"]}"/></marker></defs>'
                f'<rect width="{self.W}" height="{self.H}" fill="{c["bg"]}"/>')
        return head + '\n' + '\n'.join(self.parts) + '\n</svg>\n'


def heading(g, text, sub=None):
    g.text(20, 28, text, size=18, font='serif', weight='600', box=(20, g.W - 20))
    g.line(20, 38, g.W - 20, 38, 'ink', 1)
    if sub:
        g.text(20, 58, sub, size=13, fill='mute', italic=True, font='serif', box=(20, g.W - 20))


def sg(x):
    """A signed number with a real minus sign, three decimals."""
    return f'{float(x):.3f}'.replace('-', '−')


def vec(v):
    return '[' + ', '.join(sg(a) for a in v) + ']'


# ------------------------------------------------------------------ 1. the dense SwiGLU FFN and its shapes
def dense_ffn_shapes(g):
    d = X.dims()
    W = g.W
    heading(g, 'One dense SwiGLU feed-forward network', f'the 12-layer x {d["width"]} model: {d["width"]} → {d["d_ff"]:,} → {d["width"]}')
    y0 = 96
    g.rect(20, y0, 64, 112, 'wash', 'rule')
    g.text(52, y0 + 48, 'x', 20, font='serif', anchor='middle', italic=True)
    g.text(52, y0 + 72, str(d['width']), 14, 'mute', 'middle')
    for i, (lab, sh) in enumerate((('gate', d['gate_up']), ('up', d['gate_up']))):
        yy = y0 + i * 62
        g.rect(112, yy, 140, 50, 'datawash', 'data')
        g.text(182, yy + 21, f'{i + 1}  {lab} matrix', 14, 'ink', 'middle', box=(114, 250))
        g.text(182, yy + 40, f'{d["d_ff"]:,} × {d["width"]}', 14, 'mute', 'middle', box=(114, 250))
    g.arrow(84, y0 + 56, 112, y0 + 25)
    g.arrow(84, y0 + 56, 112, y0 + 87)
    g.rect(284, y0, 130, 112, 'accwash', 'acc')
    g.text(349, y0 + 38, '3  silu(gate)', 14, 'ink', 'middle', box=(286, 412))
    g.text(349, y0 + 60, '⊙ up', 15, 'ink', 'middle', box=(286, 412))
    g.text(349, y0 + 86, f'{d["d_ff"]:,} numbers', 14, 'mute', 'middle', box=(286, 412))
    g.arrow(252, y0 + 25, 284, y0 + 45)
    g.arrow(252, y0 + 87, 284, y0 + 68)
    g.rect(446, y0 + 6, 108, 100, 'datawash', 'data')
    g.text(500, y0 + 44, '4  down', 14, 'ink', 'middle', box=(448, 552))
    g.text(500, y0 + 68, f'{d["width"]} × {d["d_ff"]:,}', 14, 'mute', 'middle', box=(448, 552))
    g.arrow(414, y0 + 56, 446, y0 + 56)
    g.rect(586, y0, 34, 112, 'wash', 'rule')
    g.text(603, y0 + 48, 'y', 20, font='serif', anchor='middle', italic=True)
    g.text(603, y0 + 72, str(d['width']), 14, 'mute', 'middle', box=(584, 622))
    g.arrow(554, y0 + 56, 586, y0 + 56)
    g.text(20, 252, f'Weights: 3 × {d["width"]} × {d["d_ff"]:,} = {d["ffn_params"]:,} per layer,', 14, 'ink', box=(20, W - 20))
    g.text(20, 274, f'× {d["n_layer"]} layers = {d["dense_ffn_total"]:,} (the FFN of the whole dense model).', 14, 'ink', box=(20, W - 20))
    g.text(20, 300, 'Row j of gate, row j of up and column j of down are one hidden unit (a neuron).', 13, 'mute', italic=True, font='serif',
           box=(20, W - 20))


# ------------------------------------------------------------------ 2. the FFN is a sum over hidden units
def sum_over_hidden_units(g):
    n = X.neuron_sum()
    heading(g, 'The FFN is a sum over its hidden units', 'one token, a toy FFN with 4 hidden units and 2 outputs (numbers from the code)')
    xs = [20, 170, 320, 470]
    for j in range(4):
        grp = 0 if j < 2 else 1
        fill, edge = ('datawash', 'data') if grp == 0 else ('accwash', 'acc')
        g.rect(xs[j], 78, 150, 76, fill, edge)
        g.text(xs[j] + 75, 100, f'hidden unit {j}', 14, 'ink', 'middle', box=(xs[j] + 2, xs[j] + 148))
        g.text(xs[j] + 75, 124, vec(n['cols'][j]), 13, 'ink', 'middle', 'mono', box=(xs[j] + 2, xs[j] + 148))
        g.text(xs[j] + 75, 144, 'adds to y', 13, 'mute', 'middle', box=(xs[j] + 2, xs[j] + 148))
    for grp, (a, b, col) in enumerate(((20, 320, 'data'), (320, 620, 'acc'))):
        g.path(f'M{a + 4} 166 V176 H{b - 6} V166', stroke=col, sw=1.6)
        name = 'A' if grp == 0 else 'B'
        g.text((a + b) / 2 - 5, 198, f'expert {name} = the units in this group', 14, 'ink', 'middle', box=(a + 4, b - 6))
        yv = n['yA'] if grp == 0 else n['yB']
        g.text((a + b) / 2 - 5, 222, f'y_{name} = {vec(yv)}', 14, 'ink', 'middle', 'mono', box=(a + 4, b - 6))
    g.line(20, 240, 620, 240, 'rule')
    g.text(320, 266, f'y_A + y_B = {vec(n["y"])}', 15, 'ink', 'middle', 'mono', weight='600', box=(20, 620))
    g.text(320, 290, 'the dense FFN output, up to rounding (cut anywhere, add the pieces)', 14, 'mute', 'middle', box=(20, 620))
    g.text(20, 316, 'so any set of hidden units is itself a small SwiGLU, and an expert is that set', 13, 'mute', italic=True, font='serif',
           box=(20, 620))


# ------------------------------------------------------------------ 3. the seven conversions side by side
def glyph(g, x, y, kind):
    """Eight cells = the eight 128-neuron slices of the dense FFN; filled = what one expert holds."""
    for i in range(8):
        cx = x + i * 14
        g.rect(cx, y, 12, 14, 'wash', 'rule', 1, 1)
        if kind in ('copy', 'shared_a') or (kind in ('slice', 'drop') and i == 2) or (kind == 'shared_b' and i < 4):
            fill = 'data'
            if kind == 'shared_a' and i >= 4:
                fill = 'wash'
            if kind == 'shared_b' and i < 4:
                fill = 'data'
            if kind == 'drop' and i == 2:
                g.rect(cx, y, 12, 14, 'wash', 'rule', 1, 1)
                g.rect(cx, y + 7, 12, 7, 'acc', None, 0, 1)
                g.rect(cx, y, 12, 7, 'data', None, 0, 1)
                continue
            g.rect(cx, y, 12, 14, fill, None, 0, 1)
        elif kind == 'partition' or (kind == 'shared_c' and i >= 4):
            for dx in ((2, 7) if i % 2 else (4, 9)):
                g.rect(cx + dx, y, 2, 14, 'data', None, 0, 0)


def upcycling_variants(g):
    seam = X.seam_table()
    heading(g, 'Seven ways to turn one dense FFN into experts', 'dark cell = a dense slice an expert holds; red = redrawn at random')
    # the numbered flow
    steps = ['copy or cut', 'set router, scale', 'check at the seam', 'keep training']
    sx = [20, 142, 304, 468]
    for i, s in enumerate(steps):
        x = sx[i]
        g.num(x + 11, 86, i + 1)
        g.text(x + 28, 91, s, 13, 'ink', box=(x + 26, x + 150))
        if i < 3:
            g.path(f'M{sx[i + 1] - 14} 80 L{sx[i + 1] - 9} 86 L{sx[i + 1] - 14} 92', stroke='mute', sw=1.4)
    g.line(20, 106, 620, 106, 'rule')
    f4 = lambda v: f'{v:.4f}'  # noqa: E731
    jump = lambda n: seam[n]['jump']  # noqa: E731
    rows = [
        ('up-copy', '8 copies, k=1', 'copy', 'weight = 1 (renormalised)', 'any k copies = dense', 'exact'),
        ('up-copy-switch', '8 copies, k=1', 'copy', 'raw softmax gate x 8', 'about 1 when scores are flat', f'+{f4(jump("up-copy-switch"))}'),
        ('up-slice', '8 slices x 8 clones', 'slice', '8 picks x 1/8 x 8 = 1', 'zero router, ties to clone 0', 'exact'),
        ('up-slice-noscale', '8 slices x 8 clones', 'slice', '8 picks x 1/8, no x 8', 'output is dense / 8', f'+{f4(jump("up-slice-noscale"))}'),
        ('up-partition', '64 random 128-sets', 'partition', 'x 8, right on average', 'not for one token', f'+{f4(jump("up-partition"))}'),
        ('up-drop', 'slice, half redrawn', 'drop', 'x 8, half the units new', 'deliberately not exact', f'+{f4(jump("up-drop"))}'),
        ('up-shared', '512 shared + 60 x 128', 'shared', 'shared + 4 routed x 4', 'right on average', f'+{f4(jump("up-shared"))}'),
    ]
    y = 114
    for name, shape, kind, l1, l2, chip in rows:
        g.text(20, y + 22, name, 13, 'ink', font='mono', weight='600', box=(20, 176))
        g.text(20, y + 42, shape, 13, 'mute', box=(20, 176))
        if kind == 'shared':
            glyph(g, 182, y + 8, 'shared_b')
            glyph(g, 182, y + 28, 'shared_c')
        else:
            glyph(g, 182, y + 18, kind)
        g.text(304, y + 22, l1, 14, 'ink', box=(304, 520))
        g.text(304, y + 42, l2, 13, 'mute', box=(304, 520))
        good = chip == 'exact'
        g.rect(530, y + 12, 90, 30, 'datawash' if good else 'accwash', 'data' if good else 'acc', 1, 15)
        g.text(575, y + 32, chip, 14, 'ink', 'middle', weight='600', box=(532, 618))
        g.line(20, y + 56, 620, y + 56, 'rule', 0.6)
        y += 58
    g.text(20, y + 22, 'Chip: jump in validation loss at the seam, from 4.4555 (results/full).', 13, 'mute', italic=True,
           font='serif', box=(20, 620))


# ------------------------------------------------------------------ 4. why the routed scaling factor
def scale_factor(g):
    s = X.scale_example()
    heading(g, 'Why the routed scaling factor is 8', 'eight slice outputs for one coordinate: the dense output is their sum')
    base, top = 250, 80
    sc = (base - top) / 4.0
    bars = [('dense FFN', s['dense'], 'data', 'sum of the 8 slices'), ('slices at 1/8 each', s['noscale'], 'acc', 'no scaling factor'),
            ('slices at 1/8, x 8', s['scaled'], 'data', 'with the factor')]
    for i, (lab, v, col, sub) in enumerate(bars):
        x = 60 + i * 190
        h = v * sc
        g.rect(x, base - h, 110, h, col, None, 0, 2)
        g.text(x + 55, base - h - 8, f'{v:.4f}', 15, 'ink', 'middle', font='mono', weight='600', box=(x - 20, x + 130))
        g.text(x + 55, base + 22, lab, 14, 'ink', 'middle', box=(x - 28, x + 138))
        g.text(x + 55, base + 42, sub, 13, 'mute', 'middle', box=(x - 28, x + 138))
    g.line(30, base, 610, base, 'ink', 1)
    g.text(20, 316, f'slice outputs: {", ".join(f"{a:g}" for a in s["slices"])}', 13, 'mute', font='mono', box=(20, 620))


# ------------------------------------------------------------------ 5. top-1 gate paths
def top1_gate_paths(g):
    r = X.starvation()
    heading(g, 'Why a renormalised top-1 router cannot learn', 'toy layer, 4 experts, one token set, gradient of the output loss on the router')
    for i, (title, rows, grad, col, key) in enumerate((
            ('renormalised gate  w = s / s = 1', ['scores s', 'pick the top one', 'divide by its own sum', 'w = 1 exactly', 'output = 1 x expert(x)'],
             r['renormalised']['router_grad'], 'acc', 'renormalised'),
            ('raw gate  w = s (Switch)', ['scores s', 'pick the top one', 'keep the raw score', 'w = s', 'output = s x expert(x)'],
             r['raw']['router_grad'], 'data', 'raw'))):
        x0 = 20 + i * 306
        g.text(x0, 84, title, 14, 'ink', weight='600', box=(x0, x0 + 296))
        for j, lab in enumerate(rows):
            yy = 96 + j * 36
            fill = 'datawash' if col == 'data' else 'accwash'
            g.rect(x0, yy, 170, 22, fill if j in (3, 4) else 'panel', col if j in (3, 4) else 'rule')
            g.text(x0 + 85, yy + 16, lab, 13, 'ink', 'middle', box=(x0 + 2, x0 + 168))
            if j:
                g.arrow(x0 + 85, yy - 12, x0 + 85, yy)
        g.text(x0 + 182, 130, 'router gradient', 13, 'mute', box=(x0 + 182, x0 + 300))
        g.text(x0 + 182, 152, ('< 1e-20' if key == 'renormalised' else '~1e-9'), 15, 'ink', font='mono', weight='600',
               box=(x0 + 182, x0 + 300))
        g.text(x0 + 182, 176, 'zero (rounding)' if key == 'renormalised' else 'learns', 13, 'mute', box=(x0 + 182, x0 + 300))
    assert r['renormalised']['router_grad'] < 1e-20 < 1e-10 < r['raw']['router_grad'] < 1e-8      # the figure states orders of magnitude only
    sr = X.starvation_results()
    g.text(20, 300, f'In the runs: up-copy router gradient {sr["up_copy"]:.2e} vs {sr["up_copy_switch"]:.2e} for up-copy-switch,', 13, 'mute',
           box=(20, 620))
    g.text(20, 320, f'about {sr["ratio"]:,.0f} times smaller (mean of the logged windows, results/full).', 13, 'mute', box=(20, 620))
    g.text(20, 340, 'The arms also differ in score, scale and balancer: not renormalisation alone.', 13, 'mute', box=(20, 620))


# ------------------------------------------------------------------ 6. growth by cloning
def growth_cloning(g):
    heading(g, 'Growth: 16 experts become 64 by cloning', 'every expert becomes a family of 4 identical clones (columns = families)')
    pitch, x0 = 36, 28

    def panel(y, label, picks):
        g.text(20, y, label, 14, 'ink', weight='600', box=(20, 620))
        for f in range(16):
            for c in range(4):
                on = f in picks
                g.rect(x0 + f * pitch, y + 10 + c * 15, 24, 12, 'acc' if on else 'wash', None if on else 'rule', 1, 1)
    panel(88, 'after cloning: 16 families x 4 clones = 64 experts, all alike', set())
    panel(178, 'top-8: the 4 clones of 2 families tie, so a token sees 2 families', {4, 11})
    panel(268, 'top-32: 8 families x 4 clones, the old top-8, so the function is exact', {1, 3, 4, 6, 9, 11, 12, 15})
    gr = X.growth()
    gr_res = X.growth_results()
    g.text(20, 356, 'real runs at the growth step, distinct families per token:', 13, 'mute', box=(20, 620))
    g.text(20, 376, f'top-8 {gr_res["grow-clone"]["families_per_token"][0]:.2f}, top-32 {gr_res["grow-clone-k32"]["families_per_token"][0]:.2f} '
                    f'(results/full/ana_families.json)', 13, 'mute', box=(20, 620))
    del gr


# ------------------------------------------------------------------ 7. balancing: two cures
def balancing_two_cures(g):
    b = X.balance_example()
    heading(g, 'Two ways to even out the load', 'four experts, loads 40, 30, 20, 10 tokens (mean 25)')
    loads = [40, 30, 20, 10]
    base, sc = 230, 3.0
    for i, v in enumerate(loads):
        x = 40 + i * 62
        g.rect(x, base - v * sc, 44, v * sc, 'acc' if v > 25 else 'data', None, 0, 2)
        g.text(x + 22, base - v * sc - 6, str(v), 14, 'ink', 'middle', font='mono', box=(x - 8, x + 52))
        g.text(x + 22, base + 20, f'e{i}', 13, 'mute', 'middle')
    g.line(30, base, 290, base, 'ink', 1)
    g.line(30, base - 25 * sc, 290, base - 25 * sc, 'ink2', 1, '4 3')
    g.text(290, base - 25 * sc - 6, 'mean 25', 13, 'mute', 'end', box=(200, 290))
    g.text(20, 278, f'MaxVio = (40 − 25) / 25 = {b["maxvio"]:.1f}', 14, 'ink', font='mono', box=(20, 300))
    boxes = [(330, 'auxiliary loss', 'acc', ['L_aux = \u03b1 \u00b7 E \u00b7 \u03a3 f_i P_i', f'= {b["switch"]:.1f} here (\u03b1 = 1), {b["uniform"]:.1f} if even', 'adds a penalty to the loss;',
                                           'its gradient moves the router']),
             (330, 'bias nudge', 'data', ['b_i ← b_i + u · sign(mean − T_i)', 'steps: ' + ' '.join(f'{round(v * 1000):+d}'.replace('-', '\u2212') for v in b['bias_step']) + ' (\u00d710\u207b\u00b3)',
                                         'changes who is SELECTED;', 'the loss never sees it'])]
    for k, (x, title, col, lines) in enumerate(boxes):
        yy = 74 + k * 128
        g.rect(x, yy, 290, 118, 'accwash' if col == 'acc' else 'datawash', col)
        g.num(x + 18, yy + 20, k + 1)
        g.text(x + 38, yy + 25, title, 15, 'ink', weight='600', box=(x + 36, x + 286))
        for i, ln in enumerate(lines):
            g.text(x + 14, yy + 50 + i * 20, ln, 13, 'ink' if i < 2 else 'mute', font='mono' if i < 2 else 'sans', box=(x + 10, x + 286))


# ------------------------------------------------------------------ 8. expert choice versus token choice
def expert_choice_matrix(g):
    ex = X.expert_choice()
    scores = ex['scores']
    heading(g, 'Token choice and expert choice on the same scores', '6 tokens, 3 experts, 2 experts per token on average, capacity c = 4')
    tc = ex['token_choice']
    ec = ex['picks']
    for side, (x0, title) in enumerate(((50, 'token choice: each row keeps 2'), (350, 'expert choice: each column keeps 4'))):
        g.text(x0 - 30, 84, title, 14, 'ink', weight='600', box=(x0 - 30, x0 + 270))
        for e in range(3):
            g.text(x0 + 56 + e * 62, 108, f'e{e}', 13, 'mute', 'middle')
        for t in range(6):
            yy = 116 + t * 30
            g.text(x0 + 8, yy + 20, f't{t}', 13, 'mute', box=(x0, x0 + 40))
            for e in range(3):
                chosen = (e in tc[t]) if side == 0 else (t in ec[e])
                g.rect(x0 + 32 + e * 62, yy, 56, 26, 'accwash' if chosen else 'panel', 'acc' if chosen else 'rule', 1.4 if chosen else 1, 2)
                g.text(x0 + 60 + e * 62, yy + 18, f'{scores[t][e]:.2f}', 14, 'ink', 'middle', 'mono', weight='600' if chosen else None)
    ltc, etc = ex['token_choice_load'], ex['experts_per_token']
    g.text(50 - 30, 316, 'expert load: ' + ' '.join(str(v) for v in ltc) + '  (uneven)', 14, 'ink', box=(20, 320))
    g.text(20, 338, 'experts per token: 2 2 2 2 2 2', 14, 'mute', box=(20, 320))
    g.text(320, 316, 'expert load: 4 4 4  (even)', 14, 'ink', box=(320, 620))
    g.text(320, 338, 'experts per token: ' + ' '.join(str(v) for v in etc), 14, 'mute', box=(320, 620))


# ------------------------------------------------------------------ 9. mixture of depths
def mod_skip_path(g):
    ex = X.mixture_of_depths()
    heading(g, 'Mixture-of-Depths: most tokens skip the block', '4 tokens, capacity 50%: the router keeps the top 2 scores')
    scores = [0.9, 0.2, 0.6, 0.1]
    order = [0, 2, 1, 3]                      # kept tokens first, then the skipped ones
    xs = [50, 170, 360, 480]
    for slot, i in enumerate(order):
        on = i in (0, 2)
        g.rect(xs[slot], 76, 100, 40, 'accwash' if on else 'wash', 'acc' if on else 'rule', 1.4 if on else 1)
        g.text(xs[slot] + 50, 94, f'token {i}', 14, 'ink', 'middle', box=(xs[slot] + 2, xs[slot] + 98))
        g.text(xs[slot] + 50, 110, f'score {scores[i]:.1f}', 13, 'mute', 'middle', box=(xs[slot] + 2, xs[slot] + 98))
    g.text(160, 140, 'kept: top 2 scores', 13, 'acc', 'middle', box=(40, 300))
    g.text(490, 140, 'not kept', 13, 'mute', 'middle', box=(340, 620))
    g.rect(40, 160, 260, 66, 'datawash', 'data')
    g.text(170, 185, 'block: attention + FFN', 14, 'ink', 'middle', box=(42, 298))
    g.text(170, 207, 'runs on tokens 0 and 2 only', 13, 'mute', 'middle', box=(42, 298))
    g.arrow(100, 118, 100, 158, 'acc')
    g.arrow(220, 118, 220, 158, 'acc')
    g.rect(340, 160, 280, 66, 'panel', 'rule', 1, 3, '5 4')
    g.text(480, 185, 'skip path (residual stream)', 14, 'ink', 'middle', box=(342, 618))
    g.text(480, 207, 'copied through, bit for bit', 13, 'mute', 'middle', box=(342, 618))
    g.arrow(410, 118, 410, 158, 'mute', 1.6, '5 4')
    g.arrow(530, 118, 530, 158, 'mute', 1.6, '5 4')
    g.arrow(170, 228, 170, 260)
    g.arrow(480, 228, 480, 260, 'mute', 1.6, '5 4')
    g.text(170, 280, 'y = x + r \u00b7 f(x)', 14, 'ink', 'middle', font='mono', box=(40, 300))
    g.text(480, 280, 'y = x', 14, 'ink', 'middle', font='mono', box=(340, 620))
    g.text(20, 318, 'tested on a real block: the skipped tokens come out exactly equal to their input.' if all(ex['skipped_unchanged']) else 'CHECK FAILED', 13, 'mute', box=(20, 620))
    g.text(20, 338, 'r is the router score; it carries the only gradient the router gets.', 13, 'mute', italic=True, font='serif', box=(20, 620))


# ------------------------------------------------------------------ 10. soft-cap curve
def softcap_curve(g):
    sc = X.soft_cap_and_bf16()
    heading(g, 'Soft-capping: logits are squashed into (−30, 30)', 'l → c · tanh(l / c), c = 30')
    x0, x1, y0, y1 = 70, 600, 290, 70            # plot box
    xmax, ymax = 110.0, 35.0
    px = lambda v: x0 + (x1 - x0) * v / xmax  # noqa: E731
    py = lambda v: y0 - (y0 - y1) * v / ymax  # noqa: E731
    for v in (0, 10, 20, 30):
        g.line(x0, py(v), x1, py(v), 'rule', 0.6)
        g.text(x0 - 8, py(v) + 5, str(v), 13, 'mute', 'end', box=(20, x0))
    for v in (0, 25, 50, 75, 100):
        g.text(px(v), y0 + 20, str(v), 13, 'mute', 'middle')
    g.text(x1, y0 + 40, 'logit l', 13, 'mute', 'end', box=(400, 620))
    g.line(x0, y0, x1, y0, 'ink', 1)
    g.line(x0, y0, x0, y1, 'ink', 1)
    g.line(x0, py(30), x1, py(30), 'acc', 1.2, '5 4')
    g.text(px(50), py(30) - 6, 'cap c = 30', 13, 'acc', 'start', box=(px(50) - 4, 600))
    g.path(f'M{px(0):g} {py(0):g} L{px(35):g} {py(35):g}', stroke='mute', sw=1.2, dash='3 3')
    g.text(px(35) + 6, py(35) + 4, 'identity', 13, 'mute', box=(px(35) + 6, 330))
    pts = ' '.join(f'{"M" if i == 0 else "L"}{px(v):.1f} {py(30 * math.tanh(v / 30)):.1f}' for i, v in enumerate([i * 1.0 for i in range(0, 111)]))
    g.path(pts, stroke='data', sw=2.4)
    for lv, cv, dy, anc in ((5, sc['capped'][0], 22, 'start'), (30, sc['capped'][1], 26, 'start'), (100, sc['capped'][2], -14, 'end')):
        g.circle(px(lv), py(cv), 4.5, 'acc')
        g.text(px(lv) + (8 if anc == 'start' else -2), py(cv) + dy, f'{lv} → {cv:.3f}', 14, 'ink', anc, 'mono', weight='600', box=(20, 620))


# ------------------------------------------------------------------ 11. the ReLU sparsity controller loop
def relu_controller_loop(g):
    heading(g, 'ReMoE: a feedback loop keeps the sparsity on target', 'target sparsity 1 − k/E = 0.875 for 64 experts, k = 8')
    bw, bh = 186, 74
    xs = [16, 227, 438]
    top, bot = 80, 214
    items = [
        (xs[0], top, 'gates', 'g = ReLU(router logits)', 'experts with g > 0 run'),
        (xs[1], top, 'measure', 'S = share of zero gates', 'averaged over layers'),
        (xs[2], top, 'compare', 'target − S', 'target 1 \u2212 k/E = 0.875'),
        (xs[2], bot, 'update λ', '\u03bb \u2190 \u03bb \u00b7 1.2^sign(T \u2212 S)', 'T = target; S low: \u03bb up'),
        (xs[1], bot, 'penalise', 'loss = L_lm + λ · L_reg', 'L_reg pushes gates to 0'),
        (xs[0], bot, 'gradient', 'shrinks open gates', 'so S rises (or not)'),
    ]
    for i, (x, y, a, b, c) in enumerate(items):
        g.rect(x, y, bw, bh, 'datawash' if i < 3 else 'accwash', 'data' if i < 3 else 'acc')
        g.num(x + 16, y + 20, i + 1)
        g.text(x + 34, y + 25, a, 14, 'ink', weight='600', box=(x + 32, x + bw - 4))
        g.text(x + 10, y + 46, b, 13, 'ink', font='mono', box=(x + 4, x + bw - 2)) if len(b) * 13 * 0.62 < bw - 8 else \
            g.text(x + 8, y + 46, b, 13, 'ink', font='sans', box=(x + 4, x + bw - 2))
        g.text(x + 10, y + 64, c, 13, 'mute', box=(x + 4, x + bw - 2))
    for i in range(2):
        g.arrow(xs[i] + bw, top + bh / 2, xs[i + 1], top + bh / 2)
    g.arrow(xs[2] + bw / 2, top + bh, xs[2] + bw / 2, bot)
    g.arrow(xs[2], bot + bh / 2, xs[1] + bw, bot + bh / 2)
    g.arrow(xs[1], bot + bh / 2, xs[0] + bw, bot + bh / 2)
    g.path(f'M{xs[0] + bw / 2} {bot} V{top + bh + 6}', stroke='ink2', sw=1.6, arrow=True)
    g.text(20, 322, 'No host synchronisation: the whole loop runs on the device inside the optimiser step.', 13, 'mute', italic=True,
           font='serif', box=(20, 620))


# ------------------------------------------------------------------ 12. MTP shifted targets
def mtp_shifted_targets(g):
    m = X.mtp_shift()
    heading(g, 'Multi-token prediction: the targets are shifted', 'token ids t_i = 100 + i; position i reads t_i')
    cols = 7
    x0, cw = 186, 62
    labels = ['position i', 'trunk reads', 'main head predicts', 'MTP head embeds', 'MTP head predicts']
    ys = [92, 132, 172, 212, 252]
    for r, lab in enumerate(labels):
        g.text(20, ys[r] + 20, lab, 14, 'mute' if r == 0 else 'ink', weight=None if r == 0 else '600', box=(20, 182))
    y_main = m['y']                                   # y_i = t_{i+1}, i = 0..6
    for i in range(cols):
        x = x0 + i * cw
        vals = [str(i), str(100 + i), str(y_main[i]), str(m['rows'][1]['embeds'][i]) if i < 6 else '', str(m['rows'][1]['predicts'][i]) if i < 6 else '']
        for r, v in enumerate(vals):
            if r == 0:
                g.text(x + 26, ys[r] + 20, v, 14, 'mute', 'middle', 'mono')
                continue
            if v == '':
                g.rect(x, ys[r], 52, 30, 'bg', 'rule', 1, 3, '3 3')
                g.text(x + 26, ys[r] + 20, '—', 14, 'mute', 'middle')
                continue
            fill, edge = {1: ('panel', 'rule'), 2: ('datawash', 'data'), 3: ('panel', 'rule'), 4: ('accwash', 'acc')}[r]
            g.rect(x, ys[r], 52, 30, fill, edge, 1, 3)
            g.text(x + 26, ys[r] + 20, v, 14, 'ink', 'middle', 'mono', weight='600' if r in (2, 4) else None)
    g.text(20, 308, 'MTP targets are the main targets shifted left: head k predicts t_{i+k+1}.', 13, 'ink', box=(20, 620))
    g.text(20, 328, f'4.00 + 0.3 \u00d7 4.60 = {m["total"][0.3]:.2f}  (weight 0.1: {m["total"][0.1]:.2f})', 13, 'mute',
           font='mono', box=(20, 620))


# ------------------------------------------------------------------ 13. softmax against sigmoid
def score_functions(g):
    r = X.router_scores()
    heading(g, 'Softmax and sigmoid score the same logits differently', 'router logits [2, 1, 0, \u22121] for four experts, k = 2')
    for side, (name, key, x0, note) in enumerate((('softmax: experts compete', 'softmax', 30, 'scores sum to 1'),
                                                  ('sigmoid: each expert alone', 'sigmoid', 340, 'scores sum to ' + f'{sum(r["sigmoid"]["scores"]):.2f}'))):
        g.text(x0, 84, name, 14, 'ink', weight='600', box=(x0, x0 + 290))
        base, hmax = 232, 110
        for i, v in enumerate(r[key]['scores']):
            kept = i < 2
            h = v * hmax
            g.rect(x0 + 8 + i * 68, base - h, 44, h, 'data' if kept else 'wash', None if kept else 'rule', 1, 2)
            g.text(x0 + 30 + i * 68, base - h - 6, f'{v:.3f}', 13, 'ink', 'middle', 'mono', box=(x0 + 2 + i * 68, x0 + 62 + i * 68))
            g.text(x0 + 30 + i * 68, base + 18, f'e{i}', 13, 'mute', 'middle')
        g.line(x0, base, x0 + 280, base, 'ink', 1)
        g.text(x0, 276, note, 13, 'mute', box=(x0, x0 + 290))
        a, b = r[key]['renorm']
        g.text(x0, 298, f'top-2 renormalised: {a:.3f} / {b:.3f}', 14, 'ink', weight='600', box=(x0, x0 + 296))
    g.text(20, 326, 'dark bars = the two kept experts; the weights are what multiplies the experts\u2019 outputs', 13, 'mute', italic=True, font='serif',
           box=(20, 620))


# ------------------------------------------------------------------ 14. MaxVio at two scopes
def maxvio_scopes(g):
    r = X.maxvio_scopes()
    heading(g, 'Even or lopsided, depending on the scope', '2 sequences of 2 tokens, 4 experts, k = 2: each sequence uses only two experts')
    panels = [(20, 'sequence 0', r['per_sequence_counts'][0], r['per_sequence'][0]), (230, 'sequence 1', r['per_sequence_counts'][1], r['per_sequence'][1]),
              (440, 'micro-batch (sum)', r['micro_counts'], r['micro'])]
    base, sc = 224, 34
    for x0, name, counts, mv in panels:
        g.text(x0, 84, name, 14, 'ink', weight='600', box=(x0, x0 + 190))
        for i, c in enumerate(counts):
            x = x0 + 8 + i * 44
            if c:
                g.rect(x, base - c * sc, 32, c * sc, 'acc' if mv > 0.5 else 'data', None, 0, 2)
            g.text(x + 16, base - c * sc - 6, str(c), 14, 'ink', 'middle', 'mono')
            g.text(x + 16, base + 18, f'e{i}', 13, 'mute', 'middle')
        g.line(x0, base, x0 + 184, base, 'ink', 1)
        g.text(x0, 268, f'MaxVio = {mv:.1f}', 14, 'ink', font='mono', weight='600', box=(x0, x0 + 190))
    g.text(206, 150, '+', 22, 'mute', 'middle', 'serif')
    g.text(416, 150, '=', 22, 'mute', 'middle', 'serif')
    g.text(20, 306, 'Balanced for the batch, lopsided inside each sequence: log both scopes and read each', 13, 'mute', italic=True, font='serif', box=(20, 620))
    g.text(20, 326, 'against its own noise floor (monitoring item 1 and 13).', 13, 'mute', italic=True, font='serif', box=(20, 620))


# ------------------------------------------------------------------ 15. Muon: singular values
def muon_singular_values(g):
    m = X.muon_example()
    heading(g, 'Muon equalises the singular values of the update', 'one momentum matrix G = [[3, 1], [0.5, 0.2]]: its two singular values')
    groups = [('G (the momentum matrix)', m['sv']), ('U V^T (exact, from an SVD)', m['exact_sv']), ('5 Newton-Schulz steps', m['ns_sv'])]
    base, sc = 250, 34
    for i, (name, vals) in enumerate(groups):
        x0 = 30 + i * 200
        for j, v in enumerate(vals):
            x = x0 + j * 60
            g.rect(x, base - v * sc, 44, max(v * sc, 2), 'acc' if i == 0 else 'data', None, 0, 2)
            g.text(x + 22, base - v * sc - 6, f'{v:.3f}', 13, 'ink', 'middle', 'mono', box=(x - 8, x + 54))
        g.text(x0 - 4, base + 22, name, 13, 'ink', box=(x0 - 4, x0 + 190))
    g.line(20, base, 620, base, 'ink', 1)
    g.text(20, 308, f'ratio of the two: {m["sv"][0] / m["sv"][1]:.0f} for G, {m["ns_sv"][0] / m["ns_sv"][1]:.2f} after 5 steps', 14, 'ink', font='mono', box=(20, 620))
    g.text(20, 330, 'the small direction now moves as far as the big one', 13, 'mute', italic=True, font='serif', box=(20, 620))


# ------------------------------------------------------------------ 16. the shared expert's share of the output
def shared_share_fig(g):
    r = X.shared_share()
    heading(g, 'How much of the layer output is the shared expert?', 'shared expert at weight 1, routed weights sum to f: share = 1 / (1 + f)')
    for i, (f_, v) in enumerate(((2.5, r[2.5]), (1.0, r[1.0]))):
        y = 90 + i * 84
        g.text(20, y + 22, f'f = {f_:g}', 15, 'ink', font='mono', weight='600', box=(20, 110))
        w = 460
        g.rect(120, y, w * v, 34, 'acc', None, 0, 2)
        g.rect(120 + w * v, y, w * (1 - v), 34, 'data', None, 0, 2)
        g.text(120 + w * v / 2, y + 22, f'shared {100 * v:.1f}%', 14, 'bg', 'middle', box=(122, 120 + w * v - 2)) if v > 0.25 else \
            g.text(120 + w * v / 2, y + 22, f'{100 * v:.1f}%', 14, 'bg', 'middle', 'sans', weight='600', box=(122, 120 + w * v - 2))
        g.text(120 + w * v + (w * (1 - v)) / 2, y + 22, f'routed {100 * (1 - v):.1f}%', 14, 'bg', 'middle', box=(120 + w * v + 2, 580))
        g.text(120, y + 54, f'norm ratio shared / output = {v:.4f} (identical experts)', 13, 'mute', box=(120, 620))
    g.text(20, 270, 'so the routed scaling factor decides how much the always-on expert carries', 13, 'mute', italic=True, font='serif', box=(20, 620))


FIGURES = {
    'dense-ffn-shapes': (640, 316, dense_ffn_shapes, 'A dense SwiGLU feed-forward network and its shapes',
                         'x of width 384 goes through a gate matrix and an up matrix of 1,024 by 384, the silu of the gate is multiplied elementwise by up, and a down matrix of 384 by 1,024 returns to width 384.'),
    'sum-over-hidden-units': (640, 330, sum_over_hidden_units, 'The FFN is a sum over its hidden units',
                              'Four hidden units each add a vector to the output; the first two form expert A, the last two expert B; the two experts add up to the dense output.'),
    'upcycling-variants': (640, 566, upcycling_variants, 'Seven ways to turn a dense FFN into experts',
                           'A four-step flow, then one row per conversion: what an expert holds, how the weights are scaled and the jump in validation loss at the seam.'),
    'scale-factor': (640, 332, scale_factor, 'Why slice upcycling needs the routed scaling factor',
                     'Eight slice outputs sum to 3.5; at weight 1/8 each they sum to 0.4375; multiplied by 8 they give 3.5 again.'),
    'top1-gate-paths': (640, 356, top1_gate_paths, 'Why a renormalised top-1 router gets no gradient',
                        'With renormalisation the one chosen weight is always exactly 1, so the output does not depend on the router scores; with the raw gate it does.'),
    'growth-cloning': (640, 392, growth_cloning, 'Growth by cloning: 16 experts become 64',
                       'Sixteen families of four identical clones. With top-8 a token picks two families, with top-32 it picks eight families and the function stays exact.'),
    'balancing-two-cures': (640, 336, balancing_two_cures, 'Two ways to even out expert load',
                            'Loads 40, 30, 20 and 10 with mean 25; an auxiliary loss changes the loss, a bias nudge changes only which experts are selected.'),
    'expert-choice-matrix': (640, 356, expert_choice_matrix, 'Token choice and expert choice on the same score matrix',
                             'Six tokens and three experts. Token choice lets each row keep two experts and the loads come out 4, 6, 2; expert choice lets each column keep four tokens and every expert gets 4.'),
    'mod-skip-path': (640, 352, mod_skip_path, 'Mixture-of-Depths: skipped tokens bypass the block',
                      'Four tokens with router scores; the top two go through attention and the FFN, the other two travel along the residual stream unchanged.'),
    'softcap-curve': (640, 350, softcap_curve, 'Router soft-capping',
                      'The curve c times tanh of l over c for c equal to 30 stays close to the identity for small logits and flattens towards 30: 5 becomes 4.954, 30 becomes 22.848, 100 becomes 29.924.'),
    'relu-controller-loop': (640, 340, relu_controller_loop, 'The ReMoE sparsity controller as a loop',
                             'Gates are ReLU outputs; the share of zero gates is compared with the target and a multiplicative controller raises or lowers the coefficient of the sparsity penalty.'),
    'maxvio-scopes': (640, 344, maxvio_scopes, 'MaxVio at micro-batch and per-sequence scope',
                      'Two sequences that each use two of four experts give counts 2, 2, 0, 0 and 0, 0, 2, 2, each with MaxVio 1.0; together they give 2, 2, 2, 2 with MaxVio 0.0.'),
    'muon-singular-values': (640, 346, muon_singular_values, 'Muon equalises singular values',
                             'A momentum matrix has singular values 3.208 and 0.031; the exact orthogonal factor has 1 and 1; five Newton-Schulz steps give 0.696 and 0.688.'),
    'shared-share': (640, 288, shared_share_fig, 'The shared expert share of the layer output',
                     'With the shared expert at weight 1 and routed weights summing to f, the shared share is 1 over 1 plus f: 28.6 percent at f 2.5 and 50 percent at f 1.'),
    'score-functions': (640, 344, score_functions, 'Softmax against sigmoid router scores',
                        'For logits 2, 1, 0 and minus 1 softmax gives scores that sum to one and sigmoid gives independent scores; after keeping the top two and renormalising the weights are 0.731 and 0.269 for softmax and 0.546 and 0.454 for sigmoid.'),
    'mtp-shifted-targets': (640, 346, mtp_shifted_targets, 'Multi-token prediction: shifted targets',
                            'At each position the main head predicts the next token and the extra head, which also reads the next token embedding, predicts the token after it.'),
}


def build():
    out = {}
    for name, (W, H, fn, title, desc) in FIGURES.items():
        for theme in ('light', 'dark'):
            g = Fig(name, W, H, title, desc, theme)
            fn(g)
            out[f'{name}-{theme}.svg'] = g.svg()
    if ERRORS:
        raise ValueError('text does not fit:\n' + '\n'.join(sorted(set(e.replace(' (dark)', ' (light)') for e in ERRORS))))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    files = build()
    OUT.mkdir(parents=True, exist_ok=True)
    if '--check' in argv:
        bad = [n for n, s in files.items() if not (OUT / n).exists() or (OUT / n).read_text(encoding='utf-8') != s]
        if bad:
            print('stale figures (run python tools/make_learn_figures.py):', ', '.join(bad))
            return 1
        print(f'{len(files)} figures are fresh')
        return 0
    for n, s in files.items():
        (OUT / n).write_text(s, encoding='utf-8')
    print(f'wrote {len(files)} figures to {OUT.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
