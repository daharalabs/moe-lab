"""Animated SVG explainers (token -> router -> experts, bias balancer, all-to-all, quantile balancing).

    python tools/make_explainers.py            # writes docs/media/explainer-*-{light,dark}.svg and refreshes the
                                               # inline copies between the <!--xp:name--> markers of docs/index.html

The inline copies take their colours from the page's CSS variables (so both themes work and the manual theme toggle
reaches them); the standalone files bake a light and a dark palette in, for the README.  All motion is CSS, loops
slowly, and stops under prefers-reduced-motion; on the page it only runs while the figure is on screen.
"""
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H = 720, 280   # text is 16 units: at the page's ~540px render width that is ~12px
PAL = {
    'light': dict(bg='#f5f0e6', ink='#1c1a16', mute='#6b6455', rule='#cfc6b3', acc='#a8321f', data='#2f5d62', soft='#e9e1cf'),
    'dark': dict(bg='#14120f', ink='#ece6d8', mute='#a39b88', rule='#3a362e', acc='#e8836b', data='#86b5b5', soft='#25221c'),
}
VARS = dict(bg='var(--paper)', ink='var(--ink)', mute='var(--ink-2)', rule='var(--rule)', acc='var(--accent)', data='var(--data)', soft='var(--rule-2)')


def head(name, c, run):
    play = 'running' if run else 'paused'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" class="xp xp-{name}" role="img" aria-labelledby="t-{name}">'
            f'<style>.xp-{name} text{{font:500 16px "IBM Plex Sans",system-ui,sans-serif;fill:{c["mute"]}}}'
            f'.xp-{name} .k{{fill:{c["ink"]};font-weight:600}} .xp-{name} *{{animation-play-state:{play}}}'
            f'.in-view .xp-{name} *{{animation-play-state:running}}'
            f'@media (prefers-reduced-motion:reduce){{.xp-{name} *{{animation:none!important}}}}')


def router(c, run):
    s = head('router', c, run)
    s += (f'@keyframes rt-flow{{to{{stroke-dashoffset:-20}}}} @keyframes rt-pulse{{0%,100%{{opacity:.25}}50%{{opacity:1}}}}'
          f'@keyframes rt-tok{{0%{{transform:translateX(0);opacity:1}}50%{{transform:translateX(150px);opacity:1}}58%,100%{{transform:translateX(150px);opacity:0}}}}'
          f'.rt-l{{fill:none;stroke:{c["acc"]};stroke-width:1.4;stroke-dasharray:4 6;animation:rt-flow 1.1s linear infinite}}'
          f'.rt-e{{fill:{c["soft"]};stroke:{c["rule"]}}} .rt-on{{fill:{c["acc"]};animation:rt-pulse 4.4s ease-in-out infinite}}'
          f'.rt-t{{fill:{c["data"]};animation:rt-tok 4.4s ease-in-out infinite}}</style>')
    s += '<title id="t-router">A token enters the router, which scores 64 experts and sends it to the 8 highest.</title>'
    s += f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>'
    s += '<text x="24" y="40" class="k">token</text><rect class="rt-t" x="40" y="128" width="22" height="22" rx="3"/>'
    s += f'<rect x="170" y="98" width="150" height="84" rx="6" fill="none" stroke="{c["ink"]}" stroke-width="1.5"/><text x="245" y="132" text-anchor="middle" class="k">router</text><text x="245" y="156" text-anchor="middle">score 64, keep 8</text>'
    s += f'<path d="M64 139H170" stroke="{c["rule"]}" stroke-width="1.5"/>'
    ex0, ey0, cell, gap = 460, 20, 20, 5
    chosen = {3, 10, 12, 21, 30, 37, 50, 58}
    for i in range(64):
        x, y = ex0 + (i % 8) * (cell + gap), ey0 + (i // 8) * (cell + gap)
        if i in chosen:
            s += f'<rect class="rt-e rt-on" x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3" style="animation-delay:{(i % 8) * .12:.2f}s"/>'
            s += f'<path class="rt-l" d="M320 140C380 140 410 {y + 10} {x} {y + 10}"/>'
        else:
            s += f'<rect class="rt-e" x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3"/>'
    s += f'<text x="{ex0}" y="{ey0 + 8 * (cell + gap) + 18}">64 experts: the 8 lit ones</text><text x="{ex0}" y="{ey0 + 8 * (cell + gap) + 40}">process the token</text></svg>'
    return s


def bias(c, run):
    s = head('bias', c, run)
    hs = [150, 40, 120, 28, 170, 60, 100, 32]       # start heights (even share = 90)
    s += '@keyframes bi-eq{0%,12%{transform:scaleY(1)}70%,100%{transform:scaleY(var(--r))}}'
    s += f'.bi-b{{fill:{c["data"]};transform-box:fill-box;transform-origin:bottom;animation:bi-eq 7s cubic-bezier(.3,.1,.2,1) infinite}}'
    s += '@keyframes bi-arr{0%,14%{opacity:1}32%,100%{opacity:0}}.bi-a{animation:bi-arr 7s ease infinite}</style>'
    s += '<title id="t-bias">Eight expert load bars start uneven; the bias balancer nudges each expert\'s bias until every bar reaches the even share.</title>'
    s += f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>'
    base, x0 = 250, 60
    for i, h in enumerate(hs):
        x = x0 + i * 62
        s += f'<rect class="bi-b" x="{x}" y="{base - h}" width="40" height="{h}" rx="2" style="--r:{90 / h:.3f}"/>'
        s += f'<text x="{x + 20}" y="{base + 20}" text-anchor="middle">e{i + 1}</text>'
        up = h > 90
        ya = base - h - 18 if up else base - h - 18
        s += f'<text class="bi-a" x="{x + 20}" y="{ya}" text-anchor="middle" style="fill:{c["acc"]}">{"bias −" if up else "bias +"}</text>'
    s += f'<line x1="44" x2="{x0 + 8 * 62 - 14}" y1="{base - 90}" y2="{base - 90}" stroke="{c["acc"]}" stroke-dasharray="4 4"/><text x="{x0 + 8 * 62 - 10}" y="{base - 86}" fill="{c["acc"]}" style="fill:{c["acc"]}">even share</text>'
    s += f'<line x1="44" x2="{x0 + 8 * 62 - 14}" y1="{base}" y2="{base}" stroke="{c["ink"]}"/>'
    s += '<text x="24" y="26" class="k">after each step: bias ← bias − γ · sign(load − mean load)</text></svg>'
    return s


def a2a(c, run):
    s = head('a2a', c, run)
    cx, cy, r = 530, 140, 100
    pts = [(cx + r * math.cos(math.tau * i / 8 - math.pi / 2), cy + r * math.sin(math.tau * i / 8 - math.pi / 2)) for i in range(8)]
    s += ('@keyframes a2-go{0%{offset-distance:0%;opacity:0}8%{opacity:1}46%{offset-distance:100%;opacity:1}50%,100%{offset-distance:100%;opacity:0}}'
          '@keyframes a2-back{0%,50%{offset-distance:100%;opacity:0}58%{opacity:1}96%{offset-distance:0%;opacity:1}100%{offset-distance:0%;opacity:0}}')
    s += f'.a2-d{{fill:{c["acc"]};animation:a2-go 6s ease-in-out infinite;offset-rotate:0deg}}.a2-c{{fill:{c["data"]};animation:a2-back 6s ease-in-out infinite;offset-rotate:0deg}}</style>'
    s += '<title id="t-a2a">Eight GPUs: every GPU sends each token copy to the GPU holding its expert (dispatch), then the results travel back (combine).</title>'
    s += f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>'
    for i in range(8):
        for j in range(i + 1, 8):
            s += f'<line x1="{pts[i][0]:.1f}" y1="{pts[i][1]:.1f}" x2="{pts[j][0]:.1f}" y2="{pts[j][1]:.1f}" stroke="{c["rule"]}" stroke-width=".8"/>'
    pairs = [(0, 4), (1, 6), (2, 5), (3, 7), (4, 1), (5, 0), (6, 3), (7, 2), (0, 3), (2, 6)]
    for k, (a, b) in enumerate(pairs):
        d = f"path('M{pts[a][0]:.1f} {pts[a][1]:.1f}L{pts[b][0]:.1f} {pts[b][1]:.1f}')"   # single quotes: the value sits inside style="..."
        s += f'<circle class="a2-d" r="4" style="offset-path:{d};animation-delay:{k * .18:.2f}s"/>'
        s += f'<circle class="a2-c" r="4" style="offset-path:{d};animation-delay:{k * .18:.2f}s"/>'
    for i, (x, y) in enumerate(pts):
        s += f'<rect x="{x - 28:.1f}" y="{y - 15:.1f}" width="56" height="30" rx="4" fill="{c["bg"]}" stroke="{c["ink"]}" stroke-width="1.3"/><text x="{x:.1f}" y="{y + 5:.1f}" text-anchor="middle" class="k">GPU{i}</text>'
    s += f'<circle cx="30" cy="112" r="5" fill="{c["acc"]}"/><text x="44" y="118">dispatch: copies go to experts</text>'
    s += f'<circle cx="30" cy="148" r="5" fill="{c["data"]}"/><text x="44" y="154">combine: outputs come back</text></svg>'
    return s


def quant(c, run):
    s = head('quant', c, run)
    n = 24
    hs = [round(170 * math.exp(-i / 7.5)) + 8 for i in range(n)]
    base, x0, bw, pitch = 250, 40, 10, 16
    top = lambda i: base - hs[i]
    y_start, y_end = top(8) - 2, top(2) - 2
    s += f'@keyframes qu-line{{0%,15%{{transform:translateY(0)}}70%,100%{{transform:translateY({y_end - y_start}px)}}}}.qu-l{{stroke:{c["acc"]};stroke-width:1.6;animation:qu-line 8s cubic-bezier(.4,0,.2,1) infinite}}'
    s += f'.qu-b{{fill:{c["data"]}}}.qu-on{{fill:{c["acc"]}}}'
    # bars 3..8 (index 3..8) lose their accent when the line passes their top: time fraction by height
    for i in range(3, 9):
        f = 15 + 55 * (y_start - top(i)) / (y_start - y_end)
        s += f'@keyframes qu-k{i}{{0%,{f - .5:.1f}%{{fill:{c["acc"]}}}{f:.1f}%,100%{{fill:{c["data"]}}}}}.qu-k{i}{{animation:qu-k{i} 8s cubic-bezier(.4,0,.2,1) infinite}}'
    s += '</style>'
    s += '<title id="t-quant">One expert scores 24 tokens. A fixed threshold admits too many; the quantile balancer slides it to the score that admits exactly the even share.</title>'
    s += f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>'
    for i in range(n):
        cls = 'qu-on' if i < 3 else (f'qu-b qu-k{i}' if i < 9 else 'qu-b')
        s += f'<rect class="{cls}" x="{x0 + i * pitch}" y="{top(i)}" width="{bw}" height="{hs[i]}" rx="1.5"/>'
    s += f'<line x1="36" x2="{x0 + n * pitch}" y1="{base}" y2="{base}" stroke="{c["ink"]}"/>'
    s += f'<line class="qu-l" x1="36" x2="{x0 + n * pitch}" y1="{y_start}" y2="{y_start}"/>'
    tx = x0 + n * pitch + 24
    lines = [('k', 'one expert, 24 tokens', 52), ('', 'bars: its score per token', 78), ('a', 'line: the cut-off; tokens', 100), ('a', 'above it go to this expert', 122),
             ('', 'A fixed bias lets 9 of 24', 164), ('', 'through. The quantile cut-off', 186), ('', 'settles at the score that', 208), ('', 'admits exactly 3, an even share.', 230)]
    for cls, t, y in lines:
        st = f' style="fill:{c["acc"]}"' if cls == 'a' else ''
        s += f'<text x="{tx}" y="{y}"' + (' class="k"' if cls == 'k' else '') + f'{st}>{t}</text>'
    s += '</svg>'
    return s


NAMES = {'router': router, 'bias': bias, 'a2a': a2a, 'quant': quant}


def build():
    media = ROOT / 'docs' / 'media'
    media.mkdir(parents=True, exist_ok=True)
    for n, fn in NAMES.items():
        for th, c in PAL.items():
            (media / f'explainer-{n}-{th}.svg').write_text(fn(c, True) + '\n', encoding='utf-8')
    return {n: fn(VARS, False) for n, fn in NAMES.items()}


def inline(html, svgs):
    for n, svg in svgs.items():
        html = re.sub(rf'(<!--xp:{n}-->).*?(<!--/xp:{n}-->)', lambda m: m.group(1) + svg + m.group(2), html, flags=re.S)
    return html


if __name__ == '__main__':
    svgs = build()
    p = ROOT / 'docs' / 'index.html'
    old = p.read_text(encoding='utf-8')
    new = inline(old, svgs)
    if '--check' in sys.argv:
        sys.exit(0 if new == old else 1)
    p.write_text(new, encoding='utf-8')
