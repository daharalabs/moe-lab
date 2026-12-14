"""README art: masthead, headline-numbers strip and chapter divider, each in a light and a dark variant.

    python tools/make_readme_art.py [--date YYYY-MM-DD | --date git] [--check]

GitHub renders README images from <img>/<picture> only (no custom CSS, no web fonts), so the type is a system serif
stack and everything is plain SVG; the README picks the variant with <picture><source media="(prefers-color-scheme: dark)">.
The four numbers are the same ones the companion page shows and the README states (4.4555, -0.310, 6.12x, -33%).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'art'
ISSUE_DATE = '2026-12-10'
MONTHS = 'January February March April May June July August September October November December'.split()
SERIF = "Georgia,'Iowan Old Style','Palatino Linotype',Palatino,'Times New Roman',serif"
SANS = "'Helvetica Neue',Helvetica,Arial,sans-serif"
PAL = {
    'light': dict(bg='#f5f0e6', ink='#1c1a16', mute='#6a6354', rule='#cfc6b3', acc='#a8321f'),
    'dark': dict(bg='#151310', ink='#ece6d8', mute='#a39b86', rule='#3a362e', acc='#e8836b'),
}
STATS = [('4.4555', 'validation loss of the dense model at 50M tokens'),
         ('\u22120.310', 'Muon against AdamW, same learning rate (seed 0)'),
         ('6.12\u00d7', 'imbalance excess cut by greedy placement on Qwen4-35B-A3B'),
         ('\u221233%', 'tokens/s/GPU with 8-way expert parallelism, small shape (H200)')]


def long_date(iso):
    y, m, d = map(int, iso.split('-'))
    return f'{d} {MONTHS[m - 1]} {y}'


def masthead(c, date):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 330" role="img" aria-labelledby="t"><title id="t">moe-lab, Issue 01, {long_date(date)}: One Becomes Many. A dense GPT, cut open and rebuilt as experts seven ways, then balanced, grown and dissected.</title>
<rect width="1200" height="330" fill="{c['bg']}"/>
<line x1="40" x2="1160" y1="26" y2="26" stroke="{c['ink']}" stroke-width="3"/><line x1="40" x2="1160" y1="31" y2="31" stroke="{c['ink']}" stroke-width="1"/>
<text x="40" y="58" font-family="{SERIF}" font-size="20" font-weight="700" fill="{c['ink']}">moe-lab</text>
<text x="600" y="58" text-anchor="middle" font-family="{SANS}" font-size="12" letter-spacing="2.4" fill="{c['mute']}">ISSUE 01  \u00b7  {long_date(date).upper()}</text>
<text x="1160" y="58" text-anchor="end" font-family="{SANS}" font-size="12" letter-spacing="2.4" fill="{c['mute']}">A RESEARCH FEATURE ON MIXTURE-OF-EXPERTS</text>
<line x1="40" x2="1160" y1="72" y2="72" stroke="{c['ink']}" stroke-width="1"/>
<text x="40" y="172" font-family="{SERIF}" font-size="92" font-weight="600" letter-spacing="-2.5" fill="{c['ink']}">One Becomes <tspan font-style="italic" font-weight="400">Many</tspan></text>
<text x="42" y="222" font-family="{SERIF}" font-size="26" font-style="italic" fill="{c['mute']}">A dense GPT, cut open and rebuilt as experts seven ways, then balanced, grown and dissected.</text>
<g fill="{c['acc']}">{''.join(f'<rect x="{1008 + (i % 8) * 18}" y="{236 + (i // 8) * 18}" width="12" height="12" opacity="{0.25 + 0.75 * ((i * 7) % 8 == 0 or i in (3, 10, 21, 30, 37, 50, 58, 12)) :.2f}"/>' for i in range(32))}</g>
<line x1="40" x2="1160" y1="304" y2="304" stroke="{c['ink']}" stroke-width="1"/></svg>
'''


def stats(c):
    cells = ''
    for i, (v, l) in enumerate(STATS):
        x = 40 + i * 280
        sep = f'<line x1="{x - 16}" x2="{x - 16}" y1="22" y2="118" stroke="{c["rule"]}"/>' if i else ''
        words, lines, cur = l.split(), [], ''
        for w in words:
            if len(cur) + len(w) > 30:
                lines.append(cur); cur = w
            else:
                cur = (cur + ' ' + w).strip()
        lines.append(cur)
        txt = ''.join(f'<text x="{x}" y="{98 + 17 * k}" font-family="{SANS}" font-size="13" fill="{c["mute"]}">{t}</text>' for k, t in enumerate(lines))
        cells += f'{sep}<text x="{x}" y="68" font-family="{SERIF}" font-size="46" font-weight="500" letter-spacing="-1" fill="{c["ink"]}">{v}</text>{txt}'
    alt = '; '.join(f'{v}: {l}' for v, l in STATS)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 140" role="img" aria-labelledby="t"><title id="t">Headline numbers. {alt}</title>
<rect width="1200" height="140" fill="{c['bg']}"/>
<line x1="40" x2="1160" y1="14" y2="14" stroke="{c['ink']}"/><line x1="40" x2="1160" y1="132" y2="132" stroke="{c['rule']}"/>{cells}</svg>
'''


def masthead_narrow(c, date):
    """Phone variant (600 wide): the type is about twice as large in proportion, so it stays legible at 340 px."""
    squares = ''.join(f'<rect x="{480 + (i % 8) * 12}" y="{214 + (i // 8) * 12}" width="8" height="8" opacity="{0.25 + 0.75 * (i in (3, 10, 21, 30, 12)):.2f}"/>' for i in range(32))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 280" role="img" aria-labelledby="t"><title id="t">moe-lab, Issue 01, {long_date(date)}: One Becomes Many. A dense GPT, cut open and rebuilt as experts seven ways, then balanced, grown and dissected.</title>
<rect width="600" height="280" fill="{c['bg']}"/>
<line x1="24" x2="576" y1="20" y2="20" stroke="{c['ink']}" stroke-width="3"/><line x1="24" x2="576" y1="25" y2="25" stroke="{c['ink']}" stroke-width="1"/>
<text x="24" y="52" font-family="{SERIF}" font-size="20" font-weight="700" fill="{c['ink']}">moe-lab</text>
<text x="576" y="52" text-anchor="end" font-family="{SANS}" font-size="12" letter-spacing="1.2" fill="{c['mute']}">ISSUE 01  \u00b7  {long_date(date).upper()}</text>
<line x1="24" x2="576" y1="64" y2="64" stroke="{c['ink']}" stroke-width="1"/>
<text x="24" y="128" font-family="{SERIF}" font-size="58" font-weight="600" letter-spacing="-1.5" fill="{c['ink']}">One Becomes <tspan font-style="italic" font-weight="400">Many</tspan></text>
<text x="24" y="166" font-family="{SERIF}" font-size="20" font-style="italic" fill="{c['mute']}">A dense GPT, cut open and rebuilt as experts</text>
<text x="24" y="192" font-family="{SERIF}" font-size="20" font-style="italic" fill="{c['mute']}">seven ways, then balanced, grown and dissected.</text>
<text x="24" y="236" font-family="{SANS}" font-size="11" letter-spacing="1.1" fill="{c['mute']}">A RESEARCH FEATURE ON</text>
<text x="24" y="252" font-family="{SANS}" font-size="11" letter-spacing="1.1" fill="{c['mute']}">MIXTURE-OF-EXPERTS</text>
<g fill="{c['acc']}">{squares}</g>
<line x1="24" x2="576" y1="266" y2="266" stroke="{c['ink']}" stroke-width="1"/></svg>
'''


def stats_narrow(c):
    """Phone variant: the four numbers as a 2 x 2 grid, captions at 17 px of a 600 px canvas."""
    cells = ''
    for i, (v, l) in enumerate(STATS):
        x, y = 24 + (i % 2) * 290, 16 + (i // 2) * 160
        words, lines, cur = l.split(), [], ''
        for w in words:
            if len(cur) + len(w) > 25:
                lines.append(cur); cur = w
            else:
                cur = (cur + ' ' + w).strip()
        lines.append(cur)
        txt = ''.join(f'<text x="{x}" y="{y + 84 + 22 * k}" font-family="{SANS}" font-size="17" fill="{c["mute"]}">{t}</text>' for k, t in enumerate(lines))
        sep = f'<line x1="{x - 14}" x2="{x - 14}" y1="{y + 8}" y2="{y + 140}" stroke="{c["rule"]}"/>' if i % 2 else ''
        cells += f'{sep}<text x="{x}" y="{y + 54}" font-family="{SERIF}" font-size="50" font-weight="500" letter-spacing="-1" fill="{c["ink"]}">{v}</text>{txt}'
    alt = '; '.join(f'{v}: {l}' for v, l in STATS)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 340" role="img" aria-labelledby="t"><title id="t">Headline numbers. {alt}</title>
<rect width="600" height="340" fill="{c['bg']}"/>
<line x1="24" x2="576" y1="10" y2="10" stroke="{c['ink']}"/><line x1="24" x2="576" y1="172" y2="172" stroke="{c['rule']}"/><line x1="24" x2="576" y1="332" y2="332" stroke="{c['rule']}"/>{cells}</svg>
'''


def divider(c):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 36" role="img" aria-label="chapter break"><rect width="1200" height="36" fill="{c['bg']}"/>
<line x1="40" x2="560" y1="18" y2="18" stroke="{c['rule']}"/><line x1="640" x2="1160" y1="18" y2="18" stroke="{c['rule']}"/>
<path d="M600 10l8 8-8 8-8-8z" fill="{c['acc']}"/><circle cx="574" cy="18" r="2" fill="{c['ink']}"/><circle cx="626" cy="18" r="2" fill="{c['ink']}"/></svg>
'''


def main():
    date = ISSUE_DATE
    if '--date' in sys.argv:
        date = sys.argv[sys.argv.index('--date') + 1]
        if date == 'git':
            date = subprocess.run(['git', 'log', '-1', '--format=%cs'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = {}
    for th, c in PAL.items():
        files[f'masthead-{th}.svg'] = masthead(c, date)
        files[f'stats-{th}.svg'] = stats(c)
        files[f'masthead-narrow-{th}.svg'] = masthead_narrow(c, date)
        files[f'stats-narrow-{th}.svg'] = stats_narrow(c)
        files[f'divider-{th}.svg'] = divider(c)
    if '--check' in sys.argv:   # exit 1 if a committed file differs from what the generator writes
        stale = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text(encoding='utf-8') != t]
        print('stale: ' + ', '.join(stale) if stale else 'art ok')
        sys.exit(1 if stale else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    for n, t in files.items():
        (OUT / n).write_text(t, encoding='utf-8')


if __name__ == '__main__':
    main()
