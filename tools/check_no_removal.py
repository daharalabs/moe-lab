"""Nothing the README or the companion page already shows may disappear.

    python tools/check_no_removal.py [--base origin/main]

Compared with the base branch: README headings, README image links (figures/*.png|gif), and the section ids of
docs/findings.js (the methods of window.MOELAB_TEXT) must all still exist.  Additions are fine.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The repository moved in December 2026: a badge at the new address is the same image, not a removed one.
OLD_REPO, NEW_REPO = 'https://github.com/sourav-dhar/moe-lab/', 'https://github.com/daharalabs/moe-lab/'


def headings(md):
    return {re.sub(r'\s+', ' ', m.group(0)).strip() for m in re.finditer(r'^#{1,6} .+$', md, re.M)}


def images(md):
    md = md.replace(OLD_REPO, NEW_REPO)
    return set(re.findall(r'<img[^>]*src="([^"]+)"', md)) | set(re.findall(r'!\[[^\]]*\]\(([^)\s]+)', md))


def finding_ids(js):
    return set(re.findall(r'^    (\w+)\(.*?\) \{', js, re.M))


def removed(old, new):
    """{'headings': [...], 'images': [...], 'findings': [...]} that were in `old` but not in `new`."""
    (om, oj), (nm, nj) = old, new
    out = {'headings': headings(om) - headings(nm), 'images': images(om) - images(nm),
           'findings': finding_ids(oj) - finding_ids(nj)}
    return {k: sorted(v) for k, v in out.items() if v}


class BaseUnreadable(Exception):
    """The base ref or one of the compared files cannot be read from git."""


def git_show(ref, path):
    """Contents of ``path`` at ``ref``.  Raises BaseUnreadable when git cannot give it (unknown ref, shallow clone without the
    base, file absent there): returning '' would make every heading look new and the check pass without comparing anything."""
    r = subprocess.run(['git', 'show', f'{ref}:{path}'], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise BaseUnreadable(f'cannot read {path} at {ref!r}: {r.stderr.strip() or "git show failed"}')
    return r.stdout


if __name__ == '__main__':
    base = 'origin/main'
    if '--base' in sys.argv:
        i = sys.argv.index('--base')
        if i + 1 >= len(sys.argv) or sys.argv[i + 1].startswith('--'):
            print('ERROR: --base needs a git ref\nusage: check_no_removal.py [--base REF]')
            sys.exit(2)
        base = sys.argv[i + 1]
    try:
        old = (git_show(base, 'README.md'), git_show(base, 'docs/findings.js'))
    except BaseUnreadable as e:
        print(f'ERROR: {e}\nnothing was compared (is the base commit fetched? CI needs fetch-depth: 0)')
        sys.exit(2)
    new = ((ROOT / 'README.md').read_text(encoding='utf-8'), (ROOT / 'docs' / 'findings.js').read_text(encoding='utf-8'))
    gone = removed(old, new)
    for k, v in gone.items():
        print(f'removed {k}: ' + '; '.join(v))
    print('nothing removed' if not gone else '')
    sys.exit(1 if gone else 0)
