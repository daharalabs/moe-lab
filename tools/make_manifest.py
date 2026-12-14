"""results/MANIFEST.sha256: the sha256 of every published result, log and figure.

    python tools/make_manifest.py            write (only ever adds lines; refuses to change or drop one)
    python tools/make_manifest.py --check    exit 1 if a listed file changed or disappeared (additions are fine)
    python tools/make_manifest.py --check-base REF
                                             exit 1 if the manifest itself lost or changed a line that REF has (append-only);
                                             exit 2 if REF's manifest cannot be read.  CI runs this on pull requests.

The manifest is the immutability contract for published numbers: new files may be added, listed ones never change.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'results' / 'MANIFEST.sha256'
DIRS = ('results/full', 'logs/full', 'figures')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def current():
    return {str(p.relative_to(ROOT)): sha(p) for d in DIRS for p in sorted((ROOT / d).rglob('*')) if p.is_file()}


def listed():
    out = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            if line.strip():
                h, name = line.split('  ', 1)
                out[name] = h
    return out


def verify():
    """Problems with the listed files: changed or missing.  New files are not a problem."""
    cur, bad = current(), []
    for name, h in listed().items():
        if name not in cur:
            bad.append(f'removed: {name}')
        elif cur[name] != h:
            bad.append(f'modified: {name}')
    return bad


def parse(text):
    return {line.split('  ', 1)[1]: line.split('  ', 1)[0] for line in text.splitlines() if line.strip()}


def base_listed(ref):
    """The manifest as it is at git ref ``ref``.  Raises RuntimeError if git cannot give it (an empty answer would let any edit pass)."""
    r = subprocess.run(['git', 'show', f'{ref}:{MANIFEST.relative_to(ROOT)}'], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'cannot read the manifest at {ref!r}: {r.stderr.strip() or "git show failed"}')
    return parse(r.stdout)


def append_only(base, now=None):
    """Problems with the manifest relative to ``base`` (dict name -> hash): a line dropped or a hash changed.  Added lines are fine.
    Without this a pull request could edit a result file and its manifest line together and pass ``--check``."""
    now = listed() if now is None else now
    bad = []
    for name, h in base.items():
        if name not in now:
            bad.append(f'dropped from the manifest: {name}')
        elif now[name] != h:
            bad.append(f'hash changed in the manifest: {name}')
    return bad


def write():
    bad = verify()
    if bad:
        sys.exit('refusing to rewrite the manifest:\n' + '\n'.join(bad))
    merged = {**current(), **listed()}
    MANIFEST.write_text(''.join(f'{h}  {n}\n' for n, h in sorted(merged.items())))
    print(f'{MANIFEST.relative_to(ROOT)}: {len(merged)} files')


if __name__ == '__main__':
    if '--check-base' in sys.argv:
        i = sys.argv.index('--check-base')
        if i + 1 >= len(sys.argv) or sys.argv[i + 1].startswith('--'):
            print('ERROR: --check-base needs a git ref\nusage: make_manifest.py --check-base REF')
            sys.exit(2)
        try:
            bad = append_only(base_listed(sys.argv[i + 1]))
        except RuntimeError as e:
            print(f'ERROR: {e}')
            sys.exit(2)
        print('\n'.join(bad) or 'manifest is append-only against the base')
        sys.exit(1 if bad else 0)
    if '--check' in sys.argv:
        bad = verify()
        print('\n'.join(bad) or f'manifest ok ({len(listed())} files)')
        sys.exit(1 if bad else 0)
    write()
