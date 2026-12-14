"""Estimate what a run will cost before it is launched, and refuse the ones that should not run.

    python tools/cost_guard.py NAME [--max-usd 5] [--profile full] [--tokens N] [--volume moe-lab-data [--require-volume]]

USD = tokens / tok_per_s * 3.95 / 3600 * 1.3   (H100 price, 30% margin for evaluation and start-up).
tok_per_s is measured on the closest existing result (same ffn, then nearest expert shape and balancing), or 50,000.
Refuses (exit 1) if NAME already has a result (store.cached would hand back the old one) or the estimate is above
--max-usd.  "Has a result" means a file in results/<profile> of the repo and, with --volume, also on that Modal volume (a run
finished on Modal but not yet pulled into the repo is invisible to the repo check and would be trained again, and paid for
again).  Without --require-volume a volume that cannot be read (no Modal install or login) only prints a warning; with it the
guard refuses, which is what the manual workflow uses.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRICE, MARGIN, FALLBACK = 3.95, 1.3, 50_000
SHAPE = ('ffn', 'n_experts', 'top_k', 'd_expert', 'd_shared', 'd_ff', 'balance', 'capacity_factor', 'recompute')


def distance(a, b):
    return sum(a.get(k) != b.get(k) for k in SHAPE)


def closest_tok_per_s(cfg, results):
    """results: [(cfg, tok_per_s)].  Nearest by shape; ties go to the first."""
    best = None
    for c, t in results:
        if t and (best is None or distance(cfg, c) < best[0]):
            best = (distance(cfg, c), t)
    return best[1] if best else FALLBACK


_SLOWDOWN = {}


def mtp_slowdown(cfg):
    """Analytic training-FLOP ratio of a run with MTP heads to the same run without (1.0 when mtp_depth is 0): from
    ``GPT.counts()['flops_per_token_train'] / ['flops_per_token']``.  Wall time need not scale with FLOPs; this is the estimate."""
    if not cfg.get('mtp_depth'):
        return 1.0
    from moelab.model import GPT
    from moelab.train import model_cfg
    mc = model_cfg(cfg)
    key = json.dumps(mc.asdict(), sort_keys=True)
    if key not in _SLOWDOWN:                                   # building the 140M-parameter model takes seconds: once per shape
        n = GPT(mc).counts()
        _SLOWDOWN[key] = n['flops_per_token_train'] / n['flops_per_token']
    return _SLOWDOWN[key]


def estimate_usd(tokens, tok_per_s):
    return tokens / tok_per_s * PRICE / 3600 * MARGIN


def load_results(d):
    out = []
    for p in sorted(Path(d).glob('run_*.json')):
        r = json.loads(p.read_text())
        out.append((r['cfg'], r.get('tok_per_s')))
    return out


class NoResultsDir(Exception):
    """The volume exists but has no results directory for the profile yet: nothing has been trained there."""


def list_modal_volume(volume, path):
    """File paths under ``path`` of the Modal volume ``volume`` (the SDK's listdir; needs `pip install modal` and a login).
    A missing DIRECTORY on a reachable volume raises NoResultsDir (no results yet); a missing volume, no login or any other
    error propagates, so the caller can tell the two apart."""
    import modal
    vol = modal.Volume.from_name(volume)
    try:
        return [e.path for e in vol.listdir(path)]
    except Exception as e:
        if type(e).__name__ != 'NotFoundError' and not isinstance(e, FileNotFoundError):
            raise
        vol.listdir('/')          # raises (and propagates) if it was the volume that was not found
        raise NoResultsDir(path) from e


def volume_has_result(name, volume, profile, lister=None):
    """True if results/<profile>/run_<name>.json exists on the volume (MOELAB_RESULTS=/vol/results, see tools/modal_app.py).
    ``lister(volume, directory)`` returns the paths found there; any error it raises propagates to the caller."""
    try:
        found = (lister or list_modal_volume)(volume, f'/results/{profile}')
    except NoResultsDir:
        return False
    return any(Path(p).name == f'run_{name}.json' for p in found)


USAGE = 'usage: cost_guard.py NAME [--max-usd N] [--profile P] [--tokens N] [--volume NAME [--require-volume]]'


def main(argv):
    if not argv or argv[0].startswith('--'):
        print(f'ERROR: a run NAME is the first argument\n{USAGE}')
        return 2

    def opt(k, d):
        if k not in argv:
            return d
        i = argv.index(k)
        if i + 1 >= len(argv) or argv[i + 1].startswith('--'):
            raise ValueError(f'{k} needs a value')
        return argv[i + 1]
    name = argv[0]
    try:
        profile, max_usd = opt('--profile', 'full'), float(opt('--max-usd', 5))
        volume, tokens_arg = opt('--volume', None), opt('--tokens', None)
        tokens_arg = int(tokens_arg) if tokens_arg is not None else None
    except ValueError as e:
        print(f'ERROR: {e}\n{USAGE}')
        return 2
    if '--require-volume' in argv and not volume:
        print(f'ERROR: --require-volume needs --volume NAME\n{USAGE}')
        return 2
    from moelab import experiments
    from moelab.train import full_cfg
    rdir = ROOT / 'results' / profile
    if (rdir / f'run_{name}.json').exists():
        print(f'REFUSED: {name} already has a result (reusing a run name returns the old result); pick a new name')
        return 1
    runs = experiments.all_runs()
    if name not in runs:
        print(f'REFUSED: unknown run {name!r}')
        return 1
    if volume:
        try:
            on_volume = volume_has_result(name, volume, profile)
        except Exception as e:      # no modal, no login, no such volume or directory: say so, never pass silently when required
            if '--require-volume' in argv:
                print(f'REFUSED: cannot read Modal volume {volume!r} ({type(e).__name__}: {e}), so a finished run there cannot be ruled out')
                return 1
            print(f'WARNING: Modal volume {volume!r} not checked ({type(e).__name__}: {e}); only the repo results were consulted')
        else:
            if on_volume:
                print(f'REFUSED: {name} already has a result on the Modal volume {volume!r} (pull it instead of training again)')
                return 1
    cfg = full_cfg(runs[name])
    tokens = tokens_arg if tokens_arg is not None else int(cfg['tokens'])
    tps = closest_tok_per_s(cfg, load_results(rdir)) / mtp_slowdown(cfg)
    usd = estimate_usd(tokens, tps)
    print(f'{name}: {tokens:,} tokens at {tps:,.0f} tok/s -> ${usd:.2f} (limit ${max_usd:.2f})')
    if usd > max_usd:
        print('REFUSED: estimate above --max-usd')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
