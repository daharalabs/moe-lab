"""Shared registry helpers for the moe-lab skill scripts (CPU only; never imports modal)."""
import ast
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# question, issue, docs/learn page for each wave; waves without an entry are listed with "-"
INFO = {
    'dense': ('Dense baselines for every comparison (two seeds, 50M and 100M tokens, wide variant).', '', ''),
    'seam': ('Which dense-to-MoE conversion (copy, slice, partition, drop, shared) survives the 50M-token seam?', '',
             '03-upcycling-and-growth.md'),
    'balance': ('Aux loss vs bias balancing, scoring, capacity and router precision at 30M tokens.', '',
                '02-load-balancing.md'),
    'lr': ('Do the conversions change at other peak learning rates?', '', '03-upcycling-and-growth.md'),
    'balance-seeds': ('Second seeds for the main balancers.', '', '02-load-balancing.md'),
    'stageA': ('The grown-model stage A run.', '', '03-upcycling-and-growth.md'),
    'growth': ('Growing experts: clone, drop, noise variants.', '', '03-upcycling-and-growth.md'),
    'gb': ('Does counting the balance loss over the last W forward passes help?', '8', 'global-batch-balancing.md'),
    'group': ('Does limiting each token to m groups of experts cost quality?', '9', 'group-limited-routing.md'),
    'hash': ('Does a fixed token-id hash route as well as a learned router?', '', 'hash-routing.md'),
    'mod': ('Mixture-of-Depths: does processing 12.5% of the tokens in every other block keep the loss?', '14',
            'mixture-of-depths.md'),
    'mod-refs': ('Mixture-of-Depths baselines: a second dense seed and FLOP-matched dense / MoE runs.', '14',
                 'mixture-of-depths.md'),
    'muon': ('Muon vs AdamW at tier-0 with the same recipe.', '22', 'muon.md'),
    'ec': ('Expert choice in training, token-choice top-k at evaluation: does the causal eval path keep the quality?', '11',
           'expert-choice.md'),
    'ec-ctl': ('Controls for expert choice: token choice with raw softmax gates at top-8 and at top-16 (compute-matched to capacity factor 2).', '11',
               'expert-choice.md'),
    'router-numerics': ('Do renormalisation, routed scale, logit soft-capping, input/logit normalisation or a bf16 router move loss?', '21',
                        'router-numerics.md'),
    'shootout': ('Which balancer wins: quantile, linear-step bias, sigmoid+aux, softmax+z-loss, forced-even?', '20',
                 'balancer-shootout.md'),
    'relu': ('Does ReLU routing with an adaptive L1 sparsity controller match top-k at the same average active experts?', '15',
             'soft-moe-and-remoe.md'),
    'gran': ('Expert granularity at fixed active parameters.', '', 'expert-granularity.md'),
    'shared': ('How many shared experts?', '', 'shared-experts.md'),
    'densefirst': ('How many leading layers should stay dense?', '', 'dense-first-layers.md'),
    'monitor': ('What do the extra monitoring metrics read on the reference recipe and on forced-uniform routing?', '23',
                'monitoring-metrics.md'),
    'stablemoe': ('Does freezing the router after N tokens cut routing fluctuation without costing quality?', '16',
                  'stablemoe-and-mtp.md'),
    'mtp': ('Does an auxiliary multi-token-prediction loss help the main next-token loss?', '16', 'stablemoe-and-mtp.md'),
}


def modal_waves():
    """tools/modal_app.WAVES, read statically so modal need not be installed."""
    tree = ast.parse((ROOT / 'tools' / 'modal_app.py').read_text(encoding='utf-8'))
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'WAVES':
            return ast.literal_eval(n.value)
    raise RuntimeError('WAVES not found in tools/modal_app.py')


def waves():
    from moelab import arms
    out = {k: list(v) for k, v in modal_waves().items()}
    for k, v in arms.waves().items():
        if k in out:
            raise ValueError(f'duplicate wave {k!r}')
        out[k] = list(v)
    return out


def all_runs():
    from moelab import experiments
    runs = dict(experiments.all_runs())
    for b in ('up-copy', 'up-copy-switch', 'up-slice', 'up-partition', 'up-drop', 'up-shared'):
        runs.update(experiments.seed_runs(b))
    return runs


def results_dir(profile='full'):
    return Path(os.environ.get('MOELAB_RESULTS', ROOT / 'results')) / profile


def estimate(names, profile='full'):
    """(total_usd, tokens, unknown_names).  Uses tools/cost_guard's price and nearest measured tok/s."""
    from tools import cost_guard as cg
    from moelab.train import full_cfg
    runs, done = all_runs(), cg.load_results(ROOT / 'results' / profile)
    usd, tokens, unknown = 0.0, 0, []
    for n in names:
        if n not in runs:
            unknown.append(n)
            continue
        cfg = full_cfg(runs[n])
        usd += cg.estimate_usd(cfg['tokens'], cg.closest_tok_per_s(cfg, done) / cg.mtp_slowdown(cfg))
        tokens += cfg['tokens']
    return usd, tokens, unknown
