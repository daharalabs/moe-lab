"""Mixture-of-Depths arms (issue #14, moelab/mod.py).

Issue arms (30M tokens each, two seeds):

    mod-c125, mod-c125-s1          dense FFN, every other block (1, 3, ..., 11) processes the top 12.5% of tokens
    mod-moe-c125, mod-moe-c125-s1  the same with the 64 x 128 top-8 MoE in every block (a MoD block routes its 128 chosen
                                   tokens per sequence to experts)
Their equal-token baselines already exist: ``bal-dense`` (+ ``mod-ref-dense-s1``, the second seed it lacks) and
``bal-bias-seq`` / ``bal-bias-seq-s1`` (the default balancer recipe).

Equal-FLOPs baselines: a MoD run costs fewer FLOPs per token, so the same recipe without MoD is also trained on
``tokens x FLOPs(MoD) / FLOPs(baseline)`` tokens (its own full schedule): ``mod-fm-dense(-s1)``, ``mod-fm-moe(-s1)``.
The token counts come from ``GPT.counts()['flops_per_token']`` of the two models, not from a table.
"""
import torch

from ..experiments import _bal, _cfg

MOD = dict(mod_capacity=0.125, mod_every=2)
TOKENS, STEP = 30_000_000, 65_536            # token counts are rounded down to a multiple of two training steps


def _dense(name, tokens=TOKENS, **kw):
    return _cfg(name=name, ffn='dense', t0=0, tokens=tokens, horizon=tokens, samples=False, eval_every=1_500_000, **kw)


def _moe(name, tokens=TOKENS, **kw):
    # no routing trace: a MoD block's experts see only the chosen tokens, so the fixed probe batch has a different shape
    return _bal(name, tokens=tokens, horizon=tokens, trace=False, **kw)


def flop_matched_tokens(moe: bool) -> int:
    """30M x FLOPs/token(MoD model) / FLOPs/token(same model without MoD), from GPT.counts() on the active profile."""
    from ..model import GPT
    from ..train import full_cfg, model_cfg
    base = _moe('x') if moe else _dense('x')
    with torch.device('meta'):
        f = [GPT(model_cfg(full_cfg(dict(base, **kw)))).counts()['flops_per_token'] for kw in ({}, MOD)]
    return int(TOKENS * f[1] / f[0]) // STEP * STEP


def runs():
    out = {}
    for sfx, seed in (('', 0), ('-s1', 1)):
        out[f'mod-c125{sfx}'] = _dense(f'mod-c125{sfx}', seed=seed, **MOD)
        out[f'mod-moe-c125{sfx}'] = _moe(f'mod-moe-c125{sfx}', seed=seed, **MOD)
        out[f'mod-fm-dense{sfx}'] = _dense(f'mod-fm-dense{sfx}', flop_matched_tokens(False), seed=seed)
        out[f'mod-fm-moe{sfx}'] = _moe(f'mod-fm-moe{sfx}', flop_matched_tokens(True), seed=seed)
    out['mod-ref-dense-s1'] = _dense('mod-ref-dense-s1', seed=1)
    return out


def waves():
    return {'mod': ['mod-c125', 'mod-c125-s1', 'mod-moe-c125', 'mod-moe-c125-s1'],
            'mod-refs': ['mod-ref-dense-s1', 'mod-fm-dense', 'mod-fm-dense-s1', 'mod-fm-moe', 'mod-fm-moe-s1']}
