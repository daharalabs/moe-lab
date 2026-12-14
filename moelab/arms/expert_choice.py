"""Expert-choice routing (Expert Choice, 2202.09368; issue #11): in training every expert takes its top-c tokens, so load is
exactly even with no balance loss; evaluation is token-choice top-k of the same scores (causal).

Gate weights.  Expert choice uses the RAW softmax score of each (token, expert) pair as the gate (``norm_topk`` is ignored, so
the arms store ``norm_topk=False``).  The softmax baselines ``bal-aux-1e-3(-s1)`` renormalise the kept scores to sum to 1 per
token, so they are NOT the same recipe: with 64 experts the raw top-8 scores sum to roughly 0.1 to 0.3 instead of 1, a
several-fold smaller FFN output scale.  The controls below separate that effect from the choice of selection:

    ec-cf1, ec-cf2      expert choice, capacity factor 1 (top-8 compute) and 2 (top-16 compute), raw gates; two seeds each
    ec-ctl-k8           token choice top-8, softmax + aux 1e-3, raw gates (norm_topk=False): the gate-convention control for ec-cf1
    ec-ctl-k16          token choice top-16, same recipe, raw gates: the compute-matched control for ec-cf2 (same expert
                        compute per token; 4x the (token, expert) copies of top-8, so recompute + chunked LM head as in the
                        gran arms with k >= 16)
Compare ec-cf1 with ec-ctl-k8 and ec-cf2 with ec-ctl-k16 for the selection effect; compare either control with
``bal-aux-1e-3`` for the gate-convention effect.  The controls keep no checkpoint (``save=''``)."""
from ..experiments import _bal

SEEDS = {'': 0, '-s1': 1}


def runs():
    out = {}
    ec = dict(router='expert_choice', score='softmax', balance='none', seq_aux=0.0, norm_topk=False)
    ctl = dict(score='softmax', balance='aux', aux_alpha=0.001, seq_aux=0.0, norm_topk=False)
    for suf, seed in SEEDS.items():
        extra = {'seed': seed} if seed else {}
        for cf in (1, 2):
            n = f'ec-cf{cf}{suf}'
            out[n] = _bal(n, ec_capacity=float(cf), **ec, **extra)
        out[f'ec-ctl-k8{suf}'] = _bal(f'ec-ctl-k8{suf}', save='', **ctl, **extra)
        out[f'ec-ctl-k16{suf}'] = _bal(f'ec-ctl-k16{suf}', top_k=16, recompute=True, ce_chunk=4096, save='', **ctl, **extra)
    return out


def waves():
    r = runs()
    return {'ec': [n for n in r if n.startswith('ec-cf')], 'ec-ctl': [n for n in r if n.startswith('ec-ctl')]}
