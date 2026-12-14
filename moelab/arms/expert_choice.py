"""Expert-choice routing (Expert Choice, 2202.09368; issue #11): in training every expert takes its top-c tokens, so load is
exactly even with no balance loss; evaluation is token-choice top-k of the same scores (causal).  Same recipe as the softmax
``bal-aux-1e-3`` baselines (and as ``rt-sinkhorn``): softmax scores, no balance loss.  Capacity factor 1 keeps the compute of
top-8; 2 doubles the expert compute per token (the paper's EC-CF2), so compare it to cf1 and to the baselines with that in mind."""
from ..experiments import _bal


def runs():
    out = {}
    for cf in (1, 2):
        for seed in (0, 1):
            n = f'ec-cf{cf}' + ('' if seed == 0 else f'-s{seed}')
            extra = {'seed': seed} if seed else {}
            out[n] = _bal(n, router='expert_choice', ec_capacity=float(cf), score='softmax', balance='none', seq_aux=0.0, **extra)
    return out


def waves():
    return {'ec': list(runs())}
