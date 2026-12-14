"""StableMoE router freeze (2204.08396) and multi-token prediction (DeepSeek-V3 section 2.2), issue #16.

Every arm is the ``bal-bias`` recipe (30M tokens, sigmoid scores, auxiliary-loss-free bias balancing, no sequence aux
loss) plus one switch, so the comparison baselines on main are ``bal-bias`` / ``bal-bias-s1``.  ``stable-ctl*`` re-runs the
recipe unchanged with ``track_churn`` on, so the control has a routing-fluctuation curve of its own (it is also a
reproducibility check against ``bal-bias``).  Freeze points are 20% and 50% of the run; the first is after the warm-up.
MTP arms vary depth (1, 2) and loss weight (0.3, 0.1).  Two seeds each.
"""
from ..experiments import S, _bal

BASE = dict(balance='bias', seq_aux=0.0, track_churn=True)
FREEZE = {'stable-f6m': 6_000_000, 'stable-f15m': 15_000_000}
# mtp_ce_chunk: each head adds one batch x seq x vocab fp32 logits tensor (32 x 1,024 x 50,304 x 4 B = 6.15 GiB) to what
# backward must keep; bal-bias peaked at 55.2 GiB of 80, and two unchunked heads would add 12.3 GiB plus the gradient of one
# logits tensor.  Only the heads' loss is chunked (checkpointed 4,096-row slices, as the 128/256-expert arms do for the whole
# loss), so the main loss runs exactly as in the control; the price is one extra logits matmul per head in backward.
MTP = {'mtp-d1': dict(mtp_depth=1, mtp_weight=0.3, mtp_ce_chunk=4096),
       'mtp-d2': dict(mtp_depth=2, mtp_weight=0.3, mtp_ce_chunk=4096),
       'mtp-d1-w01': dict(mtp_depth=1, mtp_weight=0.1, mtp_ce_chunk=4096)}


def _two_seeds(name, **kw):
    return {name: _bal(name, **BASE, **kw), f'{name}-s1': _bal(f'{name}-s1', **BASE, seed=1, **kw)}


def runs():
    out = _two_seeds('stable-ctl')
    for n, tok in FREEZE.items():
        out.update(_two_seeds(n, router_freeze_tokens=S(tok)))
    for n, kw in MTP.items():
        out.update(_two_seeds(n, **kw))
    return out


def waves():
    return {'stablemoe': ['stable-ctl', 'stable-ctl-s1'] + [f'{n}{s}' for n in FREEZE for s in ('', '-s1')],
            'mtp': [f'{n}{s}' for n in MTP for s in ('', '-s1')]}
