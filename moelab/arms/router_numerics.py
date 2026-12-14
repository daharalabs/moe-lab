"""Router numerics (issue #21): renormalisation, routed scale, logit soft-capping, router-input and gating-logit
normalisation, and a bf16 router, each against the same baseline recipe, seeds 0 and 1.

Baseline: ``bal-bias`` (sigmoid scores, sign-update bias, no auxiliary loss, fp32 router, renormalised top-8,
route_scale 1) and its second seed ``bal-bias-s1``; both already have results, so they are not repeated here.
Each arm below changes exactly one option.  ``seed`` changes initialisation only (the data order is fixed).
The fp32-versus-bf16 flip-rate probe is a separate monitoring tool (#23); this module only defines the options."""
from ..experiments import _bal

# arm name -> the one option it changes
OPTIONS = {
    'rn-nonorm': {'norm_topk': False},                 # keep the raw sigmoid scores instead of renormalising the top-8
    'rn-scale-0p5': {'route_scale': 0.5},              # routed scale: below 1 ...
    'rn-scale-2p83': {'route_scale': 2.83},            # ... about sqrt(k) = 2.83 (DeepSeek-V3 ships 2.5 at k = 8) ...
    'rn-scale-8': {'route_scale': 8.0},                # ... and k = 8
    'rn-softcap-3': {'router_softcap': 3.0},           # binds only if top-k logits exceed about 2; may come out as a null (Grok's 30 bites far later)
    'rn-innorm': {'router_in_norm': True},             # router sees RMS-normalised x
    'rn-lognorm': {'logit_norm': 1.0},                 # logits standardised over the 64 experts; the unit scale is our choice, not a published value
    'rn-bf16': {'router_fp32': False},                 # router matmul and score in bf16
}


def runs():
    out = {}
    for name, opt in OPTIONS.items():
        for seed in (0, 1):
            n = name + ('' if seed == 0 else f'-s{seed}')
            # save='': no checkpoint is needed, as in the sibling arms
            out[n] = _bal(n, balance='bias', seq_aux=0.0, save='', **opt, **({'seed': seed} if seed else {}))
    return out


def waves():
    return {'router-numerics': list(runs())}
