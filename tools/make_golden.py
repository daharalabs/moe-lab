"""Regenerate tests/golden/bias_trace.json  (only via `make golden`).

A 5-step float64 CPU trace of one bias-balanced MoE layer on fixed inputs: per step the bias vector and MaxVio.

Provenance: first generated on 2026-12-09 (commit 215bd81) on the owner's Mac, CPU, float64.  Regression CI reproduces it
on Linux in three Python versions, so the numbers do not depend on the platform in practice.  The bias moves in steps of
``bias_gamma`` (0.01) and MaxVio is a ratio of integer counts, so the trace is discrete: the only way another platform can
differ is a routing TIE, a token whose k-th and (k+1)-th selection scores are so close that another BLAS or top-k tie rule
picks the other expert.  That would show as a whole 0.01 step or a changed count, never as 1e-8 noise.  The test
``test_golden_trace_has_no_routing_near_ties`` checks the margin is large (smallest gap 7.5e-5 on the generating machine,
against float64 rounding of about 1e-16); if it ever fails, the trace needs regenerating on purpose, not a looser tolerance.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moelab.moe import MoE, MoECfg  # noqa: E402

OUT = ROOT / 'tests' / 'golden' / 'bias_trace.json'


def trace():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        m = MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8, balance='bias', bias_gamma=1e-2, seq_aux=0.0,
                           router_init=0.5), 1)
        g = torch.Generator().manual_seed(1)
        out = []
        for _ in range(5):
            m(torch.randn(2, 16, 16, generator=g))
            st = m.read_stats()
            m.update_bias()
            out.append({'maxvio': round(float(st['maxvio']), 10), 'bias': [round(v, 10) for v in m.bias.tolist()]})
        return out
    finally:
        torch.set_default_dtype(prev)


if __name__ == '__main__':
    OUT.write_text(json.dumps(trace(), indent=1) + '\n')
    print(f'wrote {OUT}')
