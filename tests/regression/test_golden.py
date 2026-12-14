import json
import re
import sys
from pathlib import Path

import pytest
import torch

from moelab import train
from moelab.model import GPT

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.regression


def counts(**kw):
    with torch.device('meta'):
        return GPT(train.model_cfg(train.full_cfg(kw))).counts()


def test_dense_parameter_counts():
    c = counts()
    assert 21.0e6 <= c['non_embedding_total'] <= 21.5e6
    assert c['total'] == c['active']


def test_moe_parameter_counts():
    c = counts(ffn='moe', n_experts=64, top_k=8, d_expert=128)
    assert round(c['total'] / 1e6, 1) == 139.9 and round(c['active'] / 1e6, 1) == 40.9
    assert round(counts(ffn='moe', n_experts=8, top_k=1, d_expert=1024)['total'] / 1e6, 1) == 139.7
    assert round(counts(ffn='moe', n_experts=60, top_k=4, d_expert=128, d_shared=512)['total'] / 1e6, 1) == 139.9
    assert round(counts(d_ff=8192)['total'] / 1e6, 1) == 139.7


def test_step0_seam_losses_match_readme():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    sec = readme.split('## 2 · The seam')[1].split('### What I learned')[0]     # the seam table
    checked = 0
    for line in sec.splitlines():
        m = re.match(r'\| `(up-[\w-]+)` \|[^|]*\| ([\d.]+) \|', line)
        if not m:
            continue
        name, quoted = m.groups()
        r = json.loads((ROOT / 'results' / 'full' / f'run_{name}.json').read_text())
        assert r['seam']['step'][0] == 0
        assert f"{r['seam']['val'][0]:.4f}" == quoted, name
        checked += 1
    assert checked >= 6


def test_bias_trace_matches_golden():
    sys.path.insert(0, str(ROOT / 'tools'))
    import make_golden
    gold = json.loads((ROOT / 'tests' / 'golden' / 'bias_trace.json').read_text())
    got = make_golden.trace()
    assert len(got) == len(gold) == 5
    for g, x in zip(gold, got):
        assert x['maxvio'] == pytest.approx(g['maxvio'], abs=1e-8)
        assert x['bias'] == pytest.approx(g['bias'], abs=1e-8)
    assert any(any(b != 0 for b in s['bias']) for s in got)      # the balancer actually moved


def test_golden_trace_has_no_routing_near_ties():
    """The golden trace is discrete (bias steps of gamma, integer-count MaxVio), so it can only differ across platforms through a
    routing tie.  Recompute the selection margin (k-th minus (k+1)-th score of sigmoid(logits) + bias) at every step of the trace."""
    import torch
    from moelab.moe import MoE, MoECfg
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        m = MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8, balance='bias', bias_gamma=1e-2, seq_aux=0.0, router_init=0.5), 1)
        g = torch.Generator().manual_seed(1)
        margins = []
        for _ in range(5):
            x = torch.randn(2, 16, 16, generator=g)
            sel = torch.sigmoid(torch.nn.functional.linear(x.reshape(-1, 16), m.router)) + m.bias
            top = sel.sort(-1, descending=True).values
            margins.append(float((top[:, 1] - top[:, 2]).min()))
            m(x)
            m.read_stats()
            m.update_bias()
    finally:
        torch.set_default_dtype(prev)
    assert min(margins) > 1e-6, margins      # measured 7.5e-5; float64 rounding is ~1e-16


def test_results_manifest_intact():
    sys.path.insert(0, str(ROOT / 'tools'))
    import make_manifest
    assert make_manifest.verify() == []
