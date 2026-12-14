"""docs/GLOSSARY.md: every entry is complete, every path and function it cites exists, every worked example is recomputed
from the code, and docs/glossary.js (the companion page's data) is what the Markdown builds."""
import glob
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

import check_attribution  # noqa: E402
import export_phase2  # noqa: E402
import make_glossary as MG  # noqa: E402
import seed_noise  # noqa: E402

MD = (ROOT / 'docs' / 'GLOSSARY.md').read_text(encoding='utf-8')
DATA = MG.parse(MD)
E = {e['id']: e for e in DATA['entries']}
FIELDS = MG.FIELDS
PLANNED_OR_ILLUSTRATIVE = {'docs/PREREGISTRATION_seedwave.md',   # described as planned until it lands on main
                           'results/studies/new.json'}           # an illustrative file name in the immutability example
TOP = ('moelab', 'tools', 'tests', 'docs', 'results', 'logs', 'figures', 'papers', 'notebooks', 'references', '.github')


@pytest.fixture(autouse=True)
def float32():
    """tests/test_moe.py switches the default dtype to float64 at import time; the entries quote float32 values."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(old)


def text(slug, field=None):
    e = E[slug]
    return e['f'][FIELDS.index(field)] if field else ' '.join(e['f'])


def has(slug, *strings, field='Worked example'):
    t = text(slug, field).replace('\u2212', '-')                      # the entries use a real minus sign
    for s in strings:
        s = s.replace('\u2212', '-')
        assert s in t, f'{slug}: {s!r} not in the {field} paragraph'


def f4(x):
    return f'{float(x):.4f}'


# ------------------------------------------------------------------ structure
def test_every_entry_has_all_fields_in_order_and_nothing_is_empty():
    assert len(E) >= 100
    for e in DATA['entries']:
        assert len(e['f']) == len(FIELDS)
        for name, val in zip(FIELDS, e['f']):
            assert len(val) > 8, f"{e['term']}: empty {name}"
        assert len(e['f'][0].split('. ')) <= 3, f"{e['term']}: the plain-English definition should be 1-2 sentences"


def test_no_duplicate_terms():
    terms = [e['term'].lower() for e in DATA['entries']]
    assert len(terms) == len(set(terms))
    assert len({e['id'] for e in DATA['entries']}) == len(terms)


def test_required_topics_are_covered():
    need = ['moe-layer', 'expert', 'router-gate', 'top-k', 'softmax-vs-sigmoid-scoring', 'normalised-top-k-and-routed-scaling-factor',
            'shared-expert', 'fine-grained-experts', 'dense-vs-sparse', 'active-vs-total-parameters', 'non-embedding-parameters',
            'flops-per-token', 'upcycling', 'copy-upcycling', 'slice-upcycling', 'partition-upcycling', 'drop-upcycling',
            'shared-upcycling', 'the-seam-and-the-jump', 'exactness-at-the-seam', 'clone-families', 'growth', 'token-clock',
            'warmup-stable-decay-schedule', 'validation-loss-nats-per-token', 'perplexity', 'training-tokens', 'seed', 'seed-noise',
            'paired-vs-unpaired-comparison', 'pass-rule', 'mechanism-metric-2x-rule', 'inconclusive', 'power', 'seeds-needed-formula',
            'welch-95-percent-interval', 'pre-registered-equivalence-margin', 'maxvio', 'dead-experts', 'near-dead-experts',
            'router-entropy', 'first-choice-repeat-rate', 'load-balancing', 'auxiliary-loss-switch', 'global-batch-balancing',
            'sequence-level-balance-loss', 'aux-loss-free-bias-balancing', 'z-loss', 'router-precision-and-flip-rate',
            'capacity-factor-and-dropped-tokens', 'dropless', 'dispatch-backends', 'padding-factor', 'tokens-per-second', 'peak-gib',
            'step-time-breakdown', 'all-to-all', 'expert-parallelism-ep', 'data-parallel-dp', 'ep-size', 'expert-placement',
            'max-over-mean-load-and-imbalance-excess', 'hash-routing', 'sinkhorn-routing', 'expert-choice-routing',
            'quantile-balancing-lagged-vs-oracle', 'muon', 'newton-schulz-iteration', 'adamw', 'wanda-score', 'deletion-tuning',
            'full-fine-tuning', 'mutual-information-token-class-and-topic', 'specialisation', 'k-at-serving', 'routing-replay',
            'fp8-e4m3-and-block-scales', 'gpu-model-h100-and-h200', 'modal-and-cost-accounting', 'claims-checker', 'results-immutability',
            'recompute-activation-checkpointing', 'chunked-lm-head', 'overlap-all-to-all-and-compute', 'expert-pruning-reap-style-score-frequency-random']
    assert [s for s in need if s not in E] == []


def test_cheat_sheet_and_index_point_at_entries_and_readme_headings():
    assert len(DATA['cheat']) >= 20
    for r in DATA['cheat']:
        assert r['anchor'] in E, r
        assert r['meaning'] and r['better'] and r['where']
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    heads = {re.sub(r'\s+', ' ', m.group(1)).strip() for m in re.finditer(r'^#{1,6} (.+)$', readme, re.M)}
    listed = set()
    for row in DATA['index']:
        assert row['section'] in heads, f"index row {row['section']!r} is not a README heading"
        for t in row['terms']:
            assert t['anchor'] in E, t
            listed.add(t['anchor'])
    assert sorted(set(E) - listed) == [], 'every entry must appear in the index by where it is used'


def test_internal_links_resolve():
    bad = [(e['term'], a) for e in DATA['entries'] for a in re.findall(r'\]\(#([\w-]+)\)', ' '.join(e['f'])) if a not in E]
    assert bad == []
    assert not re.search(r'\]\(#', MD.split('## Metrics cheat-sheet')[0].replace('[Validation loss](#validation-loss-nats-per-token)', '')
                         .replace('[Seed noise](#seed-noise)', '').replace('[Pass rule](#pass-rule)', ''))


def _repo_tokens(s):
    for tok in re.findall(r'`([^`]+)`', s):
        tok = tok.split('::')[0].strip()
        if '<' in tok or ' ' in tok or '=' in tok or '(' in tok:
            continue
        if tok.split('/')[0] in TOP or tok in ('README.md', 'CONTRIBUTING.md'):
            yield tok


def test_every_referenced_path_exists():
    missing = []
    for e in DATA['entries']:
        for tok in _repo_tokens(' '.join(e['f'])):
            if tok not in PLANNED_OR_ILLUSTRATIVE and not glob.glob(str(ROOT / tok)):
                missing.append((e['term'], tok))
    assert missing == []


def test_code_field_names_a_file_and_a_function_that_exist():
    for e in DATA['entries']:
        code = text(e['id'], 'Code')
        if code.lower().startswith('none'):
            continue
        refs = re.findall(r'`([^`]+)`', code)
        assert refs, f"{e['term']}: Code field has no code reference"
        for r in refs:
            path, _, sym = r.partition('::')
            if '/' not in path:
                continue                                    # a constant or a note, not a path
            src = ROOT / path
            assert src.exists(), (e['term'], path)
            if sym:
                name = sym.split('.')[-1]
                assert re.search(rf'\b{re.escape(name)}\b', src.read_text(encoding='utf-8')), (e['term'], r)


def test_no_private_names_paths_or_attribution():
    assert '/Users/' not in MD and '/home/' not in MD and 'C:\\' not in MD
    assert not re.search(r'\b(ERA|TSAI)\b', MD)
    assert check_attribution.offending(MD) == []
    assert not re.search(r'sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|AKIA[0-9A-Z]{12}', MD)
    assert '$' not in MD, 'dollar signs can start math rendering on GitHub: write USD'


def test_glossary_js_is_fresh_and_parses_back():
    assert MG.build() == (ROOT / 'docs' / 'glossary.js').read_text(encoding='utf-8'), 'run `python tools/make_glossary.py`'
    import json
    js = (ROOT / 'docs' / 'glossary.js').read_text(encoding='utf-8')
    obj = json.loads(js[len('window.MOELAB_GLOSSARY = '):].rstrip().rstrip(';'))
    assert len(obj['entries']) == len(E) and obj['fields'] == FIELDS


# ------------------------------------------------------------------ worked examples, recomputed from the code
def layer(**kw):
    from moelab.moe import MoE, MoECfg
    base = dict(n_experts=4, top_k=2, d_expert=2, balance='none', seq_aux=0.0, router_init=0.0, score='softmax')
    m = MoE(2, MoECfg(**{**base, **kw}))
    return m


def route(m, logits):
    n = m.c.n_experts
    with torch.no_grad():
        m.router.zero_()
        m.router[:, 0] = torch.tensor(logits, dtype=torch.float32)[:n]
        return m.route(torch.tensor([[1.0, 0.0]]))


L4 = [2.0, 1.0, 0.0, -1.0]


def test_routing_examples():
    _, sc, idx, w = route(layer(), L4)
    assert idx.tolist() == [[0, 1]]
    has('moe-layer', *[f4(x) for x in sc[0]], f4(w[0, 0]), f4(w[0, 1]))
    has('softmax-vs-sigmoid-scoring', *[f4(x) for x in sc[0]], '0.7311, 0.2689')
    _, ss, idx2, w2 = route(layer(score='sigmoid'), L4)
    has('softmax-vs-sigmoid-scoring', *[f4(x) for x in ss[0]], f4(w2[0, 0]), f4(w2[0, 1]), f'{float(ss.sum()):.3f}')
    assert idx2.tolist() == [[0, 1]]
    w8 = route(layer(route_scale=8.0), L4)[3]
    has('normalised-top-k-and-routed-scaling-factor', f4(w8[0, 0]), f4(w8[0, 1]), '0.7311, 0.2689')
    wn = route(layer(norm_topk=False), L4)[3]
    has('normalised-top-k-and-routed-scaling-factor', f4(wn[0, 0]), f4(wn[0, 1]))
    m = layer()
    with torch.no_grad():
        m.bias.copy_(torch.tensor([-0.6, 0, 0, 0]))
    assert route_keep_bias(m, L4).tolist() == [[1, 2]]
    has('top-k', 'experts [0, 1]', 'experts [1, 2]', 'bias of [-0.6, 0, 0, 0]')


def route_keep_bias(m, logits):
    with torch.no_grad():
        m.router.zero_()
        m.router[:, 0] = torch.tensor(logits)
        return m.route(torch.tensor([[1.0, 0.0]]))[2]


def test_group_limited_example():
    from moelab.moe import MoE, MoECfg
    sc = torch.tensor([[.9, .15, .8, .1, .7, .05, .2, .1]])
    lg = torch.log(sc / (1 - sc))

    def mk(**kw):
        m = MoE(2, MoECfg(n_experts=8, top_k=3, d_expert=2, balance='none', seq_aux=0.0, router_init=0.0, score='sigmoid', **kw))
        with torch.no_grad():
            m.router.zero_()
            m.router[:, 0] = lg[0]
        return m
    x = torch.tensor([[1.0, 0.0]])
    assert mk().route(x)[2].tolist() == [[0, 2, 4]]
    assert mk(n_group=4, topk_group=2).route(x)[2].tolist() == [[0, 2, 1]]
    gsum = sc.view(4, 2).topk(2, dim=-1).values.sum(-1)
    assert [round(float(v), 2) for v in gsum] == [1.05, 0.9, 0.75, 0.3]
    has('group-limited-routing-and-gpus-per-token', '[0, 2, 4]', '[0, 2, 1]', '1.05', '0.9')


def test_parameter_arithmetic():
    from moelab import theory
    from moelab.model import GPT, ModelCfg
    from moelab.moe import MoE, MoECfg
    n = MoE(384, MoECfg()).n_params()
    assert (n['expert'], n['experts'], n['router'], n['total'], n['active']) == (147456, 9437184, 24576, 9461760, 1204224)
    has('expert', '147,456', '9,437,184', '1,179,648')
    has('active-vs-total-parameters', '9,437,184', '1,179,648', '9,461,760', '1,204,224')
    assert 3 * 384 * 1024 == 2 * 384 * 1536 == 1179648
    has('swiglu', '1,179,648')
    has('router-gate', '24,576', f'{100 * 24576 / 9437184:.2f}%')
    d = GPT(ModelCfg()).counts()
    m = GPT(ModelCfg(ffn='moe', moe=MoECfg())).counts()
    q = theory.counts()
    for s in ('40.56M', '139.95M', '40.85M'):
        assert s in text('dense-vs-sparse')
    assert (d['total'], m['total'], m['active']) == (40560000, 139945344, 40854912)
    assert f"{100 * m['active'] / m['total']:.0f}%" == '29%'
    has('dense-vs-sparse', '29%')
    has('active-vs-total-parameters', '139,945,344', '40,854,912', f"{q['total']:,}", f"{q['active']:,}")
    has('non-embedding-parameters', f"{d['embedding']:,}", f"{d['non_embedding_total']:,}", f"{m['non_embedding_total']:,}",
        f"{m['non_embedding_active']:,}", f"{m['non_embedding_total'] / m['non_embedding_active']:.1f}")
    has('flops-per-token', f"{d['flops_per_token']:,}", f"{m['flops_per_token']:,}", f"{q['flops_per_token'] / 1e9:.1f} GFLOP")
    has('training-state', f"{m['total'] * 16 / 2 ** 30:.3f}", f"{q['train_state_gib']:.2f}")
    assert math.comb(8, 1) == 8 and math.comb(64, 8) == 4426165368
    has('fine-grained-experts', '4,426,165,368')


def test_upcycling_examples():
    assert 19 % 8 == 3 and 19 // 8 == 2
    has('slice-upcycling', 'slice 19 mod 8 = 3', 'clone 19 // 8 = 2')
    assert 128 / 1024 == 1 / 8 and 64 / 8 == 8
    has('partition-upcycling', '128 / 1,024 = 1/8')
    assert round(0.5 * 128) == 64
    has('drop-upcycling', 'round(0.5 · 128) = 64')
    assert 512 + 4 * 128 == 1024 and (1024 // 2) // 128 == 4
    has('shared-upcycling', '512 + 4 · 128 = 1,024')
    assert f4(8.4994 - 4.4555) == '4.0439' and f4(4.8430 - 4.4555) == '0.3875'
    has('the-seam-and-the-jump', '8.4994 − 4.4555 = +4.0439', '4.8430 − 4.4555 = +0.3875')
    assert 1 * 4 + 1 == 5 and 16 * 4 == 64 and 8 // 4 == 2
    has('clone-families', '1 · 4 + 1')
    has('distinct-families-per-token', '8 / 4 = 2')
    has('growth', '16 experts × 4 clones = 64')
    assert 64 // 8 == 8
    has('upcycling', '64 / 8')
    assert 4.0308 - 4.0288 == pytest.approx(0.002)
    has('dense-control', '4.0308', '4.0288')


def test_schedule_and_loss_examples():
    from moelab.train import DEFAULTS, lr_at
    c = dict(DEFAULTS)
    assert lr_at(c, 1e6) == pytest.approx(1e-3, rel=1e-5) and lr_at(c, 50e6) == pytest.approx(2e-3)
    assert lr_at(c, 92.5e6) == pytest.approx(1.1e-3) and lr_at(c, 100e6) == pytest.approx(2e-4)
    assert lr_at(dict(c, t0=50e6), 50.5e6) == pytest.approx(1e-3, rel=1e-3)
    has('warmup-stable-decay-schedule', '1e-3', '2e-3', '1.1e-3', '2e-4', '50.5M')
    assert int(50e6 // (32 * 1024)) == 1525 and int(30e6 // (32 * 1024)) == 915
    has('token-clock', '1,525')
    has('training-tokens', '915', field='How it is calculated')
    assert f'{math.log(50304):.3f}' == '10.826' and f'{100 * math.exp(-4.4555):.2f}' == '1.16'
    has('validation-loss-nats-per-token', '10.826', '1.16%')
    assert f'{math.exp(2.1488):.2f}' == '8.57' and f'{math.exp(4.4555):.1f}' == '86.1'
    has('perplexity', '8.57', '86.1')
    has('delta-val', f'{4.347 - 4.657:.3f}')
    assert f"{4.6658 - 4.6393:+.4f}" == '+0.0265' and f"{4.6819 - 4.7265:+.4f}" == '-0.0446'
    has('paired-vs-unpaired-comparison', '+0.0265', '−0.0446')


def test_statistics_examples():
    d = [0.0873, -0.0092, 0.0283]
    assert f4(seed_noise.pooled_sd(d)) == '0.0377'
    has('seed-noise', '0.0377')
    has('seed-noise', '0.041', field='What it tells you')
    assert round(0.029 * math.sqrt(2), 3) == 0.041 and round(0.09 / 0.041, 1) == 2.2
    has('seed-noise', '2.2 SDs', field='What it tells you')
    v = export_phase2.loss_verdict
    assert (v(-0.310, -0.337), v(0.027, -0.045), v(0.236, 0.219)) == ('wins', 'inconclusive', 'loses')
    has('pass-rule', 'wins', 'inconclusive', 'loses', '−0.310', '+0.236')
    mech = export_phase2.mech
    r = mech([1.215, 1.707], [0.128, 0.151])
    assert r['counts'] and [round(x, 1) for x in r['ratio']] == [9.5, 11.3]
    r2 = mech([0.526, 0.495], [0.897, 0.811])
    assert not r2['counts'] and [round(x, 2) for x in r2['ratio']] == [0.59, 0.61]
    has('mechanism-metric-2x-rule', '9.5 / 11.3', '0.59 / 0.61')
    assert [round(100 * seed_noise.rule_power(0.029, x), 1) for x in (0.05, 0.09, 0.15)] == [2.7, 25.0, 86.2]
    has('power', '2.7%', '25%', '86%')
    s = seed_noise.seeds_needed
    assert [round(s(0.029, x), 1) for x in (0.05, 0.09, 0.03)] == [5.3, 1.6, 14.7]
    has('seeds-needed-formula', '5.3', '1.6', '14.7')
    has('pre-registered-equivalence-margin', '5.3', '1.6')


def test_welch_example():
    a, b = np.array([4.6067, 4.5974]), np.array([4.6393, 4.7265])
    D = b.mean() - a.mean()
    va, vb = a.var(ddof=1) / 2, b.var(ddof=1) / 2
    se = math.sqrt(va + vb)
    nu = (va + vb) ** 2 / (va ** 2 / 1 + vb ** 2 / 1)
    has('welch-95-percent-interval', f'D = {D:.4f}', f's = {se:.4f}', f'ν = {nu:.2f}')
    stats = pytest.importorskip('scipy.stats')
    t = stats.t.ppf(0.975, nu)
    has('welch-95-percent-interval', f't = {t:.2f}', f'{D - t * se:.3f}'.replace('-', '−'), f'{D + t * se:.3f}')


def test_routing_metric_examples():
    from moelab import theory
    from moelab.moe import MoE, MoECfg, _switch_loss
    assert theory.maxvio([40, 30, 20, 10]) == pytest.approx(0.6)
    m = MoE(2, MoECfg(n_experts=4, top_k=2, d_expert=2))
    m.log_counts.copy_(torch.tensor([40., 30., 20., 10.]))
    assert m.read_stats(reset=False)['maxvio'] == pytest.approx(0.6)
    m.log_counts.copy_(torch.tensor([0., 5., 3., 0.]))
    assert m.read_stats()['dead'] == 2
    has('maxvio', '(40 − 25) / 25 = 0.6')
    has('dead-experts', '2 dead')
    assert 32768 * 8 == 262144 and 262144 // 64 == 4096
    has('expert-load', '262,144', '4,096')
    p = np.array([.7, .1, .1, .1])
    H = float(-(p * np.log(p)).sum())
    assert (f4(math.log(4)), f4(H), f'{H / math.log(4):.3f}') == ('1.3863', '0.9404', '0.678')
    has('router-entropy', '1.3863', '0.9404', '0.678', f'{math.log(64):.3f}', f'{3.69 / math.log(64):.2f}')
    assert f'{math.log(2) / math.log(64):.3f}' == '0.167'
    has('in-sequence-expert-entropy', '0.167')
    assert (np.array([.5, .25, .25]) ** 2).sum() == 0.375
    has('first-choice-repeat-rate', '0.375')
    Pn = torch.tensor([[[.4, .3, .2, .1]] * 4])
    Pu, Pc = torch.full((1, 4, 4), .25), torch.tensor([[[1., 0, 0, 0]] * 4])
    a = float(_switch_loss(Pn, torch.tensor([[[0], [0], [1], [2]]]), 4, 1))
    b = float(_switch_loss(Pu, torch.tensor([[[0], [1], [2], [3]]]), 4, 1))
    c = float(_switch_loss(Pc, torch.zeros(1, 4, 1, dtype=torch.long), 4, 1))
    assert (round(a, 4), round(b, 4), round(c, 4)) == (1.3, 1.0, 4.0)
    has('auxiliary-loss-switch', '1.3', '1.0', '4.0', '0.0013')
    assert 32 // 4 == 8
    has('global-batch-balancing', '32 / 4 = 8')
    lg = torch.tensor([[1., 2., 3.]])
    lse = float(torch.logsumexp(lg, -1))
    assert (f4(lse), f'{lse ** 2:.3f}', f4(1e-3 * lse ** 2)) == ('3.4076', '11.612', '0.0116')
    has('z-loss', '3.4076', '11.612', '0.0116')
    assert math.sqrt(3 ** 2 + 4 ** 2) == 5
    has('router-gradient-norm', 'sqrt(3² + 4²) = 5')


def test_bias_update_example():
    for upd, want in (('sign', '[−0.001, +0.001, +0.001, +0.001]'), ('linear', '[−0.001, +0.0006, +0.0002, +0.0002]')):
        m = layer(balance='bias', bias_gamma=1e-3, bias_update=upd)
        m.step_counts.copy_(torch.tensor([10., 2., 4., 4.]))
        m.update_bias()
        got = '[' + ', '.join(f'{v:+.4g}'.replace('-', '−') for v in m.bias.tolist()) + ']'
        assert got == want, (upd, got)
    has('aux-loss-free-bias-balancing', '[−0.001, +0.001, +0.001, +0.001]', '[−1.0, +0.6, +0.2, +0.2]', '[−0.001, +0.0006, +0.0002, +0.0002]')


def test_capacity_and_dispatch_examples():
    from moelab import theory
    from moelab.dispatch_bench import bmm_effective, padding_factor
    assert math.ceil(8 * 2 / 4 * 1.0) == 4 and math.ceil(32768 * 8 / 64 * 1.25) == 5120
    counts, cap = [6, 4, 3, 3], 4
    dropped = sum(max(0, n - cap) for n in counts)
    assert dropped == 2 and dropped / 16 == 0.125
    has('capacity-factor-and-dropped-tokens', 'ceil(8 · 2 / 4 · 1.0) = 4', '[6, 4, 3, 3]', '12.5%', '5,120')
    assert 'math.ceil' in (ROOT / 'moelab' / 'moe.py').read_text() and 'math.floor' in (ROOT / 'moelab' / 'theory.py').read_text()
    assert theory.capacity(10, 1, 4, 1.0) == 2 and math.ceil(10 * 1 / 4 * 1.0) == 3
    assert padding_factor([100, 50, 30, 20], 'bmm') == pytest.approx(5.12) and bmm_effective([100, 50, 30, 20]) == 'bmm'
    assert bmm_effective([100, 0, 0, 0]) == 'loop' and padding_factor([100, 0, 0, 0], 'bmm') == 1.0
    has('padding-factor', '4 · 256 / 200 = 5.12', '[100, 0, 0, 0]', '1.0')
    assert 32768 // 4096 == 8
    has('chunked-lm-head', '8 chunks')
    assert f'{32768 / 0.26:,.0f}' == '126,031'
    has('tokens-per-second', '126,031')


def test_quantile_sinkhorn_hash_examples():
    from moelab.moe import MoE, MoECfg, quantile_bias, sinkhorn_balance
    Q = torch.tensor([[.9, .1], [.8, .2], [.7, .3], [.6, .4]])
    assert torch.bincount(Q.argmax(1), minlength=2).tolist() == [4, 0]
    beta = quantile_bias(Q, 1, 20)
    adj = Q - beta
    assert beta.tolist() == pytest.approx([0.2, -0.2], abs=1e-6)
    assert adj.argmax(1).tolist()[:2] == [0, 0] and int(adj[3].argmax()) == 1 and float(adj[2, 0] - adj[2, 1]) == pytest.approx(0, abs=1e-6)
    has('quantile-balancing-lagged-vs-oracle', '[[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]]', '[4, 0]', '[0.2, −0.2]',
        '[[0.7, 0.3], [0.6, 0.4], [0.5, 0.5], [0.4, 0.6]]', '[2, 2] or [3, 1]')
    S = torch.tensor([[.9, .1], [.8, .2], [.7, .3], [.6, .4]])
    P = sinkhorn_balance(S, 8)
    assert S.sum(0).tolist() == pytest.approx([3.0, 1.0]) and P.sum(0).tolist() == pytest.approx([2.0, 2.0], abs=1e-3)
    assert P.argmax(1).tolist() == [0, 0, 1, 1]
    has('sinkhorn-routing', '3.0 / 1.0', '2.0 / 2.0', '[0, 0, 1, 1]')
    m = MoE(2, MoECfg(n_experts=16, top_k=8, d_expert=2, router='hash', hash_vocab=100, balance='none'))
    w = m.route(torch.zeros(3, 2), torch.tensor([5, 5, 7]))[3]
    assert w.tolist() == [[0.125] * 8] * 3
    i = m.route(torch.zeros(3, 2), torch.tensor([5, 5, 7]))[2]
    assert i[0].tolist() == i[1].tolist()
    has('hash-routing', '1/8 = 0.125')
    # the expert-choice entry's worked example is recomputed in tests/unit/test_glossary_techniques.py


def test_flip_replay_and_serving_examples():
    from moelab.moe import MoE, MoECfg
    from moelab.serving_study import fake_quant, flip_fraction, serve_route
    assert flip_fraction(torch.tensor([[0, 1], [2, 3]]), torch.tensor([[1, 0], [2, 4]])) == 0.5
    has('router-precision-and-flip-rate', '[[0, 1], [2, 3]]', '[[1, 0], [2, 4]]', '0.5')
    w = torch.tensor([[0.9, -0.3, 0.1, 0.5]])
    for scheme, want in (('int8', [0.9, -0.2976, 0.0992, 0.5031]), ('int4', [0.9, -0.2571, 0.1286, 0.5143]), ('mxfp4', [0.75, -0.25, 0.125, 0.5])):
        got = fake_quant(w, scheme, group=4)[0].tolist()
        assert got == pytest.approx(want, abs=1e-4), scheme
        has('expert-quantisation-int8-int4-mxfp4', '[' + ', '.join(f'{x:g}'.replace('-', '−') for x in want) + ']')
    m = MoE(2, MoECfg(n_experts=4, top_k=3, d_expert=2, balance='none', seq_aux=0.0, router_init=0.0, score='sigmoid'))
    s = torch.tensor([.5, .3, .1, .05])
    with torch.no_grad():
        m.router.zero_()
        m.router[:, 0] = torch.log(s / (1 - s))
    x = torch.tensor([[1.0, 0.0]])
    got = {d: serve_route(m, x, k_serve=2, denom=d)[3][0].tolist() for d in ('renorm', 'orig_mass', 'none')}
    assert got['renorm'] == pytest.approx([0.625, 0.375], abs=1e-3)
    assert got['orig_mass'] == pytest.approx([0.556, 0.333], abs=1e-3) and got['none'] == pytest.approx([0.5, 0.3], abs=1e-3)
    has('k-at-serving', '[0.625, 0.375]', '[0.556, 0.333]', '[0.5, 0.3]')
    from moelab.hf_moe import dequantize_block_fp8
    wq = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]]).to(torch.float8_e4m3fn)
    out = dequantize_block_fp8(wq, torch.tensor([[0.5, 2.0]]), (2, 2)).float().tolist()
    assert out == [[0.5, 1, 6, 8], [2.5, 3, 14, 16]] and torch.finfo(torch.float8_e4m3fn).max == 448
    has('fp8-e4m3-and-block-scales', '[[0.5, 1, 6, 8], [2.5, 3, 14, 16]]')
    assert '448' in text('fp8-e4m3-and-block-scales', 'How it is calculated')


def test_systems_examples():
    from moelab import theory
    from moelab.ep_study import greedy_placement, gpu_loads, inorder_placement, max_over_mean
    b = theory.all_to_all_bytes(1024, 8, 384, 8, 12)
    assert b == 264241152 and round(theory.all_to_all_bytes(8192, 8, 2048, 8, 48) / 1e9, 1) == 45.1
    has('all-to-all', '264,241,152', '264 MB', '45.1 GB')
    assert 64 // 8 == 8 and 8 * 147456 == 1179648 and 8 // 2 == 4 and 64 // 4 == 16
    has('expert-parallelism-ep', '8 · 147,456 = 1.18M')
    has('data-parallel-dp', 'DP = 4')
    has('ep-size', '16 experts per GPU')
    ld = [9, 7, 2, 2]
    io, gr = inorder_placement(4, 2), greedy_placement(ld, 2)
    assert io == [[0, 1], [2, 3]] and gr == [[0, 3], [1, 2]]
    assert gpu_loads(io, ld).tolist() == [16, 4] and gpu_loads(gr, ld).tolist() == [11, 9]
    assert (max_over_mean(gpu_loads(io, ld)), max_over_mean(gpu_loads(gr, ld))) == (1.6, 1.1)
    has('expert-placement', '[16, 4]', 'max/mean 1.6', '{0, 3}', '[11, 9]', 'max/mean 1.1')
    assert round((1.6 - 1) / (1.1 - 1), 1) == 6.0
    has('max-over-mean-load-and-imbalance-excess', '0.6 / 0.1 = 6.0×', '1.6', '1.1')
    assert f'{300 / 3600 * 3.95:.2f}' == '0.33' and f'{300 / 3600 * 4.99:.2f}' == '0.42'
    has('gpu-model-h100-and-h200', '0.33', '0.42')
    has('modal-and-cost-accounting', f'{300 / 3600 * 3.95:.3f}')
    from moelab.train import PRICE_PER_HOUR
    assert PRICE_PER_HOUR['NVIDIA H100 80GB HBM3'] == 3.95 and PRICE_PER_HOUR['NVIDIA H200'] == 4.99 and PRICE_PER_HOUR['NVIDIA L4'] == 0.80
    assert f'{59 * 2 ** 30:.1e}' == '6.3e+10'
    has('peak-gib', '6.3')
    assert f'{(93340 - 138820) / 138820:.0%}' == '-33%'
    has('scoreboard-verdicts-for-non-loss-studies', '−33%')
    assert f'{(0.30 - 0.125) / 0.875:.1f}' == '0.2' and 8 / 64 == 0.125
    has('routing-settling', '0.125', '0.2')


def test_optimiser_and_analysis_examples():
    from moelab.deletion import deleted_jaccard, keep_mask, spearman, wanda_score
    from moelab.muon import newton_schulz
    from moelab.analysis import mutual_info
    assert f'{0.2 * math.sqrt(384):.3f}' == '3.919'
    has('muon', '3.919')
    sv = torch.linalg.svdvals(newton_schulz(torch.diag(torch.tensor([3., 1.]))))
    assert [f4(x) for x in sv] == ['1.1337', '0.7530']
    has('newton-schulz-iteration', '1.1337', '0.7530')
    assert 1.0 / 2.5 == 0.4
    has('gradient-clipping', '0.4')
    for lab, ex, want in (([0, 0, 1, 1], [[0], [0], [1], [1]], '1.0'), ([0, 0, 1, 1], [[0], [1], [0], [1]], '0.0'), ([0, 0, 0, 1], [[0], [0], [1], [1]], '0.384')):
        got = mutual_info(np.array(lab), np.array(ex), 2, 2)[0]
        assert float(want) == pytest.approx(got, abs=5e-4)
    has('mutual-information-token-class-and-topic', '1.0', '0.0', '0.384')
    assert (0.5 * 2 + 0.2 * 1 + 0.3 * 4) / 3 == pytest.approx(0.8)
    has('expert-pruning-reap-style-score-frequency-random', '= 0.8')
    W = torch.tensor([[0.2, 0.9], [-1.0, 0.3], [0.5, -0.2], [0.1, 0.6]])[None]
    x = torch.tensor([4, 0.4, 1, 3.0])
    sc = wanda_score(W, (x ** 2)[None], torch.tensor([5]), True)
    assert sc[0].flatten().tolist() == pytest.approx([0.8, 3.6, 0.4, 0.12, 0.5, 0.2, 0.3, 1.8])
    keep = keep_mask(sc, 0.5)
    assert sorted(sc[~keep].tolist()) == pytest.approx([0.12, 0.2, 0.3, 0.4])
    has('wanda-score', '[[0.8, 3.6], [0.4, 0.12], [0.5, 0.2], [0.3, 1.8]]', '0.12, 0.2, 0.3, 0.4')
    assert f'{torch.sigmoid(torch.tensor(3.)):.3f}' == '0.953' and f'{torch.sigmoid(torch.tensor(-3.)):.3f}' == '0.047'
    has('deletion-tuning', '0.953', '0.047')
    assert round(98304 / 32) == 3072 and 384 * 256 == 98304
    removed = int((~keep_mask(torch.rand(1, 384, 256), 1 / 32)).sum())
    assert removed == 3072
    has('eta-deletion-fraction', '98,304', '3,072')
    assert 400 * 24 * 1024 == 9830400
    has('full-fine-tuning', '9,830,400')
    a, b = torch.tensor([True, False, False, True]), torch.tensor([True, True, False, False])   # keep masks: deleted sets {1, 2} and {2, 3}
    assert deleted_jaccard([a], [b]) == pytest.approx(1 / 3)
    assert len({1, 2, 3} & {2, 3, 4}) / len({1, 2, 3} | {2, 3, 4}) == 0.5
    has('jaccard-overlap', '2 / 4 = 0.5')
    assert spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    has('spearman-correlation', '0.8')
    assert 512 * 2048 == 1048576
    has('calibration-set-and-held-out-set', '1,048,576')
