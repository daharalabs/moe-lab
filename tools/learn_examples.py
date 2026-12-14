"""The worked examples of the technique guide (docs/learn/*.md), computed from the repository's own code.

Every function builds real tiny tensors (float64, CPU), runs the function the page names, and returns the numbers the page
quotes.  ``tests/unit/test_learn_examples.py`` recomputes them and checks that each quoted number is in the page, and
``tools/make_learn_figures.py`` reads the same numbers for the figures, so a page, a figure and the code cannot drift apart.

    python tools/learn_examples.py        # print every example (what the pages quote)
"""
from __future__ import annotations

import functools
import itertools
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moelab import metrics as M  # noqa: E402
from moelab import mtp  # noqa: E402
from moelab.model import GPT, ModelCfg  # noqa: E402
from moelab.moe import MoE, MoECfg, SwiGLU, _switch_loss, ec_capacity, expert_choice_select, relu_lambda_update, relu_reg  # noqa: E402
from moelab.muon import newton_schulz  # noqa: E402
from moelab.upcycle import dense_to_moe, grow_experts  # noqa: E402

D = torch.float64
RESULTS = ROOT / 'results' / 'full'


def t(x):
    return torch.tensor(x, dtype=D)


def f64(fn):
    """Run an example with float64 as the default dtype and restore it afterwards: random draws then do not depend on the
    default dtype another test file may have set."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        old = torch.get_default_dtype()
        torch.set_default_dtype(D)
        try:
            return fn(*a, **k)
        finally:
            torch.set_default_dtype(old)
    return wrapped


def f(x, n=4):
    """The number formatting the pages use (a plain minus sign is written as in the text)."""
    return f'{float(x):.{n}f}'


def run(name):
    return json.loads((RESULTS / f'run_{name}.json').read_text())


# ------------------------------------------------------------------ 1. the dense FFN of the 12 x 384 model
@f64
def dims():
    """Shapes and parameter counts of the dense SwiGLU of the study model (width 384, d_ff 1,024) and of its MoE twin."""
    c = ModelCfg()
    ffn = SwiGLU(c.width, c.d_ff)
    moe = MoE(c.width, MoECfg(n_experts=64, top_k=8, d_expert=128), c.n_layer)
    dense_counts = GPT(c).counts()
    moe_counts = GPT(ModelCfg(ffn='moe', moe=MoECfg(n_experts=64, top_k=8, d_expert=128))).counts()
    return dict(width=c.width, d_ff=c.d_ff, n_layer=c.n_layer,
                gate_up=tuple(ffn.gate_up.weight.shape), down=tuple(ffn.down.weight.shape),
                ffn_params=sum(p.numel() for p in ffn.parameters()),
                expert_w_gu=tuple(moe.w_gu.shape), expert_w_d=tuple(moe.w_d.shape), router=tuple(moe.router.shape),
                expert_params=moe.w_gu[0].numel() + moe.w_d[0].numel(),
                layer_expert_params=moe.w_gu.numel() + moe.w_d.numel(),
                dense_ffn_total=dense_counts['ffn_total'], dense_ffn_active=dense_counts['ffn_active'],
                moe_ffn_total=moe_counts['ffn_total'], moe_ffn_active=moe_counts['ffn_active'],
                dense_total=dense_counts['total'], moe_total=moe_counts['total'], moe_active=moe_counts['active'],
                dense_non_embedding=dense_counts['non_embedding_total'])


# ------------------------------------------------------------------ 2. the FFN is a sum over hidden units
@f64
def toy_dense():
    """A dense GPT with one layer, width 2 and a 4-neuron SwiGLU whose weights are written by hand, and one token."""
    cfg = ModelCfg(vocab=16, n_layer=1, width=2, n_head=1, d_ff=4)
    dense = GPT(cfg).to(D)
    ffn = dense.blocks[0].ffn
    with torch.no_grad():
        ffn.gate_up.weight.copy_(t([[1., 0.], [0., 1.], [1., 1.], [-1., 1.],          # gate rows (neurons 0 to 3)
                                    [1., 1.], [1., -1.], [0.5, 0.], [0., 2.]]))     # up rows
        ffn.down.weight.copy_(t([[1., 0.5, -1., 0.], [0., 1., 1., 2.]]))            # [width, d_ff]: down column j = neuron j
    return dense, t([[[1.0, 2.0]]])


@f64
def neuron_sum():
    """y = sum_j (down column j) * silu(gate_j . x) * (up_j . x), and the two halves of the neurons as two small FFNs."""
    dense, x = toy_dense()
    ffn = dense.blocks[0].ffn
    with torch.no_grad():
        g, u = ffn.gate_up(x[0, 0]).chunk(2)
        a = F.silu(g) * u                                         # one number per neuron
        cols = [ffn.down.weight[:, j] * a[j] for j in range(4)]   # neuron j's contribution to the output (a 2-vector)
        y = ffn(x[0, 0])
        part = lambda S: sum(cols[j] for j in S)                  # noqa: E731
        yA, yB = part([0, 1]), part([2, 3])
        # the same two halves, run as two stand-alone SwiGLU networks built from the rows/columns of the dense one
        halves = []
        for S in ([0, 1], [2, 3]):
            h = SwiGLU(2, 2).to(D)
            h.gate_up.weight.copy_(torch.cat([ffn.gate_up.weight[S], ffn.gate_up.weight[[4 + j for j in S]]], 0))
            h.down.weight.copy_(ffn.down.weight[:, S])
            halves.append(h(x[0, 0]))
    return dict(g=g.tolist(), u=u.tolist(), a=a.tolist(), cols=[c.tolist() for c in cols], y=y.tolist(),
                yA=yA.tolist(), yB=yB.tolist(), halves=[h.tolist() for h in halves],
                max_gap=float((yA + yB - y).abs().max()), max_gap_halves=float((halves[0] + halves[1] - y).abs().max()))


# ------------------------------------------------------------------ 3. upcycling: every variant on the 4-neuron toy
def _moe_cfg(**kw):
    base = dict(n_experts=4, top_k=2, d_expert=2, score='sigmoid', balance='bias', seq_aux=0.0, router_init=0.0,
                route_scale=2.0)
    base.update(kw)
    return ModelCfg(vocab=16, n_layer=1, width=2, n_head=1, d_ff=4, ffn='moe', moe=MoECfg(**base))


def _layer_out(model, x):
    model.eval()
    with torch.no_grad():
        return model.blocks[0].ffn(x)


@f64
def variants():
    """Step-0 output of each conversion divided by the dense output, on the 4-neuron toy (real ``dense_to_moe``)."""
    dense, x = toy_dense()
    yd = _layer_out(dense, x)
    out = {'dense': yd.flatten().tolist()}
    cases = {
        'copy': ('copy', dict(n_experts=2, top_k=1, d_expert=4, route_scale=1.0)),
        'copy_k2_random_router': ('copy', dict(n_experts=2, top_k=2, d_expert=4, route_scale=1.0, router_init=0.3)),
        'copy_switch_zero_router': ('copy', dict(n_experts=2, top_k=1, d_expert=4, score='softmax', norm_topk=False,
                                                 route_scale=2.0, balance='aux', router_init=0.0)),
        'copy_switch_random_router': ('copy', dict(n_experts=2, top_k=1, d_expert=4, score='softmax', norm_topk=False,
                                                   route_scale=2.0, balance='aux', router_init=0.5)),
        'slice': ('slice', {}),
        'slice_noscale': ('slice', dict(route_scale=1.0)),
        'drop': ('drop', {}),
    }
    for name, (method, kw) in cases.items():
        torch.manual_seed(1)
        y = _layer_out(dense_to_moe(dense, _moe_cfg(**kw), method), x)
        out[name] = dict(y=y.flatten().tolist(), ratio=(y / yd).flatten().tolist(),
                         max_gap=float((y - yd).abs().max()))
    return out


@f64
def slice_layout():
    """Which experts a token picks after slicing: 4 experts = 2 slices x 2 clones, k = 2, zero router."""
    dense, x = toy_dense()
    moe = dense_to_moe(dense, _moe_cfg(), 'slice')
    ffn = moe.blocks[0].ffn
    ffn.eval()
    with torch.no_grad():
        _, scores, idx, w = ffn.route(x.reshape(1, 2))
    return dict(family=ffn.family.tolist(), bias=ffn.bias.tolist(), scores=scores[0].tolist(), chosen=sorted(idx[0].tolist()),
                weights=w[0].tolist())


@f64
def partition_expectation():
    """Random partition and shared upcycling are exact only on average over the random subsets: enumerate every subset."""
    dense, x = toy_dense()
    ffn = dense.blocks[0].ffn
    xs = x[0, 0]
    with torch.no_grad():
        g, u = ffn.gate_up(xs).chunk(2)
        a = F.silu(g) * u
        cols = [ffn.down.weight[:, j] * a[j] for j in range(4)]
        y = ffn(xs)
        # partition: an expert holds h = 2 of the H = 4 neurons; the layer multiplies the routed sum by H/h = 2
        subs = list(itertools.combinations(range(4), 2))
        outs = [2.0 * sum(cols[j] for j in S) for S in subs]
        part_mean = torch.stack(outs).mean(0)
        # shared: neurons {0, 1} always on; the routed expert holds h = 1 of the other 2, scale 2 / 1 = 2
        shared_outs = [sum(cols[j] for j in (0, 1)) + 2.0 * cols[j] for j in (2, 3)]
        shared_mean = torch.stack(shared_outs).mean(0)
    return dict(n_subsets=len(subs), single=[o.tolist() for o in outs], mean=part_mean.tolist(), y=y.tolist(),
                shared_single=[o.tolist() for o in shared_outs], shared_mean=shared_mean.tolist(),
                partition_gap=float((part_mean - y).abs().max()), shared_gap=float((shared_mean - y).abs().max()),
                worst_single=float(max((o - y).abs().max() for o in outs)))


@f64
def scale_example():
    """The page's eight-slice example: slice outputs for one coordinate, with and without the routed scaling factor."""
    s = t([0.5, -1.0, 2.0, 0.25, 1.0, -0.5, 0.75, 0.5])
    return dict(slices=s.tolist(), dense=float(s.sum()), noscale=float((s / 8).sum()), scaled=float(8 * (s / 8).sum()))


@f64
def raw_vs_renormalised():
    """A top-1 / top-8 weight example: 8 experts with logits, softmax scores, raw and renormalised gate."""
    logits = t([0.2, -0.1, 0.0, 0.3, -0.2, 0.1, 0.05, -0.05])
    s = logits.softmax(-1)
    top = s.max()
    return dict(logits=logits.tolist(), softmax=s.tolist(), top_raw=float(top), top_raw_x8=float(8 * top),
                top_renorm=float(top / top))


@f64
def starvation():
    """Router gradient of the language loss with a top-1 router: renormalised weight (always 1) against the raw gate."""
    out = {}
    for name, norm in (('renormalised', True), ('raw', False)):
        torch.manual_seed(0)
        m = MoE(4, MoECfg(n_experts=4, top_k=1, d_expert=4, score='softmax', norm_topk=norm, balance='none', seq_aux=0.0,
                          router_init=0.5), 1).to(D)
        x = torch.randn(1, 6, 4, dtype=D)
        y = m(x)
        (y ** 2).sum().backward()
        out[name] = dict(router_grad=float(m.router.grad.abs().max()), expert_grad=float(m.w_gu.grad.abs().max()))
    return out


@f64
def starvation_results():
    """Router-gradient norm (``rgnorm``, mean over the logged windows) of the renormalised and the Switch-gated copy."""
    a, b = (sum(c) / len(c) for c in (run(n)['curve']['rgnorm'] for n in ('up-copy', 'up-copy-switch')))
    return dict(up_copy=a, up_copy_switch=b, ratio=b / a)


@f64
def seam_table():
    """Step-0 validation loss and the loss at 100M tokens of the seven conversions and the dense control (results files)."""
    names = ['dense-cont', 'up-copy', 'up-copy-switch', 'up-slice', 'up-slice-noscale', 'up-partition', 'up-drop', 'up-shared']
    out = {}
    for n in names:
        r = run(n)
        out[n] = dict(seam=r['seam']['val'][0], final=r['final_val'], jump=r['seam']['val'][0] - run('dense-cont')['seam']['val'][0])
    return out


@f64
def maxvio_below_one():
    """Tokens after the seam at which the layer-averaged window MaxVio is first below 1 (results files)."""
    out = {}
    for n in ('up-slice', 'up-slice-noscale', 'up-partition', 'up-drop', 'up-shared'):
        c = run(n)['curve']
        out[n] = next((tok - 50_000_000 for tok, v in zip(c['tokens'], c['maxvio']) if v < 1), None)
    return out


# ------------------------------------------------------------------ 4. growth by cloning
@f64
def growth():
    """Grow 16 experts to 64 (4 clones each) on a tiny layer: families per token at top-8 and top-32, and exactness."""
    out = {}
    torch.manual_seed(0)
    cfg_small = ModelCfg(vocab=97, n_layer=1, width=16, n_head=2, ffn='moe', d_ff=64,
                         moe=MoECfg(n_experts=16, top_k=8, d_expert=8, score='sigmoid', balance='bias', seq_aux=0.0,
                                    router_init=0.5, route_scale=1.3))
    small = GPT(cfg_small).to(D)
    x = torch.randn(1, 64, 16, dtype=D)
    ref = _layer_out(small, x)
    for k in (8, 32):
        cfg_big = ModelCfg(vocab=97, n_layer=1, width=16, n_head=2, ffn='moe', d_ff=64,
                           moe=MoECfg(n_experts=64, top_k=k, d_expert=8, score='sigmoid', balance='bias', seq_aux=0.0,
                                      router_init=0.5, route_scale=1.3))
        big = grow_experts(small, cfg_big, 'clone', seed=0)
        ffn = big.blocks[0].ffn
        ffn.eval()
        with torch.no_grad():
            _, _, idx, _ = ffn.route(x.reshape(-1, 16))
            fam = ffn.family[idx]
            families = torch.tensor([len(set(r.tolist())) for r in fam], dtype=D).mean()
            gap = (ffn(x) - ref).abs().max()
        out[f'top{k}'] = dict(families=float(families), gap=float(gap))
    out['family_of_expert'] = ffn.family[:8].tolist()
    return out


@f64
def growth_results():
    fam = json.loads((RESULTS / 'ana_families.json').read_text())
    return fam


# ------------------------------------------------------------------ 5. router scoring and balance
@f64
def router_scores():
    logits = t([2.0, 1.0, 0.0, -1.0])
    out = {}
    for score in ('softmax', 'sigmoid'):
        s = logits.softmax(-1) if score == 'softmax' else torch.sigmoid(logits)
        top = s.topk(2).values
        out[score] = dict(scores=s.tolist(), top2=top.tolist(), renorm=(top / top.sum()).tolist())
    return out


@f64
def balance_example():
    """Loads [40, 30, 20, 10]: MaxVio, and the Switch loss E * sum f_i P_i from the repo's ``_switch_loss`` (k = 1, 10 tokens
    standing in for the shares 0.4, 0.3, 0.2, 0.1)."""
    loads = t([40., 30., 20., 10.])

    def switch(idx, P):
        n = len(idx)
        return float(_switch_loss(t(P).expand(1, n, 4), torch.tensor(idx).reshape(1, n, 1), 4, 1))

    return dict(maxvio=float(M.maxvio(loads)),
                switch=switch([0] * 4 + [1] * 3 + [2] * 2 + [3], [0.4, 0.3, 0.2, 0.1]),
                uniform=switch([0, 1, 2, 3] * 2, [0.25] * 4),
                collapse=switch([0] * 10, [0.7, 0.1, 0.1, 0.1]),
                bias_step=[-0.001 * float(torch.sign(loads[i] - loads.mean())) for i in range(4)])


@f64
def bias_selection():
    """DeepSeek-V3's bias: the bias changes who is chosen, never the weights (sigmoid scores of logits [2, 1, 0, -1])."""
    m = MoE(1, MoECfg(n_experts=4, top_k=2, d_expert=2, score='sigmoid', balance='bias', seq_aux=0.0), 1).to(D)
    with torch.no_grad():
        m.router.copy_(t([2.0, 1.0, 0.0, -1.0]).view(4, 1))
    x = torch.ones(1, 1, dtype=D)
    _, _, idx0, w0 = m.route(x)
    m.bias[2] = 0.5
    _, scores, idx1, w1 = m.route(x)
    return dict(before=dict(chosen=sorted(idx0[0].tolist()), weights=[float(v) for v in w0[0]]),
                after=dict(chosen=idx1[0].tolist(), weights=[float(v) for v in w1[0]]), scores=scores[0].tolist())


@f64
def aux_gradient():
    """The Switch loss E * sum_i f_i P_i: f_i is a count (no gradient), so the gradient on P_i is alpha * E * f_i."""
    f_ = t([0.4, 0.3, 0.2, 0.1])
    P = t([0.4, 0.3, 0.2, 0.1]).requires_grad_(True)
    (4 * (f_ * P).sum()).backward()
    return dict(grad=P.grad.tolist())


@f64
def bias_loop():
    """A skewed top-1 router (the first feature favours experts 0 and 1) and the sign bias update, 256 fixed tokens."""
    torch.manual_seed(0)
    m = MoE(8, MoECfg(n_experts=4, top_k=1, d_expert=4, score='sigmoid', balance='bias', bias_gamma=0.01, seq_aux=0.0,
                      router_init=0.0), 1).to(D)
    with torch.no_grad():
        m.router.zero_()
        m.router[:, 0] = t([1.5, 1.0, 0.0, -1.0])
        m.router[:, 1:] = torch.randn(4, 7, dtype=D) * 0.3
        x = torch.randn(256, 8, dtype=D)
        x[:, 0] = 1.0
    out = {}
    for step in range(51):
        with torch.no_grad():
            _, _, idx, _ = m.route(x)
            cnt = torch.bincount(idx.reshape(-1), minlength=4).to(D)
            m.step_counts += cnt
            if step in (0, 10, 50):
                out[step] = dict(loads=cnt.tolist(), maxvio=float(M.maxvio(cnt)), bias=m.bias.tolist())
            m.update_bias()
    return out


@f64
def scale_variance():
    """k outputs of equal size and no correlation, averaged with weights 1/k: the result is 1/sqrt(k) as large."""
    k = 8
    w = torch.full((k,), 1.0 / k, dtype=D)
    return dict(k=k, std=float(w.pow(2).sum().sqrt()), gamma=float(torch.tensor(float(k), dtype=D).sqrt()))


@f64
def maxvio_scopes():
    """The monitoring page's item 1: two sequences of two tokens, k = 2, E = 4, each sequence uses only two experts."""
    idx = torch.tensor([[0, 1], [0, 1], [2, 3], [2, 3]])
    micro, per_seq = M.maxvio_by_scope(idx, 2, 2, 4)
    counts = [[2, 2, 0, 0], [0, 0, 2, 2]]
    return dict(per_sequence_counts=counts, micro_counts=[2, 2, 2, 2], micro=float(micro), per_sequence=[float(v) for v in per_seq])


# ------------------------------------------------------------------ 6. the newer techniques
@f64
def expert_choice():
    scores = t([[.9, .06, .04], [.8, .12, .08], [.7, .2, .1], [.6, .3, .1], [.2, .5, .3], [.1, .2, .7]])
    c = ec_capacity(6, 3, 2, 1.0)
    pick = expert_choice_select(scores, c)
    per_token = torch.bincount(pick.reshape(-1), minlength=6)
    tok_choice = scores.sort(dim=-1, descending=True, stable=True).indices[:, :2]       # ties go to the lower expert index
    load_tc = torch.bincount(tok_choice.reshape(-1), minlength=3)
    return dict(c=c, scores=scores.tolist(), picks=pick.tolist(), experts_per_token=per_token.tolist(), token_choice=tok_choice.tolist(),
                token_choice_load=load_tc.tolist())


@f64
def mixture_of_depths():
    from moelab.mod import mod_k, select_topk
    sc = t([[0.9, 0.2, 0.6, 0.1]])
    k = mod_k(4, 0.5)
    idx = select_topk(sc, k)
    torch.manual_seed(0)
    cfg = ModelCfg(vocab=16, n_layer=2, width=8, n_head=2, d_ff=16, mod_capacity=0.5, mod_every=2)
    model = GPT(cfg).to(D)
    model.train()
    x = torch.randn(1, 4, 8, dtype=D)
    with torch.no_grad():
        y = model.blocks[1](x)                  # block 1 is a MoD block when mod_every is 2
        h = model.blocks[1].mod.select(model.blocks[1].ln1(x))
        processed = h[1][0].tolist()
    skipped = [i for i in range(4) if i not in processed]
    return dict(k=k, idx=idx.tolist(), real_processed=processed, skipped_unchanged=[bool(torch.equal(y[0, i], x[0, i])) for i in skipped],
                processed_changed=[bool(not torch.equal(y[0, i], x[0, i])) for i in processed])


@f64
def mod_flops():
    """FLOPs per token saved by Mixture-of-Depths (capacity 12.5%, every other block) from ``GPT.counts``."""
    from dataclasses import replace
    out = {}
    for name, cfg in (('dense', ModelCfg()), ('moe', ModelCfg(ffn='moe', moe=MoECfg(n_experts=64, top_k=8, d_expert=128)))):
        a = GPT(cfg).counts()['flops_per_token']
        b = GPT(replace(cfg, mod_capacity=0.125, mod_every=2)).counts()['flops_per_token']
        out[name] = dict(base=a, mod=b, saved=1 - b / a)
    return out


@f64
def soft_cap_and_bf16():
    m = MoE(2, MoECfg(n_experts=2, top_k=1, d_expert=2, router_softcap=30.0), 1).to(D)
    capped = m._shape_logits(t([5.0, 30.0, 100.0])).tolist()
    bf = torch.tensor([3.1415, 3.1416], dtype=torch.float32).bfloat16().float().tolist()
    return dict(capped=capped, bf16=bf, bf16_spacing=2 * float(torch.finfo(torch.bfloat16).eps))   # spacing of bf16 numbers in [2, 4)


@f64
def relu_routing():
    gates = F.relu(t([1.2, -0.4, 0.3, -2.0, 0.8]))
    reg = relu_reg(t([[1., 0., 2.], [0., 0., 3.]]), 1)
    plain = relu_reg(t([[1., 0., 2.], [0., 0., 3.]]), 1, lb=False)
    lam = {name: float(relu_lambda_update(t(1.0), t(s), t(10.0), t(0.875), 1.2))
           for name, s in (('below', 0.5), ('above', 0.95), ('on', 0.875))}
    return dict(gates=gates.tolist(), active=int((gates > 0).sum()), reg=float(reg), plain=float(plain), lam=lam)


@f64
def soft_moe_leak():
    """Soft MoE with identity parameters: change only the LAST token and watch the earlier outputs and slot inputs move."""
    from moelab.softmoe import soft_moe_forward
    tok = t([[[1., 0.], [0., 1.], [1., 1.]]])
    tok2 = t([[[1., 0.], [0., 1.], [5., -3.]]])
    ident = lambda z: z                                                              # noqa: E731
    y1, s1, _ = soft_moe_forward(tok, tok.clone(), ident, return_slots=True)
    y2, s2, _ = soft_moe_forward(tok2, tok2.clone(), ident, return_slots=True)
    c1, _, _ = soft_moe_forward(tok, tok.clone(), ident, causal=True, return_slots=True)
    c2, _, _ = soft_moe_forward(tok2, tok2.clone(), ident, causal=True, return_slots=True)
    return dict(slots_before=s1[0].tolist(), slots_after=s2[0].tolist(), first_output_before=y1[0, 0].tolist(),
                first_output_after=y2[0, 0].tolist(), first_output_moved=float((y1[0, :2] - y2[0, :2]).abs().max()),
                causal_first_two_moved=float((c1[0, :2] - c2[0, :2]).abs().max()))


@f64
def stable_freeze():
    """Routing fluctuation of the page's example, and one SGD step with and without the router frozen."""
    from moelab.stablemoe import freeze_routers, routing_fluctuation
    a = [[0, 1], [2, 3], [4, 5]]
    b = [[1, 0], [2, 6], [7, 8]]
    out = dict(set=routing_fluctuation(a, b, 'set'), slot=routing_fluctuation(a, b, 'slot'))
    for frozen in (False, True):
        torch.manual_seed(0)
        cfg = ModelCfg(vocab=32, n_layer=1, width=16, n_head=2, ffn='moe', d_ff=32,
                       moe=MoECfg(n_experts=8, top_k=2, d_expert=8, router_init=0.1))
        model = GPT(cfg).to(D)
        if frozen:
            freeze_routers(model)
        router = model.blocks[0].ffn.router
        before = router.detach().clone()
        idx = torch.randint(0, 32, (2, 8))
        model(idx, idx).backward()                       # forward(idx, targets) is the language loss
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= 0.1 * p.grad
        out['frozen' if frozen else 'trainable'] = float((router.detach() - before).abs().max())
    return out


@f64
def mtp_shift():
    ids = torch.arange(100, 108).reshape(1, 8)           # tokens t_0 .. t_7 = 100 .. 107; y_i = t_{i+1}
    y = ids[:, 1:]
    rows = {}
    for k in (1, 2):
        inp, tgt = mtp.shift(y, k)
        rows[k] = dict(embeds=inp[0].tolist(), predicts=tgt[0].tolist())
    total = {w: float(mtp.combine(t(4.0), [t(4.6)], w)) for w in (0.3, 0.1)}
    return dict(y=y[0].tolist(), rows=rows, total=total)


@f64
def muon_example():
    g = t([[3.0, 1.0], [0.5, 0.2]])
    sv = torch.linalg.svdvals(g)
    U, S, Vh = torch.linalg.svd(g)
    exact = U @ Vh
    approx = newton_schulz(g)
    return dict(sv=sv.tolist(), exact=exact.tolist(), exact_sv=torch.linalg.svdvals(exact).tolist(),
                ns_sv=torch.linalg.svdvals(approx).tolist())


@f64
def shared_share():
    """Shared expert next to routed experts that all compute the same function F: the shared share is 1 / (1 + f)."""
    out = {}
    for fscale in (2.5, 1.0):
        torch.manual_seed(0)
        m = MoE(4, MoECfg(n_experts=4, top_k=2, d_expert=4, d_shared=4, route_scale=fscale, balance='none', seq_aux=0.0,
                          router_init=0.5), 1).to(D)
        with torch.no_grad():
            m.w_gu.copy_(m.w_gu[0].expand_as(m.w_gu))
            m.w_d.copy_(m.w_d[0].expand_as(m.w_d))
            m.shared.gate_up.weight.copy_(m.w_gu[0].t())
            m.shared.down.weight.copy_(m.w_d[0].t())
            x = torch.randn(1, 5, 4, dtype=D)
            full = m(x)
            sh = m.shared(x)
        out[fscale] = float(sh.norm() / full.norm())
    return out


def main():
    import pprint
    for name in ('dims', 'neuron_sum', 'variants', 'slice_layout', 'partition_expectation', 'scale_example', 'raw_vs_renormalised',
                 'starvation', 'starvation_results', 'seam_table', 'maxvio_below_one', 'growth', 'router_scores', 'bias_selection', 'aux_gradient', 'bias_loop', 'scale_variance', 'balance_example', 'maxvio_scopes',
                 'expert_choice', 'mixture_of_depths', 'mod_flops', 'soft_cap_and_bf16', 'relu_routing', 'soft_moe_leak', 'stable_freeze', 'mtp_shift', 'muon_example',
                 'shared_share'):
        print('==', name)
        pprint.pprint(globals()[name](), width=140, compact=True)


if __name__ == '__main__':
    main()
