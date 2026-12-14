"""CPU tests for the Qwen1.5-MoE and DeepSeek-V2-Lite family entries of ``moelab.hf_moe``.

No download: each model is a tiny randomly initialised network built from the *published* config keys (the real expert counts
and top-k: 60 routed experts top-4 plus a gated shared expert for Qwen1.5-MoE-A2.7B; 64 routed top-6 plus 2 shared experts and a
dense first layer for DeepSeek-V2-Lite), with only the widths, depth and vocabulary shrunk.  What is tested: the hooked top-k is
the model's own, outputs are bit-identical with and without observers, the REAP score covers routed experts only, and the
Pruner equals physically deleting router rows.
"""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

tr = pytest.importorskip('transformers')
if not (hasattr(tr, 'Qwen2MoeForCausalLM') and hasattr(tr, 'DeepseekV2ForCausalLM')):
    pytest.skip('this transformers has no qwen2_moe / deepseek_v2', allow_module_level=True)
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM  # noqa: E402

from moelab import hf_moe  # noqa: E402

V = 64


def qwen_cfg(norm=False, n_experts=60):
    """Published Qwen1.5-MoE-A2.7B keys (60 experts, top-4, shared expert), shrunk widths."""
    return dict(vocab_size=V, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
                num_key_value_heads=4, max_position_embeddings=128, max_window_layers=1, moe_intermediate_size=16,
                shared_expert_intermediate_size=24, decoder_sparse_step=1, num_experts_per_tok=4, num_experts=n_experts,
                norm_topk_prob=norm, hidden_act='silu', rope_theta=1000000.0, tie_word_embeddings=False,
                bos_token_id=1, eos_token_id=1)


def dsv2_cfg(n_experts=64, **over):
    """Published DeepSeek-V2-Lite keys (64 routed, top-6, 2 shared, first layer dense, greedy routing, yarn rope), shrunk."""
    cfg = dict(vocab_size=V, hidden_size=32, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=3,
               num_attention_heads=4, num_key_value_heads=4, first_k_dense_replace=1, moe_layer_freq=1,
               n_routed_experts=n_experts, n_shared_experts=2, num_experts_per_tok=6, n_group=1, topk_group=1,
               topk_method='greedy', routed_scaling_factor=1.0, norm_topk_prob=False, kv_lora_rank=8, q_lora_rank=None,
               qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8, max_position_embeddings=128, hidden_act='silu',
               rope_theta=10000, tie_word_embeddings=False, bos_token_id=1, eos_token_id=1,
               rope_scaling=dict(type='yarn', factor=40, beta_fast=32, beta_slow=1, mscale=0.707, mscale_all_dim=0.707,
                                 original_max_position_embeddings=64))
    cfg.update(over)
    return cfg


def build_qwen(norm=False, n_experts=60):
    return Qwen2MoeForCausalLM(Qwen2MoeConfig(**qwen_cfg(norm, n_experts))).float().eval()


def build_dsv2(n_experts=64, **over):
    return DeepseekV2ForCausalLM(DeepseekV2Config(**dsv2_cfg(n_experts, **over))).float().eval()


def randomise_routers(m):
    for g in hf_moe.gates(m):                       # the zero-initialised router would make every routing a tie
        torch.nn.init.normal_(g.weight, std=0.5)
    return m


# name, builder, family, E, k, MoE layers, dense leading layers, shared-expert attribute
CASES = [pytest.param((build_qwen, 'qwen2_moe', 60, 4, 3, 0, 'shared_expert'), id='qwen1.5-moe'),
         pytest.param((build_dsv2, 'deepseek_v2', 64, 6, 2, 1, 'shared_experts'), id='deepseek-v2-lite')]


@pytest.fixture(scope='module', params=CASES)
def case(request):
    build, fam, E, K, Lm, dense, shared = request.param
    torch.manual_seed(0)
    return dict(model=randomise_routers(build()), build=build, fam=fam, E=E, K=K, L=Lm, dense=dense, shared=shared)


@pytest.fixture
def ids():
    return torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(1))


def test_family_detected_with_published_expert_counts(case):
    m = case['model']
    assert hf_moe.family_of(m).name == case['fam']
    assert len(hf_moe.gates(m)) == len(hf_moe.experts(m)) == case['L']        # dense layers have no MoE block
    assert hf_moe.n_experts_topk(m) == (case['E'], case['K'])
    assert len(m.model.layers) == case['L'] + case['dense']
    assert all(hasattr(b, case['shared']) for b in hf_moe.blocks(m))          # a shared expert exists beside the routed ones


def test_hooked_topk_equals_model_routing(case, ids):
    """Recomputed independently from each gate's input and weight: same experts, same weights; first column is the argmax."""
    m, K = case['model'], case['K']
    seen = []
    hs = [g.register_forward_pre_hook(lambda mod, a, l=l: seen.append((l, a[0].detach().reshape(-1, mod.weight.shape[1]))))
          for l, g in enumerate(hf_moe.gates(m))]
    with hf_moe.Recorder(m, store=True) as rec, torch.no_grad():
        m(ids, use_cache=False)
    for h in hs:
        h.remove()
    assert len(seen) == case['L']
    for l, x in seen:
        p = F.softmax(F.linear(x.float(), hf_moe.gates(m)[l].weight.float()), dim=-1)
        w, i = torch.topk(p, K, dim=-1)
        got_i, got_w = rec.idx[l][0], rec.w[l][0].float()
        assert torch.equal(got_i, i), 'recorded experts differ from the router\'s own (descending-weight order expected)'
        assert torch.allclose(got_w, w, atol=1e-6)                           # no renormalisation in either published config
        assert (got_i[:, 0] == p.argmax(-1)).all()
        assert (got_w[:, :-1] >= got_w[:, 1:]).all()


def test_outputs_bit_identical_with_hooks(case, ids):
    m, E = case['model'], case['E']
    with torch.no_grad():
        base = m(ids, use_cache=False).logits
        with hf_moe.Recorder(m, store=True):
            a = m(ids, use_cache=False).logits
        with hf_moe.Recorder(m), hf_moe.ReapScorer(m):
            b = m(ids, use_cache=False).logits
        with hf_moe.Pruner(m, np.ones((case['L'], E), dtype=bool)):
            c = m(ids, use_cache=False).logits
        after = m(ids, use_cache=False).logits
    for t in (a, b, c, after):
        assert torch.equal(base, t)
    assert not any(g._forward_hooks or g._forward_pre_hooks for g in hf_moe.gates(m))
    assert not any(e._forward_hooks or e._forward_pre_hooks for e in hf_moe.experts(m))


def test_stats_and_counts_match_numpy_reference(case, ids):
    m, E, K = case['model'], case['E'], case['K']
    with hf_moe.Recorder(m, store=True) as rec, torch.no_grad():
        rec.set_shape(*ids.shape)
        m(ids, use_cache=False)
    s = rec.stats()
    for l in range(case['L']):
        idx = rec.idx[l][0].numpy()
        assert (np.array(s['counts'][l]) == np.bincount(idx.reshape(-1), minlength=E)).all()
        assert sum(s['counts'][l]) == ids.numel() * K
        top1 = idx[:, 0].reshape(ids.shape)
        assert s['first_choice_repeat'][l] == pytest.approx((top1[:, 1:] == top1[:, :-1]).mean())
        assert (np.array(s['top1_counts'][l]) == np.bincount(idx[:, 0], minlength=E)).all()
        assert 0 < s['entropy'][l] <= np.log(E) + 1e-6


def test_reap_score_is_routed_only_and_matches_reference(case, ids):
    """The shared expert(s) are not among the scored experts; the score equals a loop over the layer's own routed weights."""
    m, E, K = case['model'], case['E'], case['K']
    with hf_moe.ReapScorer(m) as sc, torch.no_grad():
        m(ids, use_cache=False)
    score, n = sc.result()
    assert score.shape == (case['L'], E) and (n.sum(1) == ids.numel() * K).all()       # routed assignments only: N x k per layer
    blk = hf_moe.blocks(m)[0]
    ex = blk.experts
    assert ex is hf_moe.experts(m)[0] and getattr(blk, case['shared']) is not ex
    h = {}
    hh = ex.register_forward_pre_hook(lambda mod, a: h.update(x=a[0], idx=a[1], w=a[2]))
    with torch.no_grad():
        m(ids, use_cache=False)
    hh.remove()
    for e in range(E):
        tok, pos = torch.where(h['idx'] == e)
        if len(tok) == 0:
            assert n[0, e] == 0
            continue
        g, u = F.linear(h['x'][tok], ex.gate_up_proj[e]).chunk(2, -1)
        out = F.linear(ex.act_fn(g) * u, ex.down_proj[e])
        assert score[0, e] == pytest.approx(((h['w'][tok, pos] * out.norm(dim=-1)).sum() / len(tok)).item(), rel=1e-4)


def _physically_pruned(case, keep, **kw):
    """A copy of the model whose router rows and expert tensors of the dropped experts are removed (shared experts untouched)."""
    kept = torch.as_tensor(keep)
    small = case['build'](n_experts=int(kept[0].sum()), **kw)
    new = {}
    for name, t in case['model'].state_dict().items():
        if '.mlp.gate.' in name or '.mlp.experts.' in name:
            t = t[kept[int(name.split('.layers.')[1].split('.')[0]) - case['dense']]]
        new[name] = t
    small.load_state_dict(new)
    return small


@pytest.mark.parametrize('norm', [False, True])
def test_qwen_pruner_equals_physically_deleted_router_rows(norm):
    torch.manual_seed(0)
    m = randomise_routers(build_qwen(norm))
    case = dict(model=m, build=lambda n_experts: build_qwen(norm, n_experts), dense=0)
    keep = np.ones((3, 60), dtype=bool)
    keep[:, [1, 4, 6, 33]] = False
    keep[1] = True
    keep[1, [0, 3, 7, 59]] = False                                           # layers may drop different experts, same count
    small = _physically_pruned(case, keep)
    x = torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(7))
    with hf_moe.Pruner(m, keep), torch.no_grad():
        pruned = m(x, use_cache=False).logits
    with torch.no_grad():
        assert torch.allclose(pruned, small(x, use_cache=False).logits, atol=1e-5)
        assert not torch.allclose(pruned, m(x, use_cache=False).logits, atol=1e-3)


@pytest.mark.parametrize('scale', [1.0, 2.5])
def test_dsv2_pruner_equals_physically_deleted_router_rows(scale):
    """Also with a routed scaling factor other than 1 (the V2-Lite value is 1.0; the full DeepSeek-V2 uses 16.0)."""
    torch.manual_seed(0)
    m = randomise_routers(build_dsv2(routed_scaling_factor=scale))
    case = dict(model=m, build=lambda n_experts: build_dsv2(n_experts, routed_scaling_factor=scale), dense=1)
    keep = np.ones((2, 64), dtype=bool)
    keep[:, [1, 4, 6, 33]] = False
    keep[1] = True
    keep[1, [0, 3, 7, 60]] = False
    small = _physically_pruned(case, keep)
    x = torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(7))
    with hf_moe.Pruner(m, keep), torch.no_grad():
        pruned = m(x, use_cache=False).logits
    with torch.no_grad():
        assert torch.allclose(pruned, small(x, use_cache=False).logits, atol=1e-5)
        assert not torch.allclose(pruned, m(x, use_cache=False).logits, atol=1e-3)


def test_pruner_never_selects_pruned_experts(case, ids):
    m, E = case['model'], case['E']
    keep = np.ones((case['L'], E), dtype=bool)
    keep[:, [1, 4, 6, 40]] = False
    with hf_moe.Pruner(m, keep), hf_moe.Recorder(m, store=True) as rec, torch.no_grad():
        m(ids, use_cache=False)
    for l in range(case['L']):
        assert not set(rec.idx[l][0].reshape(-1).tolist()) & {1, 4, 6, 40}
        assert (rec.w[l][0][:, :-1] >= rec.w[l][0][:, 1:]).all()               # still in descending-weight order


def test_qwen_shared_expert_gate_is_outside_the_routed_path(ids):
    """The sigmoid-gated shared expert adds to the routed output; pruning every routed expert but k leaves it untouched."""
    torch.manual_seed(0)
    m = randomise_routers(build_qwen())
    blk = hf_moe.blocks(m)[0]
    assert blk.shared_expert_gate.weight.shape == (1, 32) and not hasattr(blk.experts, 'shared_expert')
    before = {n: p.clone() for n, p in blk.shared_expert.named_parameters()}
    keep = np.zeros((3, 60), dtype=bool)
    keep[:, :4] = True
    with hf_moe.Pruner(m, keep), torch.no_grad():
        out = m(ids, use_cache=False).logits
    assert torch.isfinite(out).all()
    assert all(torch.equal(before[n], p) for n, p in blk.shared_expert.named_parameters())


def test_dsv2_recorder_handles_unsorted_topk_of_the_model():
    """DeepseekV2's own router calls ``topk(sorted=False)``: column 0 is not the argmax.  The parse step must sort."""
    torch.manual_seed(0)
    m = randomise_routers(build_dsv2())
    g = hf_moe.gates(m)[0]
    x = torch.randn(200, 32)
    out = g(x)
    _, w, i = out
    assert not (i[:, 0] == F.softmax(out[0], -1).argmax(-1)).all(), 'sorted=False no longer visible: this test needs updating'
    _, ws, is_ = hf_moe.family_of(m).parse(out)
    assert (is_[:, 0] == F.softmax(out[0], -1).argmax(-1)).all() and (ws[:, :-1] >= ws[:, 1:]).all()
    assert torch.allclose(ws.sum(-1), w.sum(-1))                                  # same pairs, only reordered
    assert all(set(a.tolist()) == set(b.tolist()) for a, b in zip(i, is_))


def test_dsv2_group_limited_routing_is_recorded_but_not_prunable():
    """A group-limited router (full DeepSeek-V2 style) is observed correctly; pruning it is refused, not silently wrong."""
    torch.manual_seed(0)
    m = randomise_routers(build_dsv2(n_group=4, topk_group=2, topk_method='group_limited_greedy'))
    x = torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(2))
    with hf_moe.Recorder(m, store=True) as rec, torch.no_grad():
        m(x, use_cache=False)
    idx = rec.idx[0][0]
    assert all(len(set((row // 16).tolist())) <= 2 for row in idx)               # groups of 16 experts: <= 2 groups per token
    with pytest.raises(NotImplementedError, match='group_limited_greedy'):      # on entering, before any forward pass
        with hf_moe.Pruner(m, np.ones((2, 64), dtype=bool)):
            pytest.fail('the Pruner must refuse at attach time')
    assert not any(g._forward_hooks for g in hf_moe.gates(m))                   # nothing left attached


def test_published_config_values_are_what_the_issue_says():
    """Guard the numbers quoted in the registry docs: 60 routed top-4 + shared (Qwen1.5-MoE-A2.7B), 64 routed top-6 + 2 shared."""
    q, d = Qwen2MoeConfig(**qwen_cfg()), DeepseekV2Config(**dsv2_cfg())
    assert (q.num_experts, q.num_experts_per_tok, q.norm_topk_prob) == (60, 4, False)
    assert (d.n_routed_experts, d.num_experts_per_tok, d.n_shared_experts, d.first_k_dense_replace, d.topk_method) == \
           (64, 6, 2, 1, 'greedy')
