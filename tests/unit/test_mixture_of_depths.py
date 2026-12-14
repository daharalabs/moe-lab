"""Mixture-of-Depths (moelab/mod.py): capacity, residual pass-through, router gradient, causal eval path, defaults."""

import pytest
import torch

from moelab import arms, experiments
from moelab.mod import MoDRouting, mask_of, mod_k, select_topk
from moelab.model import GPT, ModelCfg, mod_layers
from moelab.moe import MoECfg
from tests.helpers import assert_causal

V, L, W = 97, 4, 32


@pytest.fixture(autouse=True)
def _f64(f64):
    prev = torch.get_num_threads()
    torch.set_num_threads(1)                                           # exact comparisons: no CPU thread-count noise
    yield
    torch.set_num_threads(prev)


def cfg(cap=0.5, every=2, ffn='dense', eval_mode='predictor', **kw):
    moe = MoECfg(n_experts=8, top_k=2, d_expert=8, **kw)
    return ModelCfg(vocab=V, n_layer=L, width=W, n_head=4, ffn=ffn, d_ff=64, moe=moe,
                    mod_capacity=cap, mod_every=every, mod_eval=eval_mode)


def model(seed=0, **kw):
    torch.manual_seed(seed)
    m = GPT(cfg(**kw))
    return m


def trained_like(m, seed=1):
    """Give the router and predictor non-trivial weights so selections are mixed (the init is tiny)."""
    g = torch.Generator().manual_seed(seed)
    for b in m.mods():
        for p in b.mod.parameters():
            p.data = torch.randn(p.shape, generator=g, dtype=p.dtype)
        b.mod.thr.fill_(0.1)
    return m


# ------------------------------------------------------------------ capacity
def test_worked_example_from_the_guide():
    scores = torch.tensor([[0.9, 0.2, 0.6, 0.1]])
    idx = select_topk(scores, mod_k(4, 0.5))
    assert idx.tolist() == [[0, 2]]
    assert mask_of(idx, 4).tolist() == [[True, False, True, False]]


@pytest.mark.parametrize('T,cap,k', [(1024, 0.125, 128), (64, 0.125, 8), (10, 0.25, 2), (7, 0.01, 1), (5, 1.0, 5), (1, 0.125, 1)])
def test_mod_k(T, cap, k):
    assert mod_k(T, cap) == k


def test_exactly_k_tokens_per_sequence_are_processed():
    m = trained_like(model(cap=0.25))
    m.train()
    x = torch.randint(0, V, (3, 16))
    calls = []
    for b in m.mods():
        orig = b.attn_pos
        b.attn_pos = lambda xx, pos, T, key_mask=None, o=orig: (calls.append(xx.shape), o(xx, pos, T, key_mask))[1]
    m(x)
    assert calls and all(s == (3, 4, W) for s in calls)               # 25% of 16 = 4 tokens per sequence, in every MoD block


def test_which_blocks_are_mod():
    assert mod_layers(cfg(every=2)) == (1, 3)
    assert mod_layers(cfg(every=3)) == (2,)
    assert mod_layers(cfg(every=1)) == (0, 1, 2, 3)
    assert mod_layers(cfg(cap=0.0)) == ()
    m = model()
    assert [b.mod is not None for b in m.blocks] == [False, True, False, True]


# ------------------------------------------------------------------ skipped tokens pass the residual unchanged
@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_skipped_tokens_are_copied_exactly(ffn):
    m = trained_like(model(cap=0.25, ffn=ffn))
    blk = m.blocks[1]
    x = torch.randn(2, 16, W)
    for mode in (True, False):                                         # training (top-k) and eval (predictor, masked)
        blk.train(mode)
        h = blk.ln1(x)
        _, idx, mask = blk.mod.select(h)
        mask = mask_of(idx, 16) if idx is not None else mask
        out = blk(x)
        assert torch.equal(out[~mask], x[~mask])                       # bit-for-bit, not allclose
        assert not torch.equal(out[mask], x[mask]) if mask.any() else True
    assert mask.shape == (2, 16)


def test_selected_tokens_get_gated_block_output():
    """out = x + r * (attention + FFN) on the chosen tokens, hand-built from the pieces of the block."""
    m = trained_like(model(cap=0.5))
    blk = m.blocks[1].train()
    x = torch.randn(1, 8, W)
    h = blk.ln1(x)
    sc, idx, _ = blk.mod.select(h)
    ig = idx[..., None].expand(-1, -1, W)
    xg, hg = x.gather(1, ig), h.gather(1, ig)
    a = blk.attn_pos(hg, idx, 8)                                       # attention among the 4 gathered tokens (RoPE at their positions)
    want = xg + sc.gather(1, idx)[..., None] * (a + blk.ffn(blk.ln2(xg + a)))
    torch.testing.assert_close(blk(x).gather(1, ig), want, atol=1e-12, rtol=0)


def test_attention_uses_original_positions_and_subset_only():
    """attn_pos on a gathered subset == the dense attention of the whole sequence when everything is selected, and a
    masked whole-sequence pass == the gathered pass for the same subset."""
    m = model(cap=0.5)
    blk = m.blocks[1]
    x = torch.randn(2, 8, W)
    pos = torch.arange(8).expand(2, 8)
    torch.testing.assert_close(blk.attn_pos(x, pos, 8), blk.attn(x), atol=1e-12, rtol=0)
    idx = torch.tensor([[0, 2, 3, 7], [1, 4, 5, 6]])
    ig = idx[..., None].expand(-1, -1, W)
    gathered = blk.attn_pos(x.gather(1, ig), idx, 8)
    masked = blk.attn_pos(x, None, 8, key_mask=mask_of(idx, 8))
    torch.testing.assert_close(masked.gather(1, ig), gathered, atol=1e-12, rtol=0)


def test_masked_and_gathered_paths_agree_for_the_same_selection():
    m = trained_like(model(cap=0.25))
    blk = m.blocks[1].eval()
    x = torch.randn(2, 16, W)
    _, idx, _ = blk.mod.select(blk.ln1(x))                            # eval_mode 'topk' would give idx; force it
    blk.mod.eval_mode = 'topk'
    a = blk(x)
    sc = blk.mod.score(blk.ln1(x))
    k_mask = mask_of(select_topk(sc, mod_k(16, 0.25)), 16)
    blk.mod.select = lambda h: (sc, None, k_mask)                      # the same selection as a mask
    b = blk(x)
    torch.testing.assert_close(a, b, atol=1e-12, rtol=0)


# ------------------------------------------------------------------ gradient reaches the router
def test_router_gets_gradient_through_the_gate_and_predictor_does_not_leak_into_the_model():
    m = trained_like(model(cap=0.5)).train()
    x, y = torch.randint(0, V, (2, 8)), torch.randint(0, V, (2, 8))
    m(x, y).backward()
    for b in m.mods():
        assert b.mod.router.weight.grad is not None and float(b.mod.router.weight.grad.abs().sum()) > 0
        assert all(p.grad is None for p in b.mod.router_pred.parameters())     # stop-gradient on the predictor's input
    m.zero_grad()
    m.aux_loss().backward()
    for b in m.mods():
        assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in b.mod.router_pred.parameters())
        assert b.mod.router.weight.grad is None                               # the BCE cannot move the router
    assert all(p.grad is None for n, p in m.named_parameters() if 'mod' not in n)


def test_no_host_sync_in_a_dense_training_forward():
    """Data-dependent shapes or .item() would raise on the meta device; top-k, gather and scatter do not."""
    with torch.device('meta'):
        m = GPT(cfg(cap=0.25)).train()
        loss = m(torch.zeros(2, 16, dtype=torch.long), torch.zeros(2, 16, dtype=torch.long))
        (loss + m.aux_loss()).backward()
    assert loss.is_meta


# ------------------------------------------------------------------ causality of the eval path
@pytest.mark.parametrize('mode', ['predictor', 'threshold'])
@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_eval_path_is_causal(mode, ffn):
    m = trained_like(model(cap=0.25, ffn=ffn, eval_mode=mode))
    tokens = torch.randint(0, V, (2, 12))
    for t in (2, 5, 8):
        assert_causal(m, tokens, t)
    # and it really routes: some, but not all, tokens are processed
    m.eval()
    m(tokens)
    fr = [s['eval_frac'] for s in m.mod_stats()]
    assert all(0 < f < 1 for f in fr), fr


def test_topk_eval_is_not_causal_and_training_is_not_either():
    m = trained_like(model(cap=0.25, eval_mode='topk'))
    tokens = torch.randint(0, V, (2, 12))
    m.eval()
    x2 = tokens.clone()
    x2[:, 6:] = (x2[:, 6:] + 17) % V
    with torch.no_grad():
        a, b = m(tokens), m(x2)
    assert not torch.allclose(a[:, :6], b[:, :6], atol=1e-9)          # an earlier position changed because the future did


def test_eval_threshold_and_predictor_decide_per_token():
    m = trained_like(model(cap=0.25))
    blk = m.blocks[1].eval()
    h = torch.randn(1, 6, W)
    for mode in ('predictor', 'threshold'):
        blk.mod.eval_mode = mode
        _, _, full = blk.mod.select(h)
        _, _, part = blk.mod.select(h[:, :3])
        assert torch.equal(full[:, :3], part)


# ------------------------------------------------------------------ predictor, threshold, mismatch statistics
def test_predictor_bce_and_accuracy_hand_example():
    r = MoDRouting(4, 0.5)
    for p in r.parameters():
        torch.nn.init.zeros_(p)
    r.train()
    h = torch.randn(1, 4, 4)
    r.select(h)                                                        # all-zero predictor -> logit 0 -> BCE = ln 2
    assert abs(float(r.aux.detach()) - 0.6931471805599453) < 1e-12
    s = r.read_stats()
    assert s['pred_acc'] == 0.5 and s['pred_pos'] == 0.0 and abs(s['bce'] - 0.6931471805599453) < 1e-12


def test_threshold_is_the_ema_of_the_topk_boundary():
    r = MoDRouting(2, 0.5)
    with torch.no_grad():
        r.router.weight.copy_(torch.tensor([[1.0, 0.0]]))             # score = first feature
    r.train()
    h = torch.zeros(1, 4, 2)
    h[0, :, 0] = torch.tensor([0.9, 0.2, 0.6, 0.1])                    # k = 2: boundary between 0.6 and 0.2 -> 0.4
    r.select(h)
    assert abs(float(r.thr) - 0.4) < 1e-12 and float(r.thr_n) == 1     # first step: rate 1
    h[0, :, 0] = torch.tensor([1.9, 1.2, 1.6, 1.1])                    # boundary 1.4; second step rate max(1/2, .01)
    r.select(h)
    assert abs(float(r.thr) - (0.4 + 0.5 * (1.4 - 0.4))) < 1e-12


def test_eval_precision_recall_fraction_hand_example():
    r = MoDRouting(2, 0.5, eval_mode='threshold').eval()
    with torch.no_grad():
        r.router.weight.copy_(torch.tensor([[1.0, 0.0]]))
        r.thr.fill_(0.15)
    h = torch.zeros(1, 4, 2)
    h[0, :, 0] = torch.tensor([0.9, 0.2, 0.6, 0.1])                    # processed: 0, 1, 2; oracle top-2: 0, 2
    r.select(h)
    s = r.read_stats()
    assert s['eval_frac'] == 0.75 and abs(s['eval_precision'] - 2 / 3) < 1e-12 and s['eval_recall'] == 1.0


def test_eval_stats_do_not_clobber_the_training_window():
    r = MoDRouting(2, 0.5)
    r.train()
    r.select(torch.randn(1, 4, 2))
    r.eval()
    r.select(torch.randn(1, 4, 2))
    r.read_stats(reset=True, eval_only=True)
    s = r.read_stats(reset=False)
    assert s['bce'] > 0 and s['eval_frac'] is None


def test_evaluate_mod_reports_the_three_paths_and_restores_the_mode():
    from moelab.train import evaluate_mod

    class Val:
        def get(self, o, n, dev):
            g = torch.Generator().manual_seed(o)
            x = torch.randint(0, V, (n, 17), generator=g)
            return x[:, :16], x[:, 1:]
    m = trained_like(model(cap=0.25))
    out = evaluate_mod(m, Val(), {'seq': 16, 'eval_batch': 2}, torch.device('cpu'), 64)
    assert set(out) == {'predictor', 'threshold', 'topk'}
    assert out['topk']['val'] != out['predictor']['val']               # the mismatch is measurable
    assert all(0 < out[k]['frac'] < 1 for k in ('predictor', 'threshold'))
    assert m.mods()[0].mod.eval_mode == 'predictor' and m.training


def test_evaluate_mod_reuses_a_pass_the_caller_already_made():
    from moelab.train import evaluate, evaluate_mod

    calls = []

    class Val:
        def get(self, o, n, dev):
            calls.append(o)
            g = torch.Generator().manual_seed(o)
            x = torch.randint(0, V, (n, 17), generator=g)
            return x[:, :16], x[:, 1:]
    m = trained_like(model(cap=0.25))
    c, dev = {'seq': 16, 'eval_batch': 2}, torch.device('cpu')
    full = evaluate_mod(m, Val(), c, dev, 64)
    assert len(calls) == 3 * 2                                         # three paths x two batches
    calls.clear()
    st = []
    v = evaluate(m, Val(), c, dev, 64, mod_out=st)
    calls.clear()
    reused = evaluate_mod(m, Val(), c, dev, 64, base=(v, st))
    assert len(calls) == 2 * 2                                         # the predictor pass is not repeated
    assert reused == full


# ------------------------------------------------------------------ defaults do not change anything
def test_defaults_are_off_and_bit_identical():
    d = ModelCfg()
    assert (d.mod_capacity, d.mod_every, d.mod_eval) == (0.0, 2, 'predictor')
    torch.manual_seed(0)
    a = GPT(cfg(cap=0.0))
    torch.manual_seed(0)
    b = GPT(cfg(cap=0.0, every=3, eval_mode='threshold'))              # inert when mod_capacity == 0
    assert not a.mods() and list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    x, y = torch.randint(0, V, (2, 12)), torch.randint(0, V, (2, 12))
    assert torch.equal(a(x), b(x)) and torch.equal(a(x, y), b(x, y))
    assert float(a.aux_loss()) == 0.0 and 'mod' not in a.counts()
    assert not any('mod' in k for k in a.state_dict())


def test_mod_does_not_touch_the_rng_stream_of_the_rest_of_the_model():
    """Every weight a MoD run shares with its baseline initialises identically, and the global RNG ends in the same state."""
    torch.manual_seed(0)
    a = GPT(cfg(cap=0.0))
    after_a = torch.get_rng_state()
    torch.manual_seed(0)
    b = GPT(cfg(cap=0.5))
    assert torch.equal(after_a, torch.get_rng_state())
    for n, p in a.state_dict().items():
        assert torch.equal(p, b.state_dict()[n]), n
    assert not torch.equal(b.blocks[1].mod.router.weight, b.blocks[3].mod.router.weight)
    torch.manual_seed(7)
    GPT(cfg(cap=0.5))
    assert torch.initial_seed() == 7                                   # building MoD blocks does not reseed any generator


def test_non_mod_forward_is_the_plain_block():
    m = model(cap=0.0)
    x = torch.randn(2, 6, W)
    blk = m.blocks[0]
    want = x + blk.attn(blk.ln1(x))
    want = want + blk.ffn(blk.ln2(want))
    assert torch.equal(blk(x), want)


def test_state_dict_roundtrip_keeps_threshold():
    m = trained_like(model())
    m2 = model(seed=5)
    m2.load_state_dict(m.state_dict())
    assert all(torch.equal(a.mod.thr, b.mod.thr) for a, b in zip(m.mods(), m2.mods()))


@pytest.mark.parametrize('kw', [dict(cap=1.5), dict(cap=-0.1), dict(every=0), dict(eval_mode='nope')])
def test_bad_config_rejected(kw):
    with pytest.raises(ValueError):
        GPT(cfg(**kw))


# ------------------------------------------------------------------ FLOP accounting
def test_flops_per_token_accounting_hand_computed():
    c = cfg(cap=0.25, every=2)
    c = ModelCfg(vocab=V, n_layer=4, width=32, n_head=4, ffn='dense', d_ff=64, mod_capacity=0.25, mod_every=2)
    m, d = GPT(c), GPT(ModelCfg(vocab=V, n_layer=4, width=32, n_head=4, ffn='dense', d_ff=64))
    cm, cd = m.counts(), d.counts()
    f = mod_k(1024, 0.25) / 1024
    block_w = 3 * 32 * 32 + 32 * 32 + 3 * 32 * 64                    # qkv + proj + SwiGLU(32, 64)
    saved = 2 * (6 * (1 - f) * block_w + 12 * 32 * 1024 * (1 - f * f))
    assert cm['mod'] > 0 and cm['total'] == cd['total'] + cm['mod'] and cm['active'] == cd['active'] + cm['mod']
    assert abs(cm['flops_per_token'] - (cd['flops_per_token'] + 6 * cm['mod'] - saved)) < 1e-6
    assert cm['flops_per_token'] < cd['flops_per_token']


def test_moe_flops_count_only_the_selected_tokens():
    f = mod_k(1024, 0.125) / 1024
    c0 = cfg(cap=0.0, ffn='moe')
    c1 = cfg(cap=0.125, ffn='moe')
    cd, cm = GPT(c0).counts(), GPT(c1).counts()
    assert cm['flops_per_token'] < cd['flops_per_token'] and f == 0.125


# ------------------------------------------------------------------ arms
def test_arms_registered_and_unique():
    r = experiments.all_runs()
    w = arms.waves()
    assert w['mod'] == ['mod-c125', 'mod-c125-s1', 'mod-moe-c125', 'mod-moe-c125-s1']
    assert set(w['mod-refs']) <= set(r)
    for n in ('mod-c125', 'mod-moe-c125'):
        assert (r[n]['mod_capacity'], r[n]['mod_every'], r[n]['seed']) == (0.125, 2, 0)
        assert r[n + '-s1']['seed'] == 1 and r[n]['tokens'] == 30_000_000
    assert r['mod-moe-c125']['ffn'] == 'moe' and r['mod-c125']['ffn'] == 'dense' and not r['mod-moe-c125']['trace']
    for n in ('mod-fm-dense', 'mod-fm-moe'):
        assert 0 < r[n]['tokens'] < 30_000_000 and r[n]['tokens'] == r[n]['horizon'] and 'mod_capacity' not in r[n]


def test_flop_matched_tokens_equal_the_flop_ratio():
    from moelab.arms.mod import MOD, _dense, flop_matched_tokens
    from moelab.train import full_cfg, model_cfg
    with torch.device('meta'):
        f = [GPT(model_cfg(full_cfg(dict(_dense('x'), **kw)))).counts()['flops_per_token'] for kw in ({}, MOD)]
    n = flop_matched_tokens(False)
    assert abs(n * f[0] - 30_000_000 * f[1]) / (30_000_000 * f[1]) < 65_536 / 20e6


def test_mod_run_config_translates_to_model_cfg():
    from moelab.train import DEFAULTS, model_cfg
    c = model_cfg(dict(DEFAULTS, **experiments.all_runs()['mod-moe-c125']))
    assert (c.mod_capacity, c.mod_every, c.mod_eval, c.ffn) == (0.125, 2, 'predictor', 'moe')
    assert model_cfg(dict(DEFAULTS)).mod_capacity == 0.0


# ------------------------------------------------------------------ combinations
def test_hash_router_inside_mod_blocks_gets_the_chosen_tokens_ids():
    m = trained_like(GPT(ModelCfg(vocab=V, n_layer=L, width=W, n_head=4, ffn='moe', d_ff=64, mod_capacity=0.5,
                                  moe=MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash', hash_vocab=V))))
    tokens = torch.randint(0, V, (2, 8))
    m.train()
    assert m(tokens).shape == (2, 8, V)
    m.eval()
    assert m(tokens).shape == (2, 8, V)                                # masked path: ids of the processed tokens only
    assert_causal(m, tokens, 3)


@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_bf16_autocast_train_eval_and_generate(f32, ffn):
    m = trained_like(model(cap=0.25, ffn=ffn))
    for p in m.parameters():
        p.data = p.data.float()
    for b in m.mods():
        b.mod.thr.data = b.mod.thr.data.float()
    x, y = torch.randint(0, V, (2, 16)), torch.randint(0, V, (2, 16))
    m.train()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss = m(x, y) + m.aux_loss().float()
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert torch.isfinite(m(x, y))
        assert m.generate(x[:, :4], 3).shape == (2, 7)


# ------------------------------------------------------------------ interactions with other routers and monitoring
@pytest.mark.parametrize('router,extra', [('expert_choice', dict(balance='none', seq_aux=0.0, score='softmax')),
                                          ('relu', dict(balance='none', seq_aux=0.0))])
def test_mod_rejects_expert_choice_and_relu_routers(router, extra):
    with pytest.raises(ValueError, match='Mixture-of-Depths does not combine'):
        GPT(cfg(ffn='moe', router=router, **extra))
    GPT(cfg(ffn='dense', cap=0.0, router=router, **extra))            # without MoD blocks the check is not involved


def test_mod_rejects_monitoring_but_not_a_dense_mod_model():
    from moelab import monitoring
    with pytest.raises(ValueError, match='Mixture-of-Depths'):
        monitoring.enable_monitor(model(ffn='moe'))
    monitoring.enable_monitor(model(ffn='moe', cap=0.0))              # plain MoE still monitors
    monitoring.enable_monitor(model(ffn='dense'))                     # no MoE layers: nothing to attach, nothing to mis-count
