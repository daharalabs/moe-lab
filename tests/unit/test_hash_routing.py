import pytest
import torch

from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg
from tests.helpers import assert_causal

torch.set_default_dtype(torch.float64)


def layer(E=16, k=4, seed=0, vocab=50, **kw):
    c = MoECfg(n_experts=E, top_k=k, d_expert=8, router='hash', hash_seed=seed, hash_vocab=vocab, route_scale=1.0, **kw)
    return MoE(16, c, 1)


def test_same_token_same_experts():
    m = layer()
    tok = torch.tensor([3, 7, 3, 3, 7])
    _, _, idx, _ = m.route(torch.randn(5, 16), tok)
    assert torch.equal(idx[0], idx[2]) and torch.equal(idx[0], idx[3]) and torch.equal(idx[1], idx[4])


def test_distinct_experts_and_weights():
    m = layer()
    _, _, idx, w = m.route(torch.randn(50, 16), torch.arange(50))
    assert all(len(set(r.tolist())) == 4 for r in idx)
    assert torch.allclose(w, torch.full_like(w, 0.25))


def test_seed_changes_table_and_is_deterministic():
    assert torch.equal(layer(seed=1).hash_table, layer(seed=1).hash_table)
    assert not torch.equal(layer(seed=1).hash_table, layer(seed=2).hash_table)


def test_router_gets_no_gradient_and_no_aux():
    m = layer(seq_aux=1e-4)
    m.train()
    x = torch.randn(2, 5, 16, requires_grad=True)
    m(x, torch.randint(0, 50, (2, 5))).sum().backward()
    assert m.router.grad is None or float(m.router.grad.abs().max()) == 0
    assert float(m.aux) == 0
    assert m.w_gu.grad is not None


def test_uniform_tokens_uniform_load():
    m = layer(E=16, k=4, vocab=1600)
    m.eval()
    m(torch.randn(1, 1600, 16), torch.arange(1600).view(1, -1))
    cnt = torch.tensor(m.read_stats()['counts'], dtype=torch.float64)
    assert float((cnt.max() - cnt.mean()) / cnt.mean()) < 0.25 and int((cnt == 0).sum()) == 0


def test_causal_model_and_layer():
    cfg = ModelCfg(vocab=97, n_layer=2, width=32, n_head=4, ffn='moe', d_ff=64,
                   moe=MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash', hash_vocab=97))
    m = GPT(cfg)
    assert_causal(m, torch.randint(0, 97, (2, 12)), 5)
    ml = layer()
    toks = torch.randint(0, 50, (2, 8))
    assert_causal(lambda x: ml(x, toks), torch.randn(2, 8, 16), 3)


def test_other_routers_unchanged_by_token_arg():
    c = MoECfg(n_experts=8, top_k=2, d_expert=8, balance='none', seq_aux=0.0)
    m = MoE(16, c, 1)
    x = torch.randn(2, 5, 16)
    assert torch.equal(m(x), m(x, torch.zeros(2, 5, dtype=torch.long)))


def test_arms_registered_and_configurable():
    from moelab import arms, experiments
    from moelab.train import DEFAULTS, model_cfg
    r = experiments.all_runs()
    assert set(arms.waves()['hash']) <= set(r)
    c = dict(DEFAULTS, **r['rt-hash'])
    assert model_cfg(c).moe.router == 'hash' and c['balance'] == 'none'


def _old_table(seed, vocab, E, k):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(vocab, E, generator=g).argsort(-1)[:, :k]


def test_table_independent_of_default_dtype_and_global_seed():
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        a = layer(seed=3).hash_table
        torch.set_default_dtype(torch.float32)
        torch.manual_seed(123)
        b = layer(seed=3).hash_table
        # the table the float32 training runs always had (so earlier results stay valid)
        assert torch.equal(a, b) and torch.equal(b, _old_table(3, 50, 16, 4))
    finally:
        torch.set_default_dtype(prev)


def test_missing_and_out_of_range_ids():
    m = layer()
    with pytest.raises(ValueError, match='token ids'):
        m(torch.randn(1, 4, 16))
    with pytest.raises(ValueError, match='outside'):
        m(torch.randn(1, 4, 16), torch.tensor([[1, 2, 3, 50]]))
    with pytest.raises(ValueError, match='outside'):
        m(torch.randn(1, 4, 16), torch.tensor([[1, 2, 3, -1]]))


def test_unsupported_options_rejected():
    m = layer()
    m.prob_tau = 1.0
    with pytest.raises(ValueError):
        m(torch.randn(1, 4, 16), torch.zeros(1, 4, dtype=torch.long))
    m.prob_tau, m.keep = 0.0, torch.ones(16, dtype=torch.bool)
    with pytest.raises(ValueError):
        m(torch.randn(1, 4, 16), torch.zeros(1, 4, dtype=torch.long))


def test_mixed_moe_and_dense_layers_and_generate():
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash', hash_vocab=97)
    for kw in (dict(ffn='moe', moe_layers=(1,)), dict(ffn='dense')):
        m = GPT(ModelCfg(vocab=97, n_layer=3, width=32, n_head=4, d_ff=64, moe=mc, **kw))
        idx = torch.randint(0, 97, (2, 8))
        assert m(idx).shape == (2, 8, 97)
        assert m(idx, idx).dim() == 0
        assert m.generate(idx, 3).shape == (2, 11)


def test_vocab_larger_than_hash_vocab_rejected():
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash', hash_vocab=50)
    with pytest.raises(ValueError):
        GPT(ModelCfg(vocab=97, n_layer=1, width=32, n_head=4, ffn='moe', moe=mc))


def test_hash_stats_have_no_entropy_or_z():
    m = layer()
    m(torch.randn(1, 6, 16), torch.arange(6).view(1, -1))
    st = m.read_stats()
    assert st['entropy'] is None and st['z'] is None


def test_hash_rejects_group_limited_routing():
    with pytest.raises(ValueError, match='group'):
        layer(n_group=4, topk_group=2)


def test_hash_vocab_defaults_to_the_model_vocab():
    """hash_vocab = 0 (the default) means 'the model's vocabulary': one source of truth instead of two constants."""
    from dataclasses import replace

    from moelab import train
    assert MoECfg().hash_vocab == 0 and train.DEFAULTS['hash_vocab'] == 0
    mc = MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash')
    m = GPT(ModelCfg(vocab=97, n_layer=2, width=32, n_head=4, ffn='moe', moe=mc))
    assert m.cfg.moe.hash_vocab == 97 and mc.hash_vocab == 0              # the caller's config is not modified
    assert all(b.ffn.hash_table.shape == (97, 2) for b in m.blocks)
    idx = torch.randint(0, 97, (2, 8))
    assert m(idx).shape == (2, 8, 97)
    big = GPT(replace(m.cfg, vocab=130, moe=replace(mc, hash_vocab=0)))      # another vocabulary: nothing else to change
    assert big.blocks[0].ffn.hash_table.shape == (130, 2)
    c = train.full_cfg(dict(ffn='moe', router='hash', vocab=97, n_experts=8, top_k=2, d_expert=8, n_layer=2, width=32, n_head=4))
    assert train.model_cfg(c).moe.hash_vocab == 0                         # resolved by GPT, so a stored cfg stays as written


def test_deriving_the_vocab_leaves_the_table_unchanged():
    """The committed hash runs used hash_vocab=50304 = the vocab: the table of token id t depends only on the seed, so the old
    explicit value and the derived one give the same rows, and a bigger table only adds rows after them."""
    big = layer(vocab=200, seed=3).hash_table
    small = layer(vocab=50, seed=3).hash_table
    assert torch.equal(big[:50], small)
    derived = GPT(ModelCfg(vocab=50, n_layer=1, width=32, n_head=4, ffn='moe',
                           moe=MoECfg(n_experts=16, top_k=4, d_expert=8, router='hash', hash_seed=3, route_scale=1.0)))
    assert torch.equal(derived.blocks[0].ffn.hash_table, small)


def test_explicit_too_small_hash_vocab_still_rejected_and_bare_layer_needs_a_vocab():
    with pytest.raises(ValueError, match='hash_vocab'):
        MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash'), 1)       # no model around to take the vocab from
