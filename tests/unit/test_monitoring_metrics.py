"""Issue #23: every monitoring metric on a float64 CPU example whose answer is computed by hand (see the docstrings of
``moelab/metrics.py`` for the formulas)."""
import math

import numpy as np
import pytest
import torch

from moelab import metrics as M

pytestmark = pytest.mark.unit
D = torch.float64


def t(x, dtype=D):
    return torch.tensor(x, dtype=dtype)


def test_maxvio_issue_example_and_rows():
    assert float(M.maxvio(t([40, 30, 20, 10]))) == pytest.approx(0.6)            # mean 25, max 40
    out = M.maxvio(t([[2, 2, 2, 2], [8, 0, 0, 0]]))
    torch.testing.assert_close(out, t([0.0, 3.0]))                                # one expert took everything: E - 1
    assert float(M.maxvio(t([0, 0, 0, 0]))) == 0.0                              # empty layer: 0, not nan
    assert float(M.maxvio(torch.tensor([3, 1, 1, 3]))) == pytest.approx(0.5)     # integer counts accepted


def test_maxvio_by_scope_micro_batch_even_but_sequences_not(f64):
    # 2 sequences x 2 tokens, k=2, E=4: sequence 0 uses experts {0,1} twice each, sequence 1 uses {2,3}
    idx = torch.tensor([[0, 1], [0, 1], [2, 3], [2, 3]])
    mb, seq = M.maxvio_by_scope(idx, 2, 2, 4)
    assert float(mb) == 0.0                                                      # counts [2,2,2,2]
    torch.testing.assert_close(seq, t([1.0, 1.0]))                               # counts [2,2,0,0] -> mean 1, max 2
    assert seq.shape == (2,)


def test_summarize_mean_p95_max():
    mean, p95, mx = M.summarize(torch.arange(11, dtype=D))
    assert (float(mean), float(p95), float(mx)) == (5.0, 9.5, 10.0)


def test_selected_weight_stats_hand_values():
    st = M.selected_weight_stats(t([[2.0, 1.0, 1.0]]))                           # q = [.5, .25, .25]
    assert float(st['max_q']) == pytest.approx(0.5)
    assert float(st['ent_q']) == pytest.approx(-(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25)))   # 1.0397
    assert float(st['max1_max2']) == pytest.approx(2.0)
    assert float(st['rms']) == pytest.approx(math.sqrt(0.25 + 2 * 0.0625))       # 0.61237


def test_selected_weight_stats_even_mix_and_scale_invariance():
    k = 4
    st = M.selected_weight_stats(t([[1.0] * k, [3.0] * k]))
    assert float(st['max_q']) == pytest.approx(1 / k)
    assert float(st['ent_q']) == pytest.approx(math.log(k))
    assert float(st['max1_max2']) == pytest.approx(1.0)
    assert float(st['rms']) == pytest.approx(1 / math.sqrt(k))
    a = M.selected_weight_stats(t([[0.6, 0.3, 0.1]]))
    b = M.selected_weight_stats(t([[6.0, 3.0, 1.0]]) * 1.5)                        # route_scale / norm_topk do not matter
    for key in a:
        assert float(a[key]) == pytest.approx(float(b[key]))
    assert M.selected_weight_stats(t([[1.0], [1.0]]))['max1_max2'] is None       # k = 1: no second weight


def test_selected_weight_stats_mean_over_tokens():
    st = M.selected_weight_stats(t([[1.0, 1.0], [3.0, 1.0]]))                    # max q: .5 and .75
    assert float(st['max_q']) == pytest.approx(0.625)
    assert float(st['max1_max2']) == pytest.approx((1 + 3) / 2)


def test_topk_mass():
    Pn = t([[0.5, 0.3, 0.2, 0.0], [0.25, 0.25, 0.25, 0.25]])
    idx = torch.tensor([[0, 2], [1, 3]])
    assert float(M.topk_mass(Pn, idx)) == pytest.approx((0.7 + 0.5) / 2)


def test_param_norm_and_zero_fraction():
    assert float(M.param_norm([t([3.0, 4.0]), t([12.0])])) == pytest.approx(13.0)
    assert float(M.param_norm([])) == 0.0
    assert float(M.zero_fraction([t([0.0, 1.0, 0.0, 2.0]), t([0.0])])) == pytest.approx(0.6)   # 3 zeros of 5
    assert float(M.zero_fraction([])) == 0.0


def test_shared_routed_ratio_and_zero_denominator():
    shared = t([[3.0, 4.0], [0.0, 5.0], [6.0, 8.0]])                              # norms 5, 5, 10
    routed = t([[0.0, 2.0], [0.0, 0.0], [3.0, 4.0]])                              # norms 2, 0, 5
    r = M.shared_routed_ratio(shared, routed)
    assert float(r['sum_ratio']) == pytest.approx(2.5 + 2.0)                      # token 1 has a zero denominator
    assert (float(r['n_valid']), float(r['n_zero'])) == (2.0, 1.0)
    assert float(r['sum_shared']) == 20.0 and float(r['sum_routed']) == 7.0
    assert float(r['sum_ratio'] / r['n_valid']) == pytest.approx(2.25)           # mean ratio
    assert float(r['sum_shared'] / r['sum_routed']) == pytest.approx(20 / 7)     # ratio of means
    assert M.shared_routed_ratio(shared.reshape(1, 3, 2), routed.reshape(1, 3, 2))['n_valid'] == 2.0   # [B, T, C] too


def test_topk_flip_rates():
    A = torch.tensor([[0, 1], [2, 3], [4, 5]])
    B = torch.tensor([[1, 0], [2, 4], [6, 7]])                                    # overlaps 2, 1, 0 of k = 2
    r = M.topk_flip_rates(A, B)
    assert float(r['slot_flip']) == pytest.approx(1 - 3 / 6)
    assert float(r['token_flip']) == pytest.approx(2 / 3)                          # order inside a token does not count
    same = M.topk_flip_rates(A, A.flip(-1))
    assert float(same['slot_flip']) == 0.0 and float(same['token_flip']) == 0.0


def test_segment_norm_sums_and_ratios():
    o = t([[3.0, 4.0], [0.0, 5.0], [0.0, 0.0], [6.0, 8.0]])                       # expert 0: rows 0-1, expert 1: none, expert 2: rows 2-3
    counts = torch.tensor([2, 0, 2])
    s = M.segment_norm_sums(o, counts)
    torch.testing.assert_close(s.double(), t([10.0, 0.0, 10.0]))
    r = M.expert_norm_ratios(t([1.0, 2.0, 4.0, 0.0]), torch.tensor([5, 5, 5, 0]))  # expert 3 got nothing: ignored
    assert r == {'max_over_median': pytest.approx(2.0), 'min_over_median': pytest.approx(0.5)}
    r = M.expert_norm_ratios(t([1.0, 2.0, 3.0, 4.0]), torch.tensor([1, 1, 1, 1]))   # even count: median 2.5
    assert r['max_over_median'] == pytest.approx(1.6) and r['min_over_median'] == pytest.approx(0.4)
    assert math.isnan(M.expert_norm_ratios(t([0.0, 0.0]), torch.tensor([0, 0]))['max_over_median'])


def test_placements_and_rank_metrics():
    assert M.contiguous_placement(8, 4).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        M.contiguous_placement(6, 4)
    loads = M.rank_loads([10, 9, 1, 1], M.greedy_placement([10, 9, 1, 1], 2), 2)   # heaviest first, lightest rank with room
    assert sorted(loads.tolist()) == [10.0, 11.0]
    assert M.rank_loads([4, 4, 1, 1], M.contiguous_placement(4, 2), 2).tolist() == [8.0, 2.0]
    assert M.rank_maxvio([8.0, 2.0]) == pytest.approx((8 - 5) / 5)
    assert M.rank_maxvio([11.0, 10.0]) == pytest.approx(0.5 / 10.5)
    assert M.rank_maxvio([0.0, 0.0, 0.0]) == 0.0                                   # empty window: 0, not -1


def _old_ep_sim_greedy(load, gpus):
    """the loop that lived inline in analysis.ep_sim before issue #23 moved it to metrics.greedy_placement"""
    E = len(load)
    per = E // gpus
    g_load, g_cnt, pl = np.zeros(gpus), np.zeros(gpus), np.zeros(E, dtype=int)
    for e in np.argsort(load)[::-1]:
        ok = np.where(g_cnt < per)[0]
        j = ok[np.argmin(g_load[ok])]
        pl[e], g_load[j], g_cnt[j] = j, g_load[j] + load[e], g_cnt[j] + 1
    return pl


@pytest.mark.parametrize('seed', range(5))
def test_greedy_placement_identical_to_the_old_ep_sim_loop(seed):
    load = np.random.default_rng(seed).integers(0, 50, 64)
    assert np.array_equal(M.greedy_placement(load, 8), _old_ep_sim_greedy(load, 8))


def test_fanout_mean_and_max():
    idx = torch.tensor([[0, 1], [0, 2]])
    mean, mx = M.fanout(idx, torch.tensor([0, 0, 1, 1]), 2)                       # token 0: ranks {0}; token 1: ranks {0, 1}
    assert (float(mean), float(mx)) == (1.5, 2.0)


def test_uniform_reference_and_noise_floor():
    ref = M.uniform_reference(64, 8)
    assert ref['max_q'] == 0.125 and ref['topk_mass'] == 0.125
    assert ref['ent_q'] == pytest.approx(math.log(8)) and ref['rms'] == pytest.approx(1 / math.sqrt(8))
    assert ref['entropy'] == pytest.approx(math.log(64)) and ref['max1_max2'] == 1.0
    # E=4, k=2, N=100: p = .5, sqrt(2 ln 4) * sqrt(.5 / (100 * .5)) = 1.6651 * 0.1
    assert M.maxvio_noise_floor(100, 4, 2) == pytest.approx(math.sqrt(2 * math.log(4)) * 0.1)
    assert M.maxvio_noise_floor(100, 4, 4) == 0.0                                  # every expert chosen by every token


def test_noise_floor_is_close_to_sampled_random_routing():
    g = torch.Generator().manual_seed(0)
    E, k, N = 64, 8, 4096
    vals = []
    for _ in range(20):
        idx = torch.rand(N, E, generator=g).topk(k, -1).indices
        vals.append(float(M.maxvio(torch.bincount(idx.reshape(-1), minlength=E).double())))
    assert 0.6 * M.maxvio_noise_floor(N, E, k) < float(np.mean(vals)) < 1.15 * M.maxvio_noise_floor(N, E, k)


def test_capacity_overflow():
    r = M.capacity_overflow(torch.tensor([10, 2, 0, 4]), 4)
    assert float(r['dropped']) == 6.0 and float(r['dropped_frac']) == pytest.approx(6 / 16)
    assert float(r['n_over']) == 1.0 and float(r['demand_over_cap']) == pytest.approx(2.5)


def test_is_finite_scalar():
    assert bool(M.is_finite_scalar(t(1.0))) and not bool(M.is_finite_scalar(t(float('nan'))))
    assert not bool(M.is_finite_scalar(t(float('inf'))))
