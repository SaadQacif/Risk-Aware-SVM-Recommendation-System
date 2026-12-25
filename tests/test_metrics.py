import itertools
import math

import numpy as np
import pytest

from rasvm.metrics import (
    bad_hit_rate_at_k,
    brier,
    dcg_at_k,
    ece,
    expected_discount,
    log_loss,
    ndcg_at_k,
    recall_at_k,
    reliability,
    topk_inclusion,
)


def brute_force(scores, k, fn):
    """Average of fn(order) over every ordering consistent with the scores (ties permuted)."""
    scores = np.asarray(scores, float)
    levels = sorted(set(scores), reverse=True)
    blocks = [np.flatnonzero(scores == v) for v in levels]
    vals = []
    for perms in itertools.product(*(itertools.permutations(b) for b in blocks)):
        order = np.concatenate([np.array(p, dtype=int) for p in perms])
        vals.append(fn(order[:k]))
    return float(np.mean(vals))


def plain_dcg(top, gains):
    return sum(gains[i] / math.log2(r + 2) for r, i in enumerate(top))


CASES = [
    ([3.0, 1.0, 2.0, 0.5], [7, 0, 3, 1], 2),  # no ties
    ([1.0, 1.0, 1.0, 1.0, 1.0], [31, 0, 3, 7, 1], 3),  # all tied
    ([2.0, 1.0, 1.0, 1.0, 0.0, 0.0], [0, 15, 1, 0, 3, 7], 3),  # tie group straddles the cut
    ([5.0, 5.0, 4.0, 4.0, 4.0], [1, 3, 0, 7, 15], 4),
]


@pytest.mark.parametrize("scores,gains,k", CASES)
def test_dcg_equals_average_over_tie_orders(scores, gains, k):
    want = brute_force(scores, k, lambda top: plain_dcg(top, gains))
    assert dcg_at_k(scores, gains, k) == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("scores,gains,k", CASES)
def test_counts_equal_average_over_tie_orders(scores, gains, k):
    flags = np.asarray(gains) >= 3
    want = brute_force(scores, k, lambda top: flags[top].sum())
    assert topk_inclusion(scores, k)[flags].sum() == pytest.approx(want, abs=1e-12)
    assert recall_at_k(scores, flags, k) == pytest.approx(want / flags.sum(), abs=1e-12)


def test_hand_worked_ndcg():
    # order 0, 2, 1 ; gains 3, 0, 1 at k=3: DCG = 3/log2(2) + 1/log2(3) + 0 ; ideal = same
    assert ndcg_at_k([3, 1, 2], [3, 0, 1], 3) == pytest.approx(1.0)
    # scores 1, 2, 3 put the items in order 2, 1, 0, so the gains come as 1, 0, 3:
    # DCG = 1/log2(2) + 0 + 3/log2(4) = 2.5 ; ideal = 3 + 1/log2(3)
    want = (1 + 3 / 2) / (3 + 1 / math.log2(3))
    assert ndcg_at_k([1, 2, 3], [3, 0, 1], 3) == pytest.approx(want)


def test_ndcg_bounds_and_degenerate_cases():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(1, 12)
        scores = rng.integers(0, 3, n).astype(float)  # many ties
        gains = rng.integers(0, 4, n).astype(float)
        k = int(rng.integers(1, n + 2))
        v = ndcg_at_k(scores, gains, k)
        if gains.sum() == 0:
            assert math.isnan(v)
        else:
            assert -1e-12 <= v <= 1 + 1e-12
            assert ndcg_at_k(gains, gains, k) == pytest.approx(1.0)  # ideal order scores 1
    with pytest.raises(ValueError):
        ndcg_at_k([1, 2], [1, -1], 2)


def test_constant_scores_give_the_random_ranking_value():
    gains = np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    # one relevant item among 10, k = 3: P(in top 3) = 0.3
    assert recall_at_k(np.zeros(10), gains > 0, 3) == pytest.approx(0.3)
    d = expected_discount(np.zeros(10), 3)
    assert np.allclose(d, (1 + 1 / math.log2(3) + 0.5) / 10)


def test_input_order_does_not_matter():
    rng = np.random.default_rng(4)
    scores = rng.integers(0, 4, 30).astype(float)
    gains = rng.integers(0, 5, 30).astype(float)
    perm = rng.permutation(30)
    assert ndcg_at_k(scores, gains, 10) == pytest.approx(ndcg_at_k(scores[perm], gains[perm], 10))


def test_bad_hit_rate():
    # top 2 of [0.9, 0.8, 0.1]: items 0 and 1; item 1 is bad -> 1/2
    assert bad_hit_rate_at_k([0.9, 0.8, 0.1], [False, True, True], 2) == pytest.approx(0.5)
    # fewer items than k: denominator is the number of items
    assert bad_hit_rate_at_k([0.9, 0.8], [True, False], 10) == pytest.approx(0.5)
    # ties across the cut: 1 slot left for 2 tied items, one of them bad -> 0.5 expected bad
    # items in a top 3, so the rate is 0.5 / 3
    assert bad_hit_rate_at_k([3, 2, 1, 1], [False, False, True, False], 3) == pytest.approx(1 / 6)
    assert math.isnan(bad_hit_rate_at_k([], [], 5))


def test_k_must_be_positive_and_nan_scores_rejected():
    with pytest.raises(ValueError):
        topk_inclusion([1.0], 0)
    with pytest.raises(ValueError):
        expected_discount([1.0, float("nan")], 1)


# --- calibration -------------------------------------------------------------------------------


def test_brier_and_log_loss_by_hand():
    p, y = np.array([0.9, 0.2, 0.5, 1.0]), np.array([1, 0, 1, 1])
    assert brier(p, y) == pytest.approx((0.01 + 0.04 + 0.25 + 0) / 4)
    assert log_loss(p, y) == pytest.approx(-(math.log(0.9) + math.log(0.8) + math.log(0.5)) / 4)
    assert log_loss([1.0], [0]) == math.inf


def test_ece_by_hand():
    # 2 bins: [0, .5) holds p = .1, .2, .3 with y = 0, 1, 0 ; [.5, 1] holds .8, .9 with y = 1, 1
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y = np.array([0, 1, 0, 1, 1])
    count, conf, freq = reliability(p, y, n_bins=2)
    assert list(count) == [3, 2]
    assert np.allclose(conf, [0.2, 0.85]) and np.allclose(freq, [1 / 3, 1.0])
    assert ece(p, y, n_bins=2) == pytest.approx(3 / 5 * abs(1 / 3 - 0.2) + 2 / 5 * 0.15)


def test_ece_edges_and_strategies():
    assert list(reliability([1.0, 0.0], [1, 0], n_bins=10)[0]) == [1, 1]  # p = 1 in last bin
    assert ece([0.0, 1.0], [0, 1]) == 0.0
    count, _, _ = reliability(np.linspace(0, 1, 100), np.zeros(100), n_bins=4, strategy="quantile")
    assert list(count) == [25, 25, 25, 25]
    with pytest.raises(ValueError):
        reliability([0.5], [1], strategy="other")
    # ties stay together under quantile binning
    p = np.r_[np.full(60, 0.3), np.linspace(0.5, 0.9, 40)]
    count, conf, _ = reliability(p, np.zeros(100), n_bins=4, strategy="quantile")
    assert count[0] == 60 and conf[0] == pytest.approx(0.3)
    assert count.sum() == 100


def test_ece_is_small_for_calibrated_predictions_and_large_otherwise():
    rng = np.random.default_rng(5)
    p = rng.uniform(size=200_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert ece(p, y) < 0.005
    assert ece(np.clip(p + 0.2, 0, 1), y) > 0.15


def test_probability_checks():
    with pytest.raises(ValueError):
        brier([1.2], [1])
    with pytest.raises(ValueError):
        brier([0.5], [2])
    with pytest.raises(ValueError):
        brier([0.5, 0.5], [1])
