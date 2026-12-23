import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rasvm.data.movielens import MovieLens100K
from rasvm.evaluate import evaluate_p1, evaluate_p2, movielens_gain
from rasvm.metrics import ndcg_at_k

TEST = pd.DataFrame(
    {
        "user": [1, 1, 1, 2, 2],
        "item": [10, 20, 30, 10, 40],
        "rating": [5, 1, 3, 2, 4],
    }
)


def test_p1_per_user_values():
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.7])
    out = evaluate_p1(TEST, scores, k=2)
    u1 = out[out.user == 1].iloc[0]
    assert u1.n_items == 3
    # top 2 for user 1: items 10 (r=5) and 20 (r=1, disliked)
    assert u1.bad_hit == pytest.approx(0.5)
    assert u1.ndcg == pytest.approx(ndcg_at_k([0.9, 0.8, 0.1], movielens_gain([5, 1, 3]), 2))
    u2 = out[out.user == 2].iloc[0]
    # user 2 has 2 items, both in the top 2; item 10 (r=2) is disliked
    assert u2.bad_hit == pytest.approx(0.5)


def test_p1_does_not_depend_on_row_order():
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=len(TEST))
    perm = rng.permutation(len(TEST))
    a = evaluate_p1(TEST, scores)
    b = evaluate_p1(TEST.iloc[perm].reset_index(drop=True), scores[perm])
    pd.testing.assert_frame_equal(a, b)


def test_p1_custom_cut_and_gain():
    out = evaluate_p1(TEST, np.zeros(5), k=1, bad=lambda r: r <= 3, gain=lambda r: r)
    # all tied, k = 1: expected bad share = share of disliked items
    assert out.set_index("user").bad_hit.to_dict() == pytest.approx({1: 2 / 3, 2: 1 / 2})


def test_p1_score_length_checked():
    with pytest.raises(ValueError):
        evaluate_p1(TEST, [0.1, 0.2])


TRAIN = pd.DataFrame({"user": [1, 1, 2], "item": [50, 60, 50], "rating": [5, 4, 3]})
ITEMS = np.array([10, 20, 30, 40, 50, 60])
USERS = np.array([1, 2])


def test_p2_excludes_training_items():
    S = np.zeros((2, 6))
    S[0] = [0.1, 0.2, 0.3, 0.4, 9.0, 8.0]  # items 50 and 60 score highest but are in train
    S[1] = [0.5, 0.0, 0.0, 0.6, 9.0, 0.0]
    per_user, _ = evaluate_p2(TRAIN, TEST, USERS, ITEMS, S, k=1)
    pu = per_user.set_index("user")
    # user 1: relevant held-out = {10} (rating 5); top 1 among non-train items is 40 -> recall 0
    assert pu.loc[1, "recall"] == 0.0 and pu.loc[1, "n_relevant"] == 1
    # user 2: relevant = {40} (rating 4); top 1 among non-train items is 40 -> recall 1
    assert pu.loc[2, "recall"] == 1.0 and pu.loc[2, "ndcg"] == pytest.approx(1.0)


def test_p2_coverage_by_hand():
    S = np.zeros((2, 6))
    S[0] = [3, 2, 1, 0, 0, 0]
    S[1] = [0, 0, 0, 5, 0, 0]  # user 2: item 40 first, then a five-way tie
    _, cov = evaluate_p2(TRAIN, TEST, USERS, ITEMS, S, k=2)
    # user 1 candidates 10..40 -> top 2 = {10, 20} surely.
    # user 2 candidates 10,20,30,40,60 -> 40 surely, then one of {10,20,30,60} w.p. 1/4 each.
    # P(covered): 10 -> 1, 20 -> 1, 30 -> 1/4, 40 -> 1, 50 -> 0, 60 -> 1/4
    assert cov == pytest.approx((1 + 1 + 0.25 + 1 + 0 + 0.25) / 6)


def test_p2_user_without_relevant_items_is_left_out():
    test = TEST[TEST.user == 1]
    per_user, _ = evaluate_p2(TRAIN, test, USERS, ITEMS, np.zeros((2, 6)), k=3)
    assert list(per_user.user) == [1]


def test_p2_shape_checked():
    with pytest.raises(ValueError):
        evaluate_p2(TRAIN, TEST, USERS, ITEMS, np.zeros((3, 6)))


# --- sanity checks on the real u1 fold ---------------------------------------------------------

ROOT = os.environ.get("RASVM_DATA", "data")
needs_data = pytest.mark.skipif(
    not (Path(ROOT) / "ml-100k").is_dir(), reason="ml-100k not installed"
)


@needs_data
def test_constant_scores_on_u1_give_the_exact_random_baseline():
    f = MovieLens100K(ROOT).fold("u1")
    p1 = evaluate_p1(f.test, np.zeros(len(f.test)), k=10).set_index("user")
    share = (f.test.rating <= 2).groupby(f.test.user).mean()
    assert np.allclose(p1.bad_hit, share.loc[p1.index], atol=1e-12)

    items, users = np.arange(1, 1683), np.arange(1, 944)
    p2, cov = evaluate_p2(f.train, f.test, users, items, np.zeros((943, 1682)), k=10)
    n_cand = 1682 - f.train.groupby("user").size().reindex(p2.user, fill_value=0).to_numpy()
    assert np.allclose(p2.recall, np.minimum(10, n_cand) / n_cand, atol=1e-12)
    assert 0.99 < cov <= 1.0
