import numpy as np
import pandas as pd
import pytest

from rasvm.features import RatingStats

TRAIN = pd.DataFrame(
    {"user": [1, 1, 1, 2, 2, 3], "item": [10, 20, 30, 10, 20, 10], "rating": [5, 3, 4, 1, 2, 4]}
)


def pooled(values, prior, m, s2):
    """Mean and variance of the ratings pooled with `prior` pseudo-ratings (mean m, var s2)."""
    values = np.asarray(values, float)
    n = len(values)
    mu = (values.sum() + prior * m) / (n + prior)
    var = (((values - mu) ** 2).sum() + prior * (s2 + (m - mu) ** 2)) / (n + prior)
    return mu, var


@pytest.mark.parametrize("prior", [0.0, 1.0, 5.0, 37.5])
def test_matches_hand_computation(prior):
    st = RatingStats(prior=prior).fit(TRAIN)
    m, s2 = TRAIN.rating.mean(), TRAIN.rating.var(ddof=0)
    assert st.global_mean_ == pytest.approx(m) and st.global_var_ == pytest.approx(s2)
    f = st.transform([1, 2, 3], [10, 20, 30])
    for row, (u, i) in enumerate([(1, 10), (2, 20), (3, 30)]):
        ur = TRAIN.loc[TRAIN.user == u, "rating"]
        ir = TRAIN.loc[TRAIN.item == i, "rating"]
        mu, var = pooled(ur, prior, m, s2)
        assert f.user_n[row] == len(ur)
        assert f.user_mean[row] == pytest.approx(mu) and f.user_var[row] == pytest.approx(var)
        mu, var = pooled(ir, prior, m, s2)
        assert f.item_n[row] == len(ir)
        assert f.item_mean[row] == pytest.approx(mu) and f.item_var[row] == pytest.approx(var)


def test_pooled_variance_is_the_variance_of_an_explicit_pooled_sample():
    # with an integer prior and pseudo-ratings placed at m +- sqrt(s2), pooling is literal
    st = RatingStats(prior=2).fit(TRAIN)
    m, s2 = st.global_mean_, st.global_var_
    sample = np.r_[TRAIN.loc[TRAIN.user == 1, "rating"], m - np.sqrt(s2), m + np.sqrt(s2)]
    f = st.transform([1], [10])
    assert f.user_mean[0] == pytest.approx(sample.mean())
    assert f.user_var[0] == pytest.approx(sample.var())


def test_prior_zero_gives_raw_means():
    f = RatingStats(prior=0).fit(TRAIN).transform([1], [20])
    assert f.user_mean[0] == pytest.approx(4.0) and f.item_mean[0] == pytest.approx(2.5)
    assert f.user_var[0] == pytest.approx(np.var([5, 3, 4]))


def test_unseen_user_and_item_fall_back_to_global():
    st = RatingStats(prior=3).fit(TRAIN)
    f = st.transform([99], [999])
    assert f.user_n[0] == 0 and f.item_n[0] == 0
    assert f.user_mean[0] == pytest.approx(st.global_mean_)
    assert f.item_var[0] == pytest.approx(st.global_var_)


def test_large_prior_shrinks_to_global():
    st = RatingStats(prior=1e9).fit(TRAIN)
    f = st.transform([1, 2], [10, 30])
    assert np.allclose(f.user_mean, st.global_mean_) and np.allclose(f.item_var, st.global_var_)


def test_features_do_not_depend_on_anything_but_the_training_ratings():
    rng = np.random.default_rng(1)
    pairs_u, pairs_i = rng.choice([1, 2, 3, 4], 50), rng.choice([10, 20, 30, 40], 50)
    a = RatingStats().fit(TRAIN).transform(pairs_u, pairs_i)
    b = RatingStats().fit(TRAIN.sample(frac=1, random_state=3)).transform(pairs_u, pairs_i)
    pd.testing.assert_frame_equal(a, b)  # row order of training data is irrelevant


def test_errors():
    with pytest.raises(ValueError):
        RatingStats(prior=-1)
    with pytest.raises(RuntimeError):
        RatingStats().transform([1], [1])
    with pytest.raises(ValueError):
        RatingStats().fit(TRAIN.iloc[:0])
    with pytest.raises(ValueError):
        RatingStats().fit(TRAIN).transform([1, 2], [10])
