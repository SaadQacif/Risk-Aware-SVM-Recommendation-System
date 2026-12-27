import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

from rasvm.models import SVOR, FrankHallSVM, GaussianMF
from rasvm.models.svm import (
    Design,
    Platt,
    UserGenreAffinity,
    crossfit_designs,
    exceedance_to_dist,
    rearrange,
    svor_objective,
)


def ordinal_world(n_users=150, n_items=90, n_genres=4, density=0.35, seed=0):
    """Ratings 1..5 from a latent low-rank model with genre effects, cut at fixed thresholds."""
    rng = np.random.default_rng(seed)
    G = (rng.random((n_items, n_genres)) < 0.35).astype(int)
    taste = rng.normal(0, 1.0, (n_users, n_genres))
    z = 0.8 * rng.normal(size=(n_users, 1)) + 0.8 * rng.normal(size=(1, n_items)) + taste @ G.T
    mask = rng.random(z.shape) < density
    u, i = np.nonzero(mask)
    latent = z[u, i] + rng.logistic(size=len(u))
    r = 1 + np.searchsorted(np.array([-1.5, -0.5, 0.5, 1.5]), latent)
    genres = pd.DataFrame(
        G, index=np.arange(1, n_items + 1), columns=[f"g{k}" for k in range(n_genres)]
    )
    return pd.DataFrame({"user": u + 1, "item": i + 1, "rating": r.astype(float)}), genres


def split(df, frac=0.2, seed=1):
    m = np.random.default_rng(seed).random(len(df)) < frac
    return df[~m].reset_index(drop=True), df[m].reset_index(drop=True)


def mean_log_loss(levels, P, r):
    return -np.log(P[np.arange(len(r)), np.searchsorted(levels, r)]).mean()


# --- pieces -------------------------------------------------------------------------------------


def test_platt_recovers_the_sigmoid():
    rng = np.random.default_rng(0)
    f = rng.normal(0, 2, 50_000)
    y = (rng.random(len(f)) < expit(-(-1.3 * f + 0.4))).astype(int)  # A = -1.3, B = 0.4
    p = Platt().fit(f, y)
    assert p.A_ == pytest.approx(-1.3, abs=0.04) and p.B_ == pytest.approx(0.4, abs=0.04)


def test_rearrangement_never_increases_convex_loss():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        G = np.sort(rng.random(4))[::-1]  # true, non-increasing
        H = np.clip(G + rng.normal(0, 0.2, 4), -0.2, 1.2)
        R = rearrange(H[None])[0]
        assert np.all(np.diff(R) <= 0) and R.min() >= 0 and R.max() <= 1
        for phi in (np.abs, np.square, lambda x: np.abs(x) ** 3):
            assert phi(R - G).sum() <= phi(H - G).sum() + 1e-12


def test_exceedance_to_dist_is_valid():
    H = rearrange(np.random.default_rng(2).random((100, 4)))
    P = exceedance_to_dist(H)
    assert np.all(P >= -1e-15) and np.allclose(P.sum(axis=1), 1)
    assert np.allclose(1 - P[:, 0], H[:, 0])  # P(r > v_1)


def test_svor_gradient():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 6))
    y = rng.integers(0, 5, 200)
    for C in (0.01, 1.0):
        p = rng.normal(size=6 + 4)
        num = approx_fprime(p, lambda q, C=C: svor_objective(q, X, y, 5, C)[0], 1e-6)
        assert np.allclose(svor_objective(p, X, y, 5, C)[1], num, rtol=1e-4, atol=1e-4)


def test_affinity_by_hand():
    genres = pd.DataFrame({"a": [1, 0], "b": [1, 1]}, index=[10, 20])
    train = pd.DataFrame({"user": [1, 1, 2], "item": [10, 20, 10], "rating": [5.0, 2.0, 3.0]})
    item_mean = pd.Series({10: 4.0, 20: 3.0})
    aff = UserGenreAffinity(genres, prior=1.0).fit(train, item_mean)
    # user 1: genre a -> residual +1 over 1 rating -> 1/(1+1); genre b -> (+1 - 1)/(2+1) = 0
    assert aff.table_.loc[1, "a"] == pytest.approx(0.5)
    assert aff.table_.loc[1, "b"] == pytest.approx(0.0)
    # transform multiplies by the item's flags: item 20 has no genre a
    assert np.allclose(aff.transform([1, 1], [10, 20]), [[0.5, 0.0], [0.0, 0.0]])


def test_design_training_rows_never_see_their_own_rating():
    df, genres = ordinal_world(seed=4)
    a = Design(genres, seed=7).dense_oof(df)
    changed = df.copy()
    changed.loc[11, "rating"] = 6 - changed.loc[11, "rating"]
    b = Design(genres, seed=7).dense_oof(changed)
    assert np.allclose(a[11], b[11])
    assert not np.allclose(a, b)


def test_calibration_labels_never_reach_the_fold_they_calibrate():
    """Changing the ratings of one calibration fold leaves that fold's training design, and so
    its fitted SVM, exactly as it was (audit of Dec 26, 2026)."""
    df, genres = ordinal_world(seed=4)
    a = crossfit_designs(genres, df, 5, seed=0)
    hold = a[2][0]
    changed = df.copy()
    changed.loc[hold, "rating"] = 6 - changed.loc[hold, "rating"]
    b = crossfit_designs(genres, changed, 5, seed=0)
    assert (a[2][1] != b[2][1]).nnz == 0 and (a[2][2] != b[2][2]).nnz == 0
    assert any((x[1] != y[1]).nnz > 0 for x, y in zip(a, b, strict=True))


# --- whole models -------------------------------------------------------------------------------


@pytest.mark.parametrize("cls,C", [(FrankHallSVM, 0.005), (SVOR, 0.01)])
def test_svm_distributions_are_valid_and_informative(cls, C):
    df, genres = ordinal_world(seed=5)
    train, test = split(df)
    m = cls(genres, C=C).fit(train)
    levels, P = m.predict_dist(test.user, test.item)
    assert list(levels) == [1, 2, 3, 4, 5]
    assert np.all(P >= -1e-12) and np.allclose(P.sum(axis=1), 1)
    marg = np.bincount(np.searchsorted(levels, train.rating), minlength=5) / len(train)
    ll_model = mean_log_loss(levels, P, test.rating.to_numpy())
    ll_marg = mean_log_loss(levels, np.tile(marg, (len(test), 1)), test.rating.to_numpy())
    assert ll_model < ll_marg - 0.1
    assert np.allclose(m.predict(test.user, test.item), P @ levels)


def test_frank_hall_raw_exceedances_are_rearranged():
    df, genres = ordinal_world(seed=6)
    train, test = split(df)
    m = FrankHallSVM(genres, C=0.05).fit(train)
    H = m.exceedance(test.user, test.item)
    _, P = m.predict_dist(test.user, test.item)
    assert np.allclose(exceedance_to_dist(rearrange(H)), P)


def test_svor_distribution_is_monotone_in_the_score():
    df, genres = ordinal_world(seed=8)
    m = SVOR(genres, C=0.01).fit(df)
    users, items = df.user[:300].to_numpy(), df.item[:300].to_numpy()
    s = m.score(users, items)
    _, P = m.predict_dist(users, items)
    order = np.argsort(s)
    cdf = np.cumsum(P[order], axis=1)[:, :-1]
    sign = np.sign(m.beta_)
    # a higher score moves the distribution one way only (stochastic order)
    assert np.all(sign * np.diff(cdf, axis=0) <= 1e-12) or np.all(
        sign * np.diff(cdf, axis=0) >= -1e-12
    )


def test_gaussian_mf_distribution():
    df, genres = ordinal_world(seed=9)
    train, test = split(df)
    m = GaussianMF(rank=3, lam=5, n_iter=10).fit(train)
    levels, P = m.predict_dist(test.user, test.item)
    assert np.allclose(P.sum(axis=1), 1) and np.all(P >= 0)
    assert m.sigma_ > 0
    # the out-of-fold sigma is at least the in-sample residual scale
    ins = train.rating.to_numpy() - m.mf_.predict(train.user, train.item)
    assert m.sigma_ >= np.sqrt(np.mean(ins**2))


def test_rearrangement_exchange_argument_on_all_small_cases():
    # exhaustive version of the proof on a grid: every inverted pair swap does not increase loss
    vals = np.linspace(0, 1, 5)
    for g in itertools.product(vals, repeat=3):
        G = np.sort(np.array(g))[::-1]
        for h in itertools.product(vals, repeat=3):
            H = np.array(h)
            assert np.abs(rearrange(H[None])[0] - G).sum() <= np.abs(H - G).sum() + 1e-12
