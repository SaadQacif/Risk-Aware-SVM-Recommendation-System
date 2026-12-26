import numpy as np
import pandas as pd
import pytest

from rasvm.synthetic import LEVELS, fit_world


@pytest.fixture(scope="module", params=[False, True], ids=["one-scale", "item-scale"])
def world_and_train(request):
    rng = np.random.default_rng(0)
    nu, ni = 80, 60
    P, Q = rng.normal(size=(nu, 3)), rng.normal(size=(ni, 3))
    z = 3.5 + 0.5 * rng.normal(size=(nu, 1)) + 0.5 * rng.normal(size=(1, ni)) + 0.4 * P @ Q.T
    mask = rng.random((nu, ni)) < 0.4
    u, i = np.nonzero(mask)
    r = np.clip(np.round(z[u, i] + rng.normal(0, 0.8, len(u))), 1, 5)
    train = pd.DataFrame({"user": u + 1, "item": i + 1, "rating": r})
    return fit_world(train, rank=3, lam=5.0, item_scale=request.param), train


def test_distributions_are_valid(world_and_train):
    w, _ = world_and_train
    a, b = np.meshgrid(np.arange(len(w.users)), np.arange(len(w.items)), indexing="ij")
    D = w.dist(a.ravel(), b.ravel())
    assert np.all(D >= 0) and np.allclose(D.sum(axis=1), 1)
    assert np.all(np.diff(w.theta) > 0) and np.all(w.s > 0) and w.s.shape == (len(w.items),)


def test_thresholds_reproduce_the_training_marginal(world_and_train):
    w, train = world_and_train
    a = pd.Index(w.users).get_indexer(train.user)
    b = pd.Index(w.items).get_indexer(train.item)
    model = w.dist(a, b).mean(axis=0)
    data = np.bincount(np.searchsorted(LEVELS, train.rating), minlength=5) / len(train)
    assert np.allclose(model, data, atol=1e-9)


def test_sampling_matches_the_distributions(world_and_train):
    w, _ = world_and_train
    rng = np.random.default_rng(1)
    draws = np.stack([w.sample_ratings(rng) for _ in range(400)])  # 400 x users x items
    a, b = 3, 7
    emp = np.bincount(draws[:, a, b].astype(int) - 1, minlength=5) / 400
    true = w.dist(np.array([a]), np.array([b]))[0]
    # four standard errors of a proportion with n = 400
    assert np.all(np.abs(emp - true) <= 4 * np.sqrt(true * (1 - true) / 400) + 1e-3)


def test_missingness_modes(world_and_train):
    w, _ = world_and_train
    rng = np.random.default_rng(2)
    R = w.sample_ratings(rng)
    n = np.full(len(w.users), 20)
    mar = w.observe(R, n, "mar", rng)
    mnar = w.observe(R, n, "mnar", rng)
    assert len(mar) == len(mnar) == 20 * len(w.users)
    assert not mar.duplicated(["user", "item"]).any()
    # self-selection makes observed ratings higher on average than random exposure
    assert mnar.rating.mean() > mar.rating.mean() + 0.2
    with pytest.raises(ValueError):
        w.observe(R, n, "other", rng)


def test_one_scale_world_ranks_identically_under_every_risk_functional():
    """Proposition 8: in a location family, mean, CVaR and P(r <= 2) give the same order."""
    from rasvm.risk import lower_cvar, mean, prob_at_most

    rng = np.random.default_rng(3)
    u, i = rng.integers(1, 41, 600), rng.integers(1, 31, 600)
    train = pd.DataFrame({"user": u, "item": i, "rating": rng.integers(1, 6, 600).astype(float)})
    train = train.drop_duplicates(["user", "item"])
    w = fit_world(train, rank=2, lam=5.0)
    b = np.arange(len(w.items))
    D = w.dist(np.zeros(len(b), int), b)
    order = np.argsort(-mean(LEVELS, D))
    for s in (lower_cvar(LEVELS, D, 0.1), lower_cvar(LEVELS, D, 0.3), -prob_at_most(LEVELS, D, 2)):
        assert np.all(np.diff(s[order]) <= 1e-12)
