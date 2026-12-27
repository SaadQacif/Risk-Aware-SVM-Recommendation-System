import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime, minimize
from scipy.special import expit

from rasvm.models import BiasedMF, Biases, ItemKNN, ItemMean, OrdinalLogit, Popularity
from rasvm.models.mf import _solve_block
from rasvm.models.ordinal import nll_and_grad


def low_rank_ratings(n_users=120, n_items=80, rank=3, density=0.4, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(size=(n_users, rank)), rng.normal(size=(n_items, rank))
    bu, bi = rng.normal(0, 0.5, n_users), rng.normal(0, 0.5, n_items)
    R = 3.0 + bu[:, None] + bi[None, :] + P @ Q.T * 0.5
    mask = rng.random(R.shape) < density
    u, i = np.nonzero(mask)
    r = R[u, i] + rng.normal(0, noise, len(u)) if noise else R[u, i]
    return pd.DataFrame({"user": u + 1, "item": i + 1, "rating": r}), R


# --- simple baselines ---------------------------------------------------------------------------

TOY = pd.DataFrame({"user": [1, 1, 2, 2, 3], "item": [1, 2, 1, 3, 1], "rating": [5, 3, 4, 2, 1]})


def test_popularity_counts_and_unseen():
    assert list(Popularity().fit(TOY).predict([9, 9, 9], [1, 3, 99])) == [3.0, 1.0, 0.0]


def test_item_mean_matches_features():
    m = ItemMean(prior=0).fit(TOY)
    assert m.predict([1, 1], [1, 3]) == pytest.approx([10 / 3, 2.0])


def test_biases_exact_without_regularisation():
    # with lam = 0 and a design where the bias model is exact, the fit reproduces the data
    users, items = np.meshgrid(np.arange(1, 6), np.arange(1, 8), indexing="ij")
    bu, bi = np.array([0.5, -0.2, 0.0, 1.0, -1.3]), np.linspace(-1, 1, 7)
    r = 3 + bu[:, None] + bi[None, :]
    df = pd.DataFrame({"user": users.ravel(), "item": items.ravel(), "rating": r.ravel()})
    m = Biases(lam_u=0, lam_i=0, max_iter=500, tol=0).fit(df)
    assert np.allclose(m.predict(df.user, df.item), df.rating, atol=1e-8)


def test_biases_objective_never_increases_and_hits_the_stationary_point():
    df, _ = low_rank_ratings(noise=0.3)
    m = Biases(lam_u=3, lam_i=7, max_iter=300, tol=0).fit(df)
    h = np.array(m.history_)
    assert np.all(np.diff(h) <= 1e-9 * h[:-1])
    # first-order conditions: (n_u + lam_u) b_u = sum (r - mu - b_i) and the item analogue
    u = m.users_.get_indexer(df.user)
    i = m.items_.get_indexer(df.item)
    res = df.rating.to_numpy() - m.mu_ - m.bu_[u] - m.bi_[i]
    assert np.allclose(np.bincount(u, res), 3 * m.bu_, atol=1e-6)
    assert np.allclose(np.bincount(i, res), 7 * m.bi_, atol=1e-6)


def test_biases_unseen_get_zero_bias():
    m = Biases().fit(TOY)
    assert m.predict([99], [99])[0] == pytest.approx(m.mu_)


# --- matrix factorisation -----------------------------------------------------------------------


def test_mf_objective_never_increases():
    df, _ = low_rank_ratings(noise=0.2)
    m = BiasedMF(rank=4, lam=2.0, n_iter=25, seed=1).fit(df)
    h = np.array(m.history_)
    assert np.all(np.diff(h) <= 1e-9 * h[:-1])
    assert h[-1] < 0.2 * h[0]


def test_mf_recovers_a_low_rank_matrix():
    df, R = low_rank_ratings(n_users=150, n_items=100, rank=3, density=0.5, seed=2)
    m = BiasedMF(rank=3, lam=0.1, n_iter=60, seed=0).fit(df)
    users, items = np.meshgrid(np.arange(150), np.arange(100), indexing="ij")
    pred = m.predict(users.ravel() + 1, items.ravel() + 1).reshape(R.shape)
    seen = np.zeros(R.shape, bool)
    seen[df.user - 1, df.item - 1] = True
    assert np.sqrt(np.mean((pred - R)[~seen] ** 2)) < 0.05  # held-out entries


def test_mf_block_step_is_the_exact_minimiser():
    df, _ = low_rank_ratings(noise=0.2, seed=3)
    m = BiasedMF(rank=2, lam=1.5, n_iter=3, seed=0).fit(df)
    base = m.objective(df)
    rng = np.random.default_rng(0)
    for _ in range(20):  # perturbing one user's block after its exact solve cannot help
        a = rng.integers(len(m.users_))
        keep = m.P_[a].copy(), m.bu_[a]
        # re-solve that block exactly, then perturb it
        u = m.users_.get_indexer(df.user)
        i = m.items_.get_indexer(df.item)
        P, b = _solve_block(
            u, i, df.rating.to_numpy() - m.mu_ - m.bi_[i], m.Q_, len(m.users_), m.lam
        )
        m.P_[a], m.bu_[a] = P[a], b[a]
        best = m.objective(df)
        m.P_[a] = P[a] + rng.normal(0, 1e-3, m.rank)
        assert m.objective(df) >= best - 1e-9
        m.P_[a], m.bu_[a] = keep
    assert m.objective(df) == pytest.approx(base)


def test_mf_unseen_falls_back_to_biases():
    m = BiasedMF(rank=2, n_iter=2).fit(TOY)
    assert m.predict([99], [99])[0] == pytest.approx(m.mu_)


# --- item kNN -----------------------------------------------------------------------------------


def test_knn_score_matrix_matches_the_neighbour_formula():
    df, _ = low_rank_ratings(noise=0.3, seed=4)
    m = ItemKNN(k=10, shrink=5).fit(df)
    S = m.score_matrix()
    rng = np.random.default_rng(1)
    users = rng.choice(m.users_, 200)
    items = rng.choice(m.items_, 200)
    Sim = m.S_.toarray()
    Z, Bm = m.Z_.toarray(), m.B_.toarray()
    for u, i in zip(users, items, strict=True):
        a, b = m.users_.get_loc(u), m.items_.get_loc(i)
        w = Sim[b] * Bm[a]  # neighbours of i that u rated
        base = m.base_.mu_ + m.base_.bu_[a] + m.base_.bi_[b]
        want = base + (w @ Z[a]) / w.sum() if w.sum() > 0 else base
        assert S[a, b] == pytest.approx(want)
        assert m.predict([u], [i])[0] == pytest.approx(want)


def test_knn_similarity_by_hand():
    # two items rated by the same three users with proportional residuals -> similarity 1*shrink
    m = ItemKNN(k=5, shrink=0.0, lam_u=1e12, lam_i=1e12).fit(
        pd.DataFrame(
            {
                "user": [1, 2, 3, 1, 2, 3],
                "item": [1, 1, 1, 2, 2, 2],
                "rating": [5.0, 1.0, 3.0, 4.0, 2.0, 3.0],
            }
        )  # fmt: skip
    )
    # biases are frozen at ~0, residuals are ratings - 3: item1 (2,-2,0), item2 (1,-1,0)
    S = m.S_.toarray()
    assert S[0, 1] == pytest.approx(1.0) and S[1, 0] == pytest.approx(1.0)
    # prediction for user 1 on item 1 from item 2: baseline + s*z / s = 3 + 1 = 4
    assert m.predict([1], [1])[0] == pytest.approx(4.0, abs=1e-6)


def test_knn_keeps_at_most_k_positive_neighbours():
    df, _ = low_rank_ratings(seed=5)
    S = ItemKNN(k=7, shrink=10).fit(df).S_.toarray()
    assert (np.count_nonzero(S, axis=1) <= 7).all() and (S >= 0).all()
    assert np.all(np.diag(S) == 0)


# --- ordinal logistic ---------------------------------------------------------------------------


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = rng.integers(0, 5, 300)
    for _ in range(5):
        params = rng.normal(size=4 + 4) * 0.5
        f = lambda p: nll_and_grad(p, X, y, 5, 0.7)[0]  # noqa: E731
        num = approx_fprime(params, f, 1e-6)
        assert np.allclose(nll_and_grad(params, X, y, 5, 0.7)[1], num, rtol=1e-4, atol=1e-3)


def test_recovers_parameters_of_the_generating_model():
    rng = np.random.default_rng(1)
    n, w = 40_000, np.array([1.0, -0.5, 0.25])
    theta = np.array([-1.5, -0.3, 0.6, 1.8])
    X = rng.normal(size=(n, 3))
    cdf = expit(theta[None, :] - (X @ w)[:, None])
    u = rng.random(n)
    y = (u[:, None] > cdf).sum(axis=1)
    x0 = np.r_[np.zeros(3), -1.0, np.zeros(3)]
    res = minimize(nll_and_grad, x0, args=(X, y, 5, 0.0), jac=True, method="L-BFGS-B")
    w_hat = res.x[:3]
    th_hat = np.cumsum(np.r_[res.x[3], np.exp(res.x[4:])])
    assert np.allclose(w_hat, w, atol=0.04) and np.allclose(th_hat, theta, atol=0.05)


def test_oof_features_ignore_the_rows_own_rating():
    df, _ = low_rank_ratings(noise=0.3, seed=6)
    df["rating"] = np.clip(np.round(df.rating), 1, 5)
    m = OrdinalLogit(seed=3)
    a = m.oof_features(df)
    changed = df.copy()
    changed.loc[17, "rating"] = 6 - changed.loc[17, "rating"]  # change one row's own rating
    b = m.oof_features(changed)
    assert np.allclose(a[17], b[17])
    assert not np.allclose(a, b)  # but it does move other rows that use it


def test_ordinal_distributions_are_valid_and_ordered():
    df, _ = low_rank_ratings(noise=0.5, seed=7)
    df["rating"] = np.clip(np.round(df.rating), 1, 5)
    genres = pd.DataFrame(np.eye(80)[:, :3], index=np.arange(1, 81))
    m = OrdinalLogit(l2=1.0).fit(df, item_features=genres)
    levels, P = m.predict_dist(df.user[:500], df.item[:500])
    assert list(levels) == [1, 2, 3, 4, 5]
    assert np.all(P >= 0) and np.allclose(P.sum(axis=1), 1)
    assert np.all(np.diff(m.theta_) > 0)
    assert np.allclose(m.predict(df.user[:500], df.item[:500]), P @ levels)
    # more informative than predicting the marginal distribution for everyone
    marg = np.bincount(np.searchsorted(levels, df.rating), minlength=5) / len(df)
    _, Pall = m.predict_dist(df.user, df.item)
    y = np.searchsorted(levels, df.rating)
    assert -np.log(Pall[np.arange(len(y)), y]).mean() < -np.log(marg[y]).mean()


def test_knn_refit_drops_the_cached_scores():
    a, b = low_rank_ratings(seed=1)[0], low_rank_ratings(seed=2)[0]
    m = ItemKNN(k=10, shrink=5).fit(a)
    m.predict(a.user, a.item)
    m.fit(b)
    fresh = ItemKNN(k=10, shrink=5).fit(b)
    assert np.allclose(m.predict(b.user, b.item), fresh.predict(b.user, b.item))
