"""Numerical checks of the statements in docs/theory.md."""

import numpy as np
import pytest

from rasvm.risk import lower_cvar, mean, prob_at_most, wasserstein1

LEVELS = np.arange(1.0, 6.0)


def dists(seed, n=300, k=5):
    rng = np.random.default_rng(seed)
    D = rng.dirichlet(np.full(k, 0.4), size=n)
    return D / D.sum(axis=1, keepdims=True)


def by_definition(levels, p, a, grid=200_000):
    """(1/a) integral_0^a F^{-1}(t) dt by a fine midpoint rule."""
    t = (np.arange(grid) + 0.5) / grid * a
    F = np.cumsum(p)
    idx = np.minimum(np.searchsorted(F, t, side="left"), len(p) - 1)
    return levels[idx].mean()


def form_c(levels, p, a):
    """max over c of c - E[(c - X)^+]/a, evaluated on the support and at the a-quantile."""
    F = np.cumsum(p)
    c_star = levels[min(np.searchsorted(F, a - 1e-15, side="left"), len(p) - 1)]
    g = lambda c: c - np.sum(p * np.maximum(c - levels, 0)) / a  # noqa: E731
    return max(g(c) for c in levels), g(c_star)


def form_b(levels, p, a):
    """v_K - (1/a) integral min(F, a) dx; F is constant on each [v_j, v_{j+1})."""
    F = np.cumsum(p)[:-1]
    return levels[-1] - np.sum(np.minimum(F, a) * np.diff(levels)) / a


@pytest.mark.parametrize("a", [0.03, 0.1, 0.25, 0.5, 0.9, 1.0])
def test_theorem1_definition_and_three_forms_agree(a):
    for p in dists(0, n=40):
        A = lower_cvar(LEVELS, p, a)[0]
        best, at_quantile = form_c(LEVELS, p, a)
        assert A == pytest.approx(form_b(LEVELS, p, a), abs=1e-12)
        assert A == pytest.approx(best, abs=1e-12)
        assert A == pytest.approx(at_quantile, abs=1e-12)
        assert A == pytest.approx(by_definition(LEVELS, p, a), abs=2e-4)


def test_theorem1_unequal_level_spacing():
    levels = np.array([-10.0, -2.5, 0.0, 4.0, 10.0])  # Jester-like spacing
    for p in dists(1, n=50):
        for a in (0.1, 0.4):
            assert lower_cvar(levels, p, a)[0] == pytest.approx(form_b(levels, p, a), abs=1e-12)


@pytest.mark.parametrize("a", [0.05, 0.2, 0.5, 1.0])
def test_theorem2_lipschitz_bound(a):
    P, Q = dists(2), dists(3)
    gap = np.abs(lower_cvar(LEVELS, P, a) - lower_cvar(LEVELS, Q, a))
    assert np.all(gap <= wasserstein1(LEVELS, P, Q) / a + 1e-12)


def test_theorem2_bound_is_attained():
    a, d = 0.3, 1.0
    P = np.array([a, 0, 0, 0, 1 - a])  # mass a at 1, rest at 5
    Q = np.array([0, a, 0, 0, 1 - a])  # mass a at 2, rest at 5
    gap = lower_cvar(LEVELS, Q, a)[0] - lower_cvar(LEVELS, P, a)[0]
    assert gap == pytest.approx(d)
    assert wasserstein1(LEVELS, P, Q)[0] == pytest.approx(a * d)
    assert gap == pytest.approx(wasserstein1(LEVELS, P, Q)[0] / a)


def test_wasserstein_matches_the_sorted_sample_formula():
    # for two samples of equal size, W_1 is the mean absolute difference of sorted values
    rng = np.random.default_rng(4)
    x, y = rng.integers(1, 6, 1000), rng.integers(1, 6, 1000)
    p = np.bincount(x, minlength=6)[1:] / 1000
    q = np.bincount(y, minlength=6)[1:] / 1000
    want = np.abs(np.sort(x) - np.sort(y)).mean()
    assert wasserstein1(LEVELS, p, q)[0] == pytest.approx(want)


def test_corollary3_ordering_is_preserved_beyond_the_gap():
    rng = np.random.default_rng(5)
    a = 0.2
    P = dists(6, n=400)
    # perturb each distribution by moving a little mass, then measure the realised W_1
    Q = 0.97 * P + 0.03 * dists(7, n=400)
    w = wasserstein1(LEVELS, P, Q)
    e = w.max()
    cp, cq = lower_cvar(LEVELS, P, a), lower_cvar(LEVELS, Q, a)
    i, j = rng.integers(0, 400, (2, 5000))
    far = (cp[i] - cp[j]) > 2 * e / a
    assert far.any()
    assert np.all(cq[i][far] > cq[j][far])


@pytest.mark.parametrize("t", [1.0, 2.0, 3.0, 4.0])
def test_proposition4_cvar_above_t_bounds_the_dislike_chance(t):
    P = dists(8, n=2000)
    for a in (0.05, 0.1, 0.3, 0.6):
        above = lower_cvar(LEVELS, P, a) > t
        assert np.all(prob_at_most(LEVELS, P[above], t) < a)


def test_cvar_one_is_the_mean():
    P = dists(9)
    assert np.allclose(lower_cvar(LEVELS, P, 1.0), mean(LEVELS, P))


def test_proposition_8_common_shape_location_families_rank_like_the_mean():
    from scipy.special import expit
    from scipy.stats import norm

    from rasvm.rankers import score

    rng = np.random.default_rng(80)
    theta = np.array([1.8, 2.6, 3.4, 4.4])
    m = rng.normal(3.5, 0.8, 400)
    for psi in (expit, norm.cdf):
        F = psi((theta[None, :] - m[:, None]) / 0.6)
        P = np.diff(np.c_[np.zeros(len(m)), F, np.ones(len(m))], axis=1)
        ref = np.argsort(m)
        for name, param in [("mean", None), ("cvar", 0.05), ("cvar", 0.2), ("penalty", 2.0)]:
            assert np.array_equal(np.argsort(score(name, LEVELS, P, param)), ref)


def test_proposition_8_fails_when_the_shape_varies():
    from rasvm.rankers import score

    # same mean 3, one item polarising: CVaR ranks the steady item first
    P = np.array([[0.0, 0.0, 1.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0, 0.5]])
    assert np.allclose(score("mean", LEVELS, P), 3.0)
    s = score("cvar", LEVELS, P, 0.2)
    assert s[0] > s[1]


def test_proposition_8_does_not_cover_a_single_index_with_a_score_dependent_scale():
    from scipy.special import expit

    from rasvm.rankers import score

    # one score m per item, with a scale that grows with it: the shape changes with the score
    theta, m = np.array([1.5, 2.5, 3.5, 4.5]), np.array([3.5, 4.0])
    s = np.array([0.1, 1.5])
    F = expit((theta[None, :] - m[:, None]) / s[:, None])
    P = np.diff(np.c_[np.zeros(2), F, np.ones(2)], axis=1)
    by_mean, by_cvar = score("mean", LEVELS, P), score("cvar", LEVELS, P, 0.2)
    assert by_mean[1] > by_mean[0] and by_cvar[0] > by_cvar[1]


def test_proposition_9_observed_loss_is_unbiased_under_uniform_holdout():
    rng = np.random.default_rng(90)
    n_c, m = 60, 8
    p_hat = rng.random(n_c)
    p_true = rng.beta(2, 5, n_c)
    rule = p_hat < 0.6
    target = np.mean(rule * p_true)
    est = []
    for _ in range(40_000):
        h = rng.choice(n_c, m, replace=False)
        y = rng.random(m) < p_true[h]
        est.append(np.mean(rule[h] * y))
    est = np.array(est)
    assert abs(est.mean() - target) < 4 * est.std() / np.sqrt(len(est))


def test_proposition_9_decomposition_of_the_observed_loss():
    """E[L(l)] - T(l) = (|A|/m) (mean of pi over A - m/|C|), with A the recommended dislikes."""
    rng = np.random.default_rng(91)
    n_c, m = 40, 6
    r = rng.integers(1, 6, n_c)
    p_hat = rng.random(n_c)
    pi = np.where(r <= 2, 0.5, 2.0) * rng.uniform(0.5, 1.5, n_c)
    pi = m * pi / pi.sum()  # inclusion probabilities summing to m (Poisson sampling)
    assert pi.max() < 1
    for lam in (0.0, 0.3, 0.7):
        a = (p_hat < 1 - lam) & (r <= 2)
        exact = (pi * a).sum() / m
        T = a.mean()
        rhs = a.sum() / m * ((pi[a].mean() if a.any() else 0) - m / n_c)
        assert np.isclose(exact - T, rhs)
        assert exact <= T  # every disliked item is under-sampled here


def _losses_on(p, y, lam):
    """Per-user loss at strictness lam: disliked recommended candidates over candidates."""
    return ((1 - p > lam) * y).sum(axis=1) / p.shape[1]


def _lambda_hat(p, y, eps):
    """Conformal risk control over [0, 1], exactly: the risk is a step function whose
    breakpoints are the values 1 - p of the disliked candidates, and it is right-continuous."""
    n = len(p)
    cand = np.unique(np.r_[0.0, (1 - p)[y > 0], 1.0])
    for lam in cand:
        if n / (n + 1) * _losses_on(p, y, lam).mean() + 1 / (n + 1) <= eps:
            return lam
    return 1.0


def test_old_lower_bound_fails_at_the_boundary():
    """If no candidate is ever disliked, every loss is 0 and the rule recommends everything,
    so E[L(lam_hat)] = 0 < eps - 2/(n+1) once n + 1 > 2/eps."""
    from rasvm.conformal import risk_control, set_losses

    rng = np.random.default_rng(92)
    n, m, eps = 100, 10, 0.1
    p, y = rng.random((n + 1, m)), np.zeros((n + 1, m))
    lam = risk_control(set_losses(p[:n], y[:n]), eps)
    assert lam == 0.0 and _losses_on(p[n:], y[n:], lam)[0] == 0.0
    assert 0.0 < eps - 2 / (n + 1)


@pytest.mark.parametrize("scale", [1.0, 0.25, 0.06])
def test_lower_bound_with_the_boundary_term(scale):
    """E[L_{n+1}(lam_hat)] >= E[min(R_{n+1}(0), eps - 2/(n+1))], with R_{n+1}(0) the mean loss of
    recommending everything over all n + 1 users. The scale moves the dislike rate from far
    above the target to below it, where the boundary term takes over."""
    rng = np.random.default_rng(93)
    n, m, eps, reps = 30, 6, 0.1, 6000
    got, bound = np.empty(reps), np.empty(reps)
    for t in range(reps):
        q = scale * rng.beta(1.2, 3, (n + 1, m))
        p = np.clip(q + rng.normal(0, 0.1, q.shape), 1e-6, 1 - 1e-6)  # continuous, distinct
        y = (rng.random(q.shape) < q).astype(float)
        lam = _lambda_hat(p[:n], y[:n], eps)
        got[t] = _losses_on(p[n:], y[n:], lam)[0]
        bound[t] = min(_losses_on(p, y, 0.0).mean(), eps - 2 / (n + 1))
    se = got.std() / np.sqrt(reps)
    assert got.mean() >= bound.mean() - 3 * se
    assert got.mean() <= eps + 3 * se  # the upper guarantee, for reference
