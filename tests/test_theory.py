"""Numerical checks of the statements in docs/theory.md."""

import numpy as np
import pytest

from rasvm.risk import lower_cvar, mean, prob_at_most, wasserstein1

LEVELS = np.arange(1.0, 6.0)


def dists(seed, n=300, k=5):
    rng = np.random.default_rng(seed)
    D = rng.dirichlet(np.full(k, 0.4), size=n)
    return D / D.sum(axis=1, keepdims=True)


def form_b(levels, p, a, grid=200_000):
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


def form_d(levels, p, a):
    """v_K - (1/a) integral min(F, a) dx; F is constant on each [v_j, v_{j+1})."""
    F = np.cumsum(p)[:-1]
    return levels[-1] - np.sum(np.minimum(F, a) * np.diff(levels)) / a


@pytest.mark.parametrize("a", [0.03, 0.1, 0.25, 0.5, 0.9, 1.0])
def test_theorem1_four_forms_agree(a):
    for p in dists(0, n=40):
        A = lower_cvar(LEVELS, p, a)[0]
        best, at_quantile = form_c(LEVELS, p, a)
        assert A == pytest.approx(form_d(LEVELS, p, a), abs=1e-12)
        assert A == pytest.approx(best, abs=1e-12)
        assert A == pytest.approx(at_quantile, abs=1e-12)
        assert A == pytest.approx(form_b(LEVELS, p, a), abs=2e-4)


def test_theorem1_unequal_level_spacing():
    levels = np.array([-10.0, -2.5, 0.0, 4.0, 10.0])  # Jester-like spacing
    for p in dists(1, n=50):
        for a in (0.1, 0.4):
            assert lower_cvar(levels, p, a)[0] == pytest.approx(form_d(levels, p, a), abs=1e-12)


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
