import itertools
from fractions import Fraction as F

import numpy as np
import pytest

from rasvm.risk import lower_cvar, lower_cvar_exact, mean, prob_at_most, variance

LEVELS = np.arange(1, 6)
P = np.array([0.1, 0.2, 0.3, 0.25, 0.15])


def random_dists(rng, n, k=5, sparse=False):
    D = rng.dirichlet(np.ones(k) * (0.3 if sparse else 1.0), size=n)
    return D / D.sum(axis=1, keepdims=True)


# --- worked by hand -----------------------------------------------------------------------------


def test_hand_worked_values():
    # a = 0.25: all 0.10 at 1, then 0.15 of the 0.20 at 2 -> (0.10 + 0.30) / 0.25 = 1.6
    # a = 0.50: 0.10 at 1, 0.20 at 2, 0.20 at 3      -> (0.10 + 0.40 + 0.60) / 0.5 = 2.2
    # a = 1   : the mean, 0.1 + 0.4 + 0.9 + 1.0 + 0.75 = 3.15
    assert lower_cvar(LEVELS, P, 0.25)[0] == pytest.approx(1.6)
    assert lower_cvar(LEVELS, P, 0.50)[0] == pytest.approx(2.2)
    assert lower_cvar(LEVELS, P, 1.00)[0] == pytest.approx(3.15)
    assert mean(LEVELS, P)[0] == pytest.approx(3.15)
    assert prob_at_most(LEVELS, P, 2)[0] == pytest.approx(0.3)
    assert variance(LEVELS, P)[0] == pytest.approx(0.1 + 0.8 + 2.7 + 4.0 + 3.75 - 3.15**2)


def test_exact_reference_on_the_same_case():
    probs = [F(1, 10), F(1, 5), F(3, 10), F(1, 4), F(3, 20)]
    assert lower_cvar_exact(range(1, 6), probs, F(1, 4)) == F(8, 5)
    assert lower_cvar_exact(range(1, 6), probs, F(1, 2)) == F(11, 5)
    assert lower_cvar_exact(range(1, 6), probs, 1) == F(63, 20)


# --- agreement between three definitions -------------------------------------------------------


def ru_dual(levels, p, a):
    """max_c c - E[(c - X)^+]/a; the maximum is attained at a support point."""
    return max(c - np.sum(p * np.maximum(c - levels, 0)) / a for c in levels)


@pytest.mark.parametrize("seed", range(5))
def test_vectorised_matches_exact_and_dual(seed):
    rng = np.random.default_rng(seed)
    # rational distributions with denominator 40 so the exact version is exact
    counts = rng.multinomial(40, [0.2] * 5, size=30)
    for a in (F(1, 40), F(1, 10), F(1, 4), F(1, 3), F(7, 10), F(1)):
        got = lower_cvar(LEVELS, counts / 40, float(a))
        for row, c in zip(got, counts, strict=True):
            exact = lower_cvar_exact(range(1, 6), [F(int(x), 40) for x in c], a)
            assert row == pytest.approx(float(exact), abs=1e-12)
            assert row == pytest.approx(ru_dual(LEVELS, c / 40, float(a)), abs=1e-12)


def test_matches_mean_of_worst_fraction_of_a_sample():
    # a sample of size n with a*n integer is a discrete distribution with mass 1/n per point
    rng = np.random.default_rng(3)
    x = rng.integers(1, 6, size=200)
    p = np.bincount(x, minlength=6)[1:] / 200
    for m in (1, 7, 50, 120, 200):
        worst = np.sort(x)[:m].mean()
        assert lower_cvar(LEVELS, p, m / 200)[0] == pytest.approx(worst, abs=1e-12)


# --- properties --------------------------------------------------------------------------------


def test_limits_and_monotonicity():
    rng = np.random.default_rng(0)
    D = random_dists(rng, 200, sparse=True)
    grid = np.linspace(1e-6, 1, 60)
    vals = np.stack([lower_cvar(LEVELS, D, a) for a in grid])
    assert np.all(np.diff(vals, axis=0) >= -1e-12)  # non-decreasing in alpha
    assert np.allclose(vals[-1], mean(LEVELS, D))
    for d in D:  # below the first positive mass, CVaR is that level exactly
        j = np.flatnonzero(d > 0)[0]
        assert lower_cvar(LEVELS, d, d[j] / 2)[0] == pytest.approx(LEVELS[j], rel=1e-12)
    assert np.all(vals >= LEVELS[0] - 1e-12) and np.all(vals <= mean(LEVELS, D) + 1e-12)


def test_translation_and_scaling():
    rng = np.random.default_rng(1)
    D = random_dists(rng, 50)
    for a in (0.1, 0.33, 0.8):
        base = lower_cvar(LEVELS, D, a)
        assert np.allclose(lower_cvar(LEVELS + 7.5, D, a), base + 7.5)
        assert np.allclose(lower_cvar(LEVELS * 3.0, D, a), base * 3.0)


def test_convex_in_mixtures():
    # CVaR_a(P) is a maximum of functions affine in P, hence convex in P
    rng = np.random.default_rng(2)
    A, B = random_dists(rng, 100), random_dists(rng, 100)
    for lam, a in itertools.product((0.2, 0.5, 0.9), (0.05, 0.3, 0.7)):
        mix = lower_cvar(LEVELS, lam * A + (1 - lam) * B, a)
        avg = lam * lower_cvar(LEVELS, A, a) + (1 - lam) * lower_cvar(LEVELS, B, a)
        assert np.all(mix <= avg + 1e-12)


def test_point_mass():
    for k in range(5):
        p = np.eye(5)[k]
        assert lower_cvar(LEVELS, p, 0.37)[0] == pytest.approx(LEVELS[k])


# --- input checks ------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0, -0.1, 1.01])
def test_bad_alpha(alpha):
    with pytest.raises(ValueError):
        lower_cvar(LEVELS, P, alpha)
    with pytest.raises(ValueError):
        lower_cvar_exact(range(1, 6), [F(1, 5)] * 5, F(alpha).limit_denominator())


def test_bad_inputs():
    with pytest.raises(ValueError):
        lower_cvar([1, 1, 2, 3, 4], P, 0.5)
    with pytest.raises(ValueError):
        lower_cvar(LEVELS, [0.5, 0.5, 0.5, 0, 0], 0.5)
    with pytest.raises(ValueError):
        lower_cvar(LEVELS, [0.5, 0.5], 0.5)
    with pytest.raises(TypeError):
        lower_cvar_exact([1, 2], [0.5, 0.5], F(1, 2))


def test_audit_checks_on_inputs():
    levels = np.arange(1.0, 6.0)
    with pytest.raises(ValueError):  # sums to 0.999995, outside the 1e-9 tolerance
        lower_cvar(levels, [[0.2, 0.2, 0.2, 0.2, 0.199995]], 0.1)
    with pytest.raises(ValueError):
        lower_cvar(levels, [[0.2, 0.2, np.nan, 0.2, 0.4]], 0.1)
    with pytest.raises(ValueError):  # five probabilities, four levels
        lower_cvar_exact([1, 2, 3, 4], [F(1, 5)] * 5, F(1, 2))


def test_regression_a_tiny_first_mass_is_kept():
    """cumsum(P) - P used to drop p_1 = 1e-200 next to p_2 = 1 and return 1 instead of 0."""
    assert lower_cvar(np.array([0.0, 1.0]), np.array([[1e-200, 1.0]]), 5e-201)[0] == 0.0
