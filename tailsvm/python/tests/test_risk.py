# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

from fractions import Fraction

import numpy as np
import pytest

from tailsvm import (
    cvar_order_gap,
    lower_cvar,
    lower_cvar_exact,
    lower_cvar_variational,
    mean,
    prob_at_most,
    wasserstein1,
)

LEVELS = np.arange(1.0, 6.0)


def dists(seed, n=200, k=5):
    return np.random.default_rng(seed).dirichlet(np.full(k, 0.4), size=n)


def by_definition(levels, p, a, grid=100_000):
    t = (np.arange(grid) + 0.5) / grid * a
    idx = np.minimum(np.searchsorted(np.cumsum(p), t, side="left"), len(p) - 1)
    return levels[idx].mean()


@pytest.mark.parametrize("a", [0.05, 0.2, 0.5, 1.0])
def test_closed_forms_agree_with_the_definition(a):
    P = dists(1, n=40)
    A = lower_cvar(LEVELS, P, a)
    C = lower_cvar_variational(LEVELS, P, a)
    D = np.array([by_definition(LEVELS, p, a) for p in P])
    assert np.allclose(A, C, atol=1e-12) and np.allclose(A, D, atol=1e-4)


def test_exact_rational_reference():
    levels = [1, 2, 3, 4, 5]
    probs = [Fraction(1, 10), Fraction(1, 5), Fraction(1, 5), Fraction(3, 10), Fraction(1, 5)]
    assert lower_cvar_exact(levels, probs, Fraction(1, 4)) == Fraction(8, 5)
    p = np.array([float(x) for x in probs])
    assert np.isclose(lower_cvar(levels, p, 0.25)[0], 1.6)
    with pytest.raises(TypeError):
        lower_cvar_exact(levels, [0.1, 0.2, 0.2, 0.3, 0.2], Fraction(1, 4))


def test_mean_and_dislike_probability():
    P = dists(2)
    assert np.allclose(lower_cvar(LEVELS, P, 1.0), mean(LEVELS, P))
    assert np.allclose(prob_at_most(LEVELS, P, 2), P[:, :2].sum(axis=1))


@pytest.mark.parametrize("a", [0.1, 0.3, 0.9])
def test_lipschitz_bound_and_its_tightness(a):
    P, Q = dists(3), dists(4)
    gap = np.abs(lower_cvar(LEVELS, P, a) - lower_cvar(LEVELS, Q, a))
    assert np.all(gap <= wasserstein1(LEVELS, P, Q) / a + 1e-12)
    # mass a at 2 (or 4), the rest at 5: the CVaRs differ by 2 and W1 = 2a
    p, q = np.array([[0, a, 0, 0, 1 - a]]), np.array([[0, 0, 0, a, 1 - a]])
    assert np.isclose(lower_cvar(LEVELS, q, a)[0] - lower_cvar(LEVELS, p, a)[0], 2.0)
    assert np.isclose(wasserstein1(LEVELS, p, q)[0], 2 * a)
    assert cvar_order_gap(0.1, a) == pytest.approx(0.2 / a)


def test_input_checks():
    with pytest.raises(ValueError):
        lower_cvar(LEVELS, [[0.5, 0.5, 0.1, 0, 0]], 0.2)
    with pytest.raises(ValueError):
        lower_cvar(LEVELS, dists(5), 0.0)
    with pytest.raises(ValueError):
        lower_cvar([1, 1, 2, 3, 4], dists(5), 0.5)


def test_regression_a_tiny_first_mass_is_kept():
    """cumsum(P) - P used to drop p_1 = 1e-200 next to p_2 = 1 and return 1 instead of 0."""
    for f in (lower_cvar, lower_cvar_variational):
        assert f([0.0, 1.0], [[1e-200, 1.0]], 5e-201)[0] == 0.0


def test_regression_a_subnormal_level_does_not_underflow():
    """(p @ levels) / alpha used to underflow for alpha near the smallest float."""
    assert lower_cvar([-1.0, 1.0], [[1.0, 1e-320]], 5e-321)[0] == -1.0
