# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Metamorphic tests: transformations of the input with a known effect on the output, checked
on the implementations rather than on a reference. Where the effect is exact in real arithmetic
but not in floating point, the comparison uses the proven rounding bound (Theorem 19)."""

from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tailsvm import (
    ConformalRiskControl,
    OrdinalSVM,
    ThresholdSVM,
    lower_cvar,
    mean,
    wasserstein1,
)
from tailsvm.risk import cvar_rounding_bound

LEVELS = np.arange(1.0, 6.0)


def rows(seed, n=50, k=5):
    rng = np.random.default_rng(seed)
    w = rng.random((n, k)) ** 3
    return w / w.sum(axis=1, keepdims=True)


@given(st.integers(0, 10_000), st.floats(0.01, 1.0))
def test_permuting_rows_permutes_results(seed, a):
    P = rows(seed)
    perm = np.random.default_rng(seed + 1).permutation(len(P))
    assert np.array_equal(lower_cvar(LEVELS, P[perm], a), lower_cvar(LEVELS, P, a)[perm])


@given(st.integers(0, 10_000), st.floats(0.01, 1.0), st.integers(0, 5))
def test_a_level_with_no_mass_changes_nothing(seed, a, where):
    P = rows(seed)
    levels = np.insert(LEVELS, where, LEVELS[where - 1] + 0.5 if where else 0.5)
    P2 = np.insert(P, where, 0.0, axis=1)
    b = cvar_rounding_bound(levels, a) + cvar_rounding_bound(LEVELS, a)
    assert np.all(np.abs(lower_cvar(levels, P2, a) - lower_cvar(LEVELS, P, a)) <= b)
    assert np.allclose(mean(levels, P2), mean(LEVELS, P), rtol=0, atol=1e-13)


@given(st.integers(0, 10_000), st.floats(0.01, 1.0), st.floats(-100, 100),
       st.floats(1e-3, 1e3))  # fmt: skip
def test_affine_levels_move_cvar_affinely(seed, a, shift, scale):
    P = rows(seed)
    levels = shift + scale * LEVELS
    b = cvar_rounding_bound(levels, a) + scale * cvar_rounding_bound(LEVELS, a)
    got = lower_cvar(levels, P, a)
    want = shift + scale * lower_cvar(LEVELS, P, a)
    assert np.all(np.abs(got - want) <= b + abs(shift) * 2**-52 + abs(want) * 2**-52)


@given(st.integers(0, 10_000), st.floats(0.01, 1.0))
def test_moving_one_level_moves_the_exact_cvar_by_at_most_mass_times_step_over_alpha(seed, a):
    from tailsvm import lower_cvar_exact

    P = rows(seed)[0]
    a = Fraction(a)
    levels = [Fraction(int(v)) for v in LEVELS]
    probs = [Fraction(x) for x in P[:-1]]
    probs.append(1 - sum(probs))
    if probs[-1] < 0:
        return
    step = Fraction(1, 10**6)
    moved = [*levels[:2], levels[2] + step, *levels[3:]]
    gap = abs(lower_cvar_exact(moved, probs, a) - lower_cvar_exact(levels, probs, a))
    assert gap <= probs[2] * step / a  # Theorem 2, since W1 = p_3 * step


@given(st.integers(0, 10_000))
def test_wasserstein_is_symmetric_and_zero_on_the_diagonal(seed):
    P, Q = rows(seed), rows(seed + 1)
    assert np.array_equal(wasserstein1(LEVELS, P, Q), wasserstein1(LEVELS, Q, P))
    assert np.all(wasserstein1(LEVELS, P, P) == 0)


def conformal_data(seed, n=30, m=6):
    rng = np.random.default_rng(seed)
    return np.round(rng.random((n, m)), 3), (rng.random((n, m)) < 0.4).astype(float)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("eps", [0.05, 0.2, 0.5])
def test_conformal_threshold_ignores_the_order_of_users_and_candidates(seed, eps):
    P, Y = conformal_data(seed)
    rng = np.random.default_rng(seed + 100)
    users, cands = rng.permutation(len(P)), rng.permutation(P.shape[1])
    base = ConformalRiskControl(eps).fit(P, Y)
    moved = ConformalRiskControl(eps).fit(P[users][:, cands], Y[users][:, cands])
    ragged = ConformalRiskControl(eps).fit(list(P[users]), list(Y[users]))
    assert base.lambda_ == moved.lambda_ == ragged.lambda_
    assert base.feasible_ == moved.feasible_ == ragged.feasible_


@pytest.mark.parametrize("seed", range(8))
def test_a_higher_target_never_raises_the_threshold(seed):
    P, Y = conformal_data(seed)
    lams = [ConformalRiskControl(e).fit(P, Y).lambda_ for e in np.linspace(0.01, 0.99, 40)]
    assert all(x >= y for x, y in zip(lams, lams[1:], strict=False))


@pytest.mark.parametrize("seed", range(5))
def test_candidates_that_are_not_disliked_do_not_move_the_threshold(seed):
    P, Y = conformal_data(seed)
    P2 = np.where(Y == 0, np.random.default_rng(seed).random(P.shape), P)
    for eps in (0.1, 0.3):
        a = ConformalRiskControl(eps).fit(P, Y)
        b = ConformalRiskControl(eps).fit(P2, Y)
        assert a.lambda_ == b.lambda_


def ordinal_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    z = X @ np.array([1.0, -0.6, 0.4]) + rng.logistic(size=n)
    return X, 1 + np.searchsorted([-1.5, -0.5, 0.5, 1.5], z)


@pytest.mark.parametrize("model", [ThresholdSVM(C=0.1), OrdinalSVM(C=0.01)])
def test_relabelling_the_levels_monotonically_keeps_the_probabilities(model):
    X, y = ordinal_data()
    base = model.fit(X, y).predict_proba(X[:30])
    for f in (lambda v: v + 10, lambda v: 3 * v, lambda v: v**2):
        P = model.fit(X, f(y)).predict_proba(X[:30])
        assert np.array_equal(P, base)


@pytest.mark.parametrize("model", [ThresholdSVM(C=0.1), OrdinalSVM(C=0.01)])
def test_string_labels_in_order_match_numeric_labels(model):
    X, y = ordinal_data()
    names = np.array(["a", "b", "c", "d", "e"])
    assert np.array_equal(
        model.fit(X, names[y - 1]).predict_proba(X[:30]), model.fit(X, y).predict_proba(X[:30])
    )


cp = pytest.importorskip("cvxpy")


def binary_data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = np.where(X @ np.array([1.0, -0.5, 0.3]) + 0.5 * rng.normal(size=n) > 0, 1, -1)
    return X, y


@settings(deadline=None, max_examples=5)
@given(st.integers(0, 1000))
def test_cvar_svm_invariances(seed):
    from tailsvm.cvar_svm import CVaRSVM

    X, y = binary_data(seed=seed)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    tol = m.certify(X, y).weight_radius
    # permuting the rows, or duplicating every row (the empirical CVaR is unchanged), leaves the
    # unique optimal weights where they were, up to each fit's certified radius
    perm = np.random.default_rng(seed).permutation(len(y))
    for Xs, ys in ((X[perm], y[perm]), (np.vstack([X, X]), np.r_[y, y])):
        other = CVaRSVM(alpha=0.6, C=10.0).fit(Xs, ys)
        r = other.certify(Xs, ys).weight_radius
        assert np.linalg.norm(other.coef_ - m.coef_) <= tol + r
    # swapping the classes negates the weights
    flipped = CVaRSVM(alpha=0.6, C=10.0).fit(X, -y)
    r = flipped.certify(X, -y).weight_radius
    assert np.linalg.norm(flipped.coef_ + m.coef_) <= tol + r
