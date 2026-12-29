# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Property-based checks of docs/theory.md: Proposition 11 (a) to (e), Theorem 2, the strict
order kept by the lexicographic ranker and the monotone conformal loss."""

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tailsvm import exposure, lower_cvar, mean, wasserstein1
from tailsvm.rankers import lexicographic

TOL = 1e-9
weights = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
alphas = st.floats(min_value=1e-3, max_value=1.0, allow_nan=False)


@st.composite
def distribution(draw, k=None):
    k = k or draw(st.integers(2, 7))
    steps = draw(st.lists(st.floats(0.05, 3.0), min_size=k, max_size=k))
    levels = np.cumsum(steps) - 1.0
    w = np.array(draw(st.lists(weights, min_size=k, max_size=k)))
    if w.sum() == 0:
        w[draw(st.integers(0, k - 1))] = 1.0
    return levels, w / w.sum()


def cvar(levels, p, a):
    return lower_cvar(levels, p[None, :], a)[0]


@given(distribution(), alphas, alphas)
def test_monotone_in_the_level(dist, a, b):
    levels, p = dist
    a, b = min(a, b), max(a, b)
    assert cvar(levels, p, a) <= cvar(levels, p, b) + TOL
    assert abs(cvar(levels, p, 1.0) - mean(levels, p[None, :])[0]) <= TOL


@given(distribution(), alphas, alphas)
def test_alpha_times_cvar_is_convex(dist, a, b):
    levels, p = dist
    g = lambda t: t * cvar(levels, p, t)  # noqa: E731
    assert g((a + b) / 2) <= (g(a) + g(b)) / 2 + TOL


@given(distribution())
def test_limit_at_small_levels_is_the_lowest_supported_level(dist):
    """Below the smallest positive probability, CVaR is the lowest supported level."""
    levels, p = dist
    a = p[p > 0].min() / 2
    assume(a > 0)  # half the smallest subnormal rounds to 0
    assert abs(cvar(levels, p, a) - levels[p > 0].min()) <= 1e-9


@given(distribution(), alphas, st.floats(-5, 5), st.floats(0.01, 5))
def test_translation_and_scale(dist, a, shift, scale):
    levels, p = dist
    assert abs(cvar(shift + scale * levels, p, a) - (shift + scale * cvar(levels, p, a))) <= 1e-7


@given(distribution(), alphas, st.data())
def test_first_order_stochastic_dominance(dist, a, data):
    levels, p = dist
    j = data.draw(st.integers(1, len(p) - 1))
    moved = data.draw(st.floats(0, 1)) * p[j]
    q = p.copy()
    q[j] -= moved
    q[j - 1] += moved  # q puts mass lower, so F_q >= F_p
    assert cvar(levels, q, a) <= cvar(levels, p, a) + TOL


@given(st.integers(2, 6).flatmap(lambda k: st.tuples(distribution(k), distribution(k))), alphas,
       st.floats(0, 1))  # fmt: skip
def test_convex_under_mixtures(pair, a, t):
    (levels, p), (_, q) = pair
    mix = cvar(levels, t * p + (1 - t) * q, a)
    assert mix <= t * cvar(levels, p, a) + (1 - t) * cvar(levels, q, a) + TOL


@given(distribution(), distribution(), alphas, st.data())
def test_superadditive_for_any_joint_law(dx, dy, a, data):
    (lx, _), (ly, _) = dx, dy
    joint = np.array(data.draw(st.lists(weights, min_size=lx.size * ly.size,
                                        max_size=lx.size * ly.size)))  # fmt: skip
    if joint.sum() == 0:
        joint[0] = 1.0
    joint = (joint / joint.sum()).reshape(lx.size, ly.size)
    sums = (lx[:, None] + ly[None, :]).ravel()
    support, inverse = np.unique(np.round(sums, 12), return_inverse=True)
    pz = np.bincount(inverse, weights=joint.ravel(), minlength=support.size)
    lhs = cvar(support, pz, a)
    rhs = cvar(lx, joint.sum(1), a) + cvar(ly, joint.sum(0), a)
    assert lhs >= rhs - 1e-8


@given(st.integers(2, 6).flatmap(lambda k: st.tuples(distribution(k), distribution(k))), alphas)
def test_lipschitz_in_wasserstein(pair, a):
    """Theorem 2."""
    (levels, p), (_, q) = pair
    w1 = wasserstein1(levels, p[None, :], q[None, :])[0]
    assert abs(cvar(levels, p, a) - cvar(levels, q, a)) <= w1 / a + 1e-8


@settings(max_examples=200)
@given(st.lists(st.tuples(st.integers(0, 20), st.floats(-5, 5)), min_size=2, max_size=30))
def test_lexicographic_ranker_keeps_every_strict_order(pairs):
    primary = np.array([p / 7.0 for p, _ in pairs])
    secondary = np.array([s for _, s in pairs])
    r = lexicographic(primary, secondary)
    for i in range(len(r)):
        for j in range(len(r)):
            if primary[i] > primary[j] + 1e-11:
                assert r[i] > r[j]


@given(st.integers(1, 6), st.integers(1, 8), st.integers(0, 2**32 - 1), alphas, alphas)
def test_conformal_loss_is_non_increasing(n, m, seed, a, b):
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=(n, m))
    y = (rng.uniform(size=(n, m)) < p).astype(float)
    lo, hi = min(a, b), max(a, b)
    assert np.all(exposure(p, y, hi) <= exposure(p, y, lo) + TOL)
