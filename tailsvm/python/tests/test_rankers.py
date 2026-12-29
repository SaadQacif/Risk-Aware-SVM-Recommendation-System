# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from tailsvm import lower_cvar, rank, score
from tailsvm.rankers import lexicographic

LEVELS = np.arange(1.0, 6.0)


def test_lexicographic_never_reverses_a_strict_primary_order():
    # an additive tie-break cvar + 1e-6 * mean would reverse these two
    primary = np.array([1.0, 1.0 + 1e-7])
    secondary = np.array([5.0, 1.0])
    r = lexicographic(primary, secondary)
    assert r[1] > r[0]


def test_shift_family_ranks_alike_and_shape_family_does_not():
    theta = np.array([-1.5, -0.5, 0.5, 1.5])
    m = np.linspace(-1, 1, 7)
    F = 1 / (1 + np.exp(-(theta[None, :] - m[:, None])))
    P = np.diff(np.c_[np.zeros(7), F, np.ones(7)], axis=1)
    by_mean = np.argsort(-score(LEVELS, P, "mean"), kind="stable")
    for a in (0.05, 0.2, 0.5):
        by_cvar = np.argsort(-score(LEVELS, P, "cvar", alpha=a), kind="stable")
        assert np.array_equal(by_cvar, by_mean)
    Q = np.array([[0, 0, 1, 0, 0], [0.3, 0, 0, 0, 0.7]], float)  # means 3.0 and 3.8
    assert score(LEVELS, Q, "mean")[1] > score(LEVELS, Q, "mean")[0]
    assert lower_cvar(LEVELS, Q, 0.2)[1] < lower_cvar(LEVELS, Q, 0.2)[0]


def test_dislike_ranking_minimises_expected_dislikes():
    P = np.random.default_rng(0).dirichlet(np.ones(5), size=50)
    top = rank(LEVELS, P, 10, by="dislike", cut=2)
    q = P[:, :2].sum(axis=1)
    assert np.isclose(q[top].sum(), np.sort(q)[:10].sum())
