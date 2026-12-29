# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tailsvm import ConformalRiskControl, exposure, observed_minus_catalogue, risk_floor
from tailsvm.conformal import _as_users


def grid_lambda(p, y, eps, grid):
    n = len(p)
    for lam in grid:
        if n / (n + 1) * exposure(p, y, lam).mean() + 1 / (n + 1) <= eps:
            return lam
    return 1.0


def draw(rng, n, m, scale=1.0):
    q = scale * rng.beta(1.2, 3, (n, m))
    p = np.clip(q + rng.normal(0, 0.1, q.shape), 1e-6, 1 - 1e-6)
    return p, (rng.random(q.shape) < q).astype(float)


def test_exact_infimum_matches_a_search_over_all_breakpoints():
    rng = np.random.default_rng(0)
    p, y = draw(rng, 40, 7)
    crc = ConformalRiskControl(0.1).fit(p, y)
    grid = np.unique(np.r_[0.0, (1 - p)[y > 0], 1.0])
    assert crc.lambda_ == grid_lambda(p, y, 0.1, grid)
    fine = np.linspace(0, 1, 20001)
    assert grid_lambda(p, y, 0.1, fine) >= crc.lambda_ - 1e-12


def test_ragged_candidate_sets():
    rng = np.random.default_rng(1)
    P = [rng.random(k) for k in (3, 5, 8, 2)]
    Y = [(rng.random(len(p)) < 0.4).astype(float) for p in P]
    crc = ConformalRiskControl(0.3).fit(P, Y)
    keep = crc.keep(P)
    assert [len(k) for k in keep] == [3, 5, 8, 2]
    expected = [np.sum(k * y) / len(y) for k, y in zip(keep, Y, strict=True)]
    assert np.allclose(crc.exposure(P, Y), expected)


def test_guarantee_and_lower_bound_by_simulation():
    rng = np.random.default_rng(2)
    n, m, eps, reps = 30, 6, 0.1, 3000
    got, floor = np.empty(reps), np.empty(reps)
    for t in range(reps):
        p, y = draw(rng, n + 1, m)
        crc = ConformalRiskControl(eps).fit(p[:n], y[:n])
        got[t] = crc.exposure(p[n:], y[n:])[0]
        floor[t] = risk_floor(exposure(p, y, 0.0).mean(), n, eps)
    se = got.std() / np.sqrt(reps)
    assert floor.mean() - 3 * se <= got.mean() <= eps + 3 * se


def test_boundary_case_needs_the_floor():
    rng = np.random.default_rng(3)
    p, y = rng.random((101, 10)), np.zeros((101, 10))
    crc = ConformalRiskControl(0.1).fit(p[:100], y[:100])
    assert crc.lambda_ == 0.0 and crc.exposure(p[100:], y[100:])[0] == 0.0
    assert risk_floor(0.0, 100, 0.1) == 0.0 < 0.1 - 2 / 101


def test_observed_minus_catalogue_identity():
    rng = np.random.default_rng(4)
    C, m = 50, 5
    pi = rng.uniform(0.5, 1.5, C)
    pi = m * pi / pi.sum()
    a = rng.random(C) < 0.2
    exact = (pi * a).sum() / m - a.mean()
    assert np.isclose(observed_minus_catalogue(pi, a, m), exact)


def test_input_checks():
    with pytest.raises(ValueError):
        _as_users([np.array([0.2, 1.2])], [np.array([0.0, 1.0])])
    with pytest.raises(ValueError):
        ConformalRiskControl(1.5)


def test_infeasible_target_recommends_nothing():
    """Proposition 12(a): eps < 1/(n+1) has no feasible strictness."""
    rng = np.random.default_rng(0)
    p = rng.uniform(size=(9, 5))
    y = (rng.uniform(size=(9, 5)) < p).astype(float)
    crc = ConformalRiskControl(epsilon=0.09).fit(p, y)  # 1/(n+1) = 0.1
    assert not crc.feasible_ and crc.lambda_ == 1.0
    assert not np.any(crc.keep(p))
    assert ConformalRiskControl(epsilon=0.1).fit(p, y).feasible_


def test_boundary_candidates():
    """Proposition 12(b): a score equal to lam_hat is dropped, p = 0 is kept below lam = 1."""
    p = np.array([[0.0, 0.4, 1.0]])
    y = np.array([[0.0, 1.0, 1.0]])
    crc = ConformalRiskControl(epsilon=0.9).fit(np.repeat(p, 20, 0), np.repeat(y, 20, 0))
    assert crc.lambda_ in (0.0, 0.6)
    kept = crc.keep(p)[0]
    assert kept[0] and not kept[2]
    if crc.lambda_ == 0.6:
        assert not kept[1]


def test_ties_can_break_the_lower_bound():
    """Proposition 12(c): one tied disliked candidate per user."""
    n, p0, eps = 30, 0.3, 0.5
    p = np.full((n, 1), p0)
    y = np.ones((n, 1))
    crc = ConformalRiskControl(epsilon=eps).fit(p, y)
    assert crc.lambda_ == pytest.approx(1 - p0)
    realised = crc.exposure(p, y).mean()
    floor = risk_floor(1.0, n, eps)
    assert realised == 0.0 < floor


def test_matrix_and_ragged_inputs_give_the_same_threshold():
    rng = np.random.default_rng(3)
    for _ in range(50):
        n, m = rng.integers(1, 30), rng.integers(1, 8)
        p = np.round(rng.random((n, m)), 2)
        y = (rng.random((n, m)) < 0.4).astype(float)
        eps = rng.uniform(0.02, 0.6)
        a = ConformalRiskControl(eps).fit(p, y)
        b = ConformalRiskControl(eps).fit(list(p), list(y))
        assert (a.lambda_, a.feasible_) == (b.lambda_, b.feasible_)
