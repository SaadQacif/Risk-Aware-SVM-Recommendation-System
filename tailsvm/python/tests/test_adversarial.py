# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Adversarial inputs: degenerate and badly scaled training data for the CVaR-SVM, corrupted
fitted parameters, mixed numeric types, and very many nearly equal ranking keys. The
certificate must keep valid bounds whatever it is given (docs/theory.md, Proposition 21)."""

import math
import time
from fractions import Fraction

import numpy as np
import pytest

from tailsvm import cvar_rank, lexicographic, lower_cvar, mean, score

cvxpy = pytest.importorskip("cvxpy")
from tailsvm.cvar_svm import CVaRSVM, certify_exact  # noqa: E402


class _quiet:
    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore")

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


def blobs(n, d, seed, imbalance=0.5, scale=1.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < imbalance).astype(int)
    y[0], y[1] = 0, 1  # both classes present
    X = rng.normal(size=(n, d)) * scale + (2 * y[:, None] - 1) * scale
    return X, y


def reference(X, y, alpha, C):
    """A second solve, from scaled data, to measure the distance of a fit to the optimum."""
    with _quiet():
        return CVaRSVM(alpha=alpha, C=C).fit(X, y)


def check_bounds(model, X, y):
    cert = model.certify(X, y)
    assert cert.lower <= cert.upper
    return cert


DATASETS = {
    "nearly singular": lambda: (lambda X, y: (np.c_[X, X[:, 0] + 1e-12 * X[:, 1]], y))(
        *blobs(60, 2, 1)
    ),
    "extreme imbalance": lambda: blobs(80, 3, 2, imbalance=0.03),
    "redundant features": lambda: (lambda X, y: (np.c_[X, X, 2 * X], y))(*blobs(60, 2, 3)),
    "constant feature": lambda: (lambda X, y: (np.c_[X, np.full(len(X), 7.0)], y))(
        *blobs(60, 2, 4)
    ),
    "large scale": lambda: blobs(60, 3, 5, scale=1e6),
    "small scale": lambda: blobs(60, 3, 6, scale=1e-6),
}


@pytest.mark.parametrize("name", sorted(DATASETS))
@pytest.mark.parametrize("C", [1e-4, 1.0, 1e4])
def test_degenerate_data_keep_valid_certificates(name, C):
    X, y = DATASETS[name]()
    with np.errstate(all="ignore"), _quiet():
        model = CVaRSVM(alpha=0.2, C=C).fit(X, y)
    cert = check_bounds(model, X, y)
    # the two radii together cover the distance between two solves, whenever both are finite
    tight = reference(X, y, 0.2, C)
    dist = math.dist(model.coef_.tolist(), tight.coef_.tolist())
    tight_cert = tight.certify(X, y)
    if math.isfinite(cert.weight_radius) and math.isfinite(tight_cert.weight_radius):
        assert dist <= cert.weight_radius + tight_cert.weight_radius + 1e-9 * (1 + dist)


@pytest.mark.parametrize(
    "corrupt",
    [
        "huge weights",
        "nan-free noise",
        "zero",
        "sign flip",
        "wild multipliers",
        "negative multipliers",
    ],
)
def test_corrupted_parameters_keep_valid_bounds(corrupt):
    X, y = blobs(50, 3, 7)
    with _quiet():
        model = CVaRSVM(alpha=0.3, C=2.0).fit(X, y)
    s = np.where(y == model.classes_[1], 1.0, -1.0)
    w, b, lam = model.coef_.ravel().copy(), float(model.intercept_), model.dual_coef_.copy()
    rng = np.random.default_rng(8)
    if corrupt == "huge weights":
        w = w * 1e150
    elif corrupt == "nan-free noise":
        w, b = w + rng.normal(size=w.shape), b + 5.0
    elif corrupt == "zero":
        w, lam = np.zeros_like(w), np.zeros_like(lam)
    elif corrupt == "sign flip":
        w = -w
    elif corrupt == "wild multipliers":
        lam = rng.uniform(0, 1e6, size=lam.shape)
    else:
        lam = -np.abs(lam) - 1.0
    cert = certify_exact(X, s, w, b, lam, 0.3, 2.0)
    good = model.certify(X, y)
    # any upper bound is above any lower bound: both bound the same optimum
    assert cert.lower <= good.upper and good.lower <= cert.upper
    dist = math.dist(w.tolist(), model.coef_.ravel().tolist())
    if math.isfinite(cert.weight_radius) and math.isfinite(good.weight_radius):
        assert dist <= cert.weight_radius + good.weight_radius + 1e-9 * (1 + dist)


def test_mixed_numeric_types_give_the_float64_results():
    levels_int, levels_f = [1, 2, 3], [1.0, 2.0, 3.0]
    # rows that sum to 1 in float32 too; float32 rows that do not are refused, as in float64
    P32 = np.array([[0.25, 0.25, 0.5], [0.5, 0.125, 0.375]], dtype=np.float32)
    P64 = P32.astype(np.float64)
    for a in (Fraction(1, 2), np.float32(0.5), np.float64(0.5), 0.5):
        np.testing.assert_array_equal(
            lower_cvar(levels_int, P32, a), lower_cvar(levels_f, P64, 0.5)
        )
        np.testing.assert_array_equal(cvar_rank(levels_int, P32, a), cvar_rank(levels_f, P64, 0.5))
    np.testing.assert_array_equal(mean(np.array(levels_int, np.int8), P32), mean(levels_f, P64))


@pytest.mark.parametrize("seed", range(5))
def test_a_level_with_no_mass_changes_no_exact_rank(seed):
    rng = np.random.default_rng(seed)
    levels = np.array([0.0, 1.0, 1e18])
    P = rng.dirichlet(np.ones(3) * 0.3, size=40)
    P[rng.random(40) < 0.3] = [0.0, 1.0, 0.0]
    base = cvar_rank(levels, P, 0.5)
    for where in range(3):
        new_level = (levels[where - 1] + levels[where]) / 2 if where else -1.0
        lv = np.insert(levels, where, new_level)
        Q = np.insert(P, where, 0.0, axis=1)
        np.testing.assert_array_equal(cvar_rank(np.sort(lv), Q, 0.5), base)


def test_many_nearly_equal_keys_are_ranked_exactly_and_quickly():
    rng = np.random.default_rng(9)
    n = 200_000
    base = 1.0 + rng.integers(0, 50, n) * 2.0**-52  # keys a few ulps apart
    t = time.perf_counter()
    ranks = lexicographic(base, np.zeros(n))
    assert time.perf_counter() - t < 5
    assert ranks.max() == len(np.unique(base))
    t = time.perf_counter()
    grid = lexicographic(base, np.zeros(n), tol=2.0**-52)
    assert time.perf_counter() - t < 30
    cells = {math.floor(Fraction(x) / Fraction(2.0**-52) + Fraction(1, 2)) for x in np.unique(base)}
    assert grid.max() == len(cells)
    P = np.tile([[0.2, 0.3, 0.5]], (20_000, 1))
    P[:, 0] += rng.integers(0, 3, 20_000) * 2.0**-55  # nearly identical rows, all tied
    t = time.perf_counter()
    ranks = score([1.0, 2.0, 3.0], P, by="cvar", alpha=0.1)
    assert time.perf_counter() - t < 30
    assert ranks.max() <= 3
