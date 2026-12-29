# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""The exact certificate against an independent rational reference of Proposition 21, the
rounded-up square root at every magnitude, the exact messages of the CVaR-SVM, and the rule
that every input is read as float64."""

import math
import os
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from tailsvm.cvar_svm import (  # noqa: E402
    CVaRSVM,
    _sqrt_up,
    _upper_cvar_exact,
    certify_exact,
    upper_cvar,
)


def data(n=40, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.where(X @ np.linspace(1.0, -0.5, d) + 0.5 * rng.normal(size=n) > 0, 1, -1)
    return X, y


def reference_lower(X, s, lam, alpha, C, intercept):
    """D(lambda) at the repaired multipliers, from the statement of Proposition 21."""
    n = len(s)
    cap = Fraction(C) / (Fraction(alpha) * n)
    rep = [min(max(Fraction(x), Fraction(0)), cap) for x in lam]
    if intercept:
        pos = sum(r for r, si in zip(rep, s, strict=True) if si > 0)
        neg = sum(r for r, si in zip(rep, s, strict=True) if si < 0)
        if pos > neg:
            rep = [r * neg / pos if si > 0 else r for r, si in zip(rep, s, strict=True)]
        elif neg > pos:
            rep = [r * pos / neg if si < 0 else r for r, si in zip(rep, s, strict=True)]
    total = sum(rep)
    if total > Fraction(C):
        rep = [r * Fraction(C) / total for r in rep]
    v = [sum(r * int(si) * Fraction(row[j]) for r, si, row in zip(rep, s, X, strict=True))
         for j in range(X.shape[1])]  # fmt: skip
    return sum(rep) - sum(x * x for x in v) / 2


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("case", range(6))
def test_the_repaired_lower_bound_is_the_reference_value(intercept, case):
    X, y = data(seed=case)
    s = y.astype(float)
    rng = np.random.default_rng(case)
    alpha, C = 0.4, 3.0
    cap = C / (alpha * len(s))
    lam = [
        np.where(s > 0, 2 * cap, 0.1 * cap),  # positives clipped, then pos > neg
        np.where(s > 0, 0.1 * cap, 0.9 * cap),  # neg > pos
        rng.random(len(s)) * 3 * cap,  # sum above C
        rng.normal(size=len(s)) * cap,  # negative multipliers are clipped to 0
        np.where(s > 0, 0.5 * cap, 0.5 * cap * (s > 0).sum() / (s < 0).sum()),  # balanced
        np.full(len(s), cap) * C / (cap * len(s)),  # sum exactly C
    ][case]
    w = rng.normal(size=X.shape[1])
    cert = certify_exact(X, s, w, 0.3, lam, alpha, C, intercept)
    assert cert.lower == reference_lower(X, s, lam, alpha, C, intercept)
    assert cert.gap == cert.upper - cert.lower


def test_the_float_diagnostics_clip_negative_multipliers_and_report_them():
    X, y = data(seed=7)
    m = CVaRSVM(alpha=0.5, C=2.0).fit(X, y)
    s = np.where(y == m.classes_[1], 1.0, -1.0)
    lam = np.random.default_rng(8).normal(size=len(y))
    m.dual_coef_ = lam
    d = m._diagnostics(X, s)
    cert = certify_exact(X, s, m.coef_, m.intercept_, lam, 0.5, 2.0)
    assert d["dual"] == pytest.approx(float(cert.lower), rel=1e-9, abs=1e-9)
    cap = 2.0 / (0.5 * len(y))
    assert d["residuals"]["dual_box"] == max(-lam.min(), (lam - cap).max())


def test_every_input_is_read_as_float64():
    X, y = data(seed=2)
    s = y.astype(float)
    w, lam = np.array([0.5, -0.25, 0.125]), np.full(len(s), 0.01)
    as_fractions = [[Fraction(x).limit_denominator(7) for x in row] for row in X]
    rounded = np.array([[float(x) for x in row] for row in as_fractions])
    third = Fraction(1, 3)
    a = certify_exact(as_fractions, [Fraction(int(v)) for v in s], [third] * 3, third,
                      [third / 100] * len(s), 0.5, 1.0)  # fmt: skip
    b = certify_exact(rounded, s, [float(third)] * 3, float(third), [float(third / 100)] * len(s),
                      0.5, 1.0)  # fmt: skip
    assert (a.upper, a.lower) == (b.upper, b.lower)
    assert certify_exact(X.astype(np.float32), s, w.astype(np.float32), 0.0, lam, 0.5, 1.0) == (
        certify_exact(X.astype(np.float32).astype(float), s, w, 0.0, lam, 0.5, 1.0)
    )
    assert upper_cvar([third, Fraction(2, 3), 1], 0.5) == upper_cvar(
        [float(third), 2 / 3, 1.0], 0.5
    )
    m = CVaRSVM(alpha=0.5, C=1.0).fit(as_fractions, y)
    assert m.coef_.dtype == float and isinstance(m.intercept_, float)
    assert m.decision_function(as_fractions).dtype == float
    cert = m.certify(as_fractions, y)
    assert cert.upper == certify_exact(rounded, s, m.coef_, m.intercept_, m.dual_coef_, 0.5,
                                       1.0).upper  # fmt: skip


def floor_sqrt_float(x):
    """The smallest float r with r * r >= x, by bisection over the float bit patterns."""
    lo, hi = 0, np.float64(np.inf).view(np.int64).item()
    while lo < hi:
        mid = (lo + hi) // 2
        r = np.int64(mid).view(np.float64).item()
        if math.isfinite(r) and Fraction(r) * Fraction(r) >= x:
            hi = mid
        elif not math.isfinite(r):
            hi = mid
        else:
            lo = mid + 1
    return np.int64(lo).view(np.float64).item()


def test_the_square_root_is_the_smallest_float_whose_square_is_not_below_x():
    rng = np.random.default_rng(4)
    xs = [Fraction(int(rng.integers(1, 10**6)), int(rng.integers(1, 10**6))) for _ in range(30)]
    xs += [Fraction(2) ** int(e) * Fraction(int(rng.integers(1, 99)), 7)
           for e in rng.integers(-2000, 2000, 40)]  # fmt: skip
    floats = [float(f) for f in 10.0 ** rng.uniform(-160, 150, 40)] + [5e-324, 1e-160, 1.0]
    xs += [Fraction(f) ** 2 for f in floats]  # exact squares of floats
    xs += [Fraction(f) ** 2 * (1 + Fraction(1, 2**80)) for f in floats[:10]]  # just above them
    for x in xs:
        assert _sqrt_up(x) == floor_sqrt_float(x), x
    for f in floats:
        assert _sqrt_up(Fraction(f) ** 2) == f
    assert _sqrt_up(Fraction(10) ** 700) == math.inf
    with pytest.raises(ValueError, match=r"^x must be non-negative$"):
        _sqrt_up(Fraction(-1))


def test_the_exact_upper_cvar_with_no_full_terms():
    assert _upper_cvar_exact([Fraction(3), Fraction(1)], Fraction(1, 4)) == 3
    assert upper_cvar([3.0, 1.0], 0.25) == 3.0


X0, Y0 = data()
S0 = Y0.astype(float)
# numpy 2 writes an int64 as np.int64(7) and numpy 1 as 7, so the expected text is built the
# same way as the message
SHAPES = "X, s, coef and dual_coef have inconsistent shapes"
RANGES = "labels must be +-1, alpha in (0, 1] and C > 0"
CASES = [
    (
        lambda: certify_exact(np.zeros((0, 3)), [], np.zeros(3), 0.0, [], 0.5, 1.0),
        "a certificate needs at least one training point",
    ),
    (lambda: certify_exact(X0, S0[:-1], np.zeros(3), 0.0, np.zeros(40), 0.5, 1.0), SHAPES),
    (lambda: certify_exact(X0, S0, np.zeros(2), 0.0, np.zeros(40), 0.5, 1.0), SHAPES),
    (
        lambda: certify_exact(X0, S0, [math.nan] * 3, 0.0, np.zeros(40), 0.5, 1.0),
        "a certificate needs finite data, weights and multipliers",
    ),
    (lambda: certify_exact(X0, S0 * 2, np.zeros(3), 0.0, np.zeros(40), 0.5, 1.0), RANGES),
    (lambda: certify_exact(X0, S0, np.zeros(3), 0.0, np.zeros(40), 0.0, 1.0), RANGES),
    (lambda: certify_exact(X0, S0, np.zeros(3), 0.0, np.zeros(40), 1.5, 1.0), RANGES),
    (lambda: certify_exact(X0, S0, np.zeros(3), 0.0, np.zeros(40), 0.5, 0.0), RANGES),
    (lambda: upper_cvar([], 0.5), "losses must be a non-empty 1-d array of finite values"),
    (lambda: CVaRSVM(C=0.0).fit(X0, Y0), "C must be a positive finite number"),
    (lambda: CVaRSVM(tol=-1.0).fit(X0, Y0), "tol must be non-negative"),
    (
        lambda: CVaRSVM().fit(X0, np.arange(40) % 3),
        "Only binary classification is supported. CVaRSVM needs 2 classes.",
    ),
    (lambda: CVaRSVM().fit(X0, np.ones(40)), "CVaRSVM needs 2 classes, got 1 class"),
    (
        lambda: CVaRSVM().fit(X0, Y0).certify(X0, np.where(Y0 > 0, 7, -1)),
        f"y has labels outside classes_ {list(np.array([-1, 1]))}: {list(np.array([7]))}",
    ),
    (
        lambda: CVaRSVM().fit(X0, Y0).certify(X0, np.r_[np.arange(2, 9), Y0[7:]]),
        f"y has labels outside classes_ {list(np.array([-1, 1]))}: {list(np.arange(2, 7))}",
    ),
    (
        lambda: CVaRSVM().fit(X0, Y0).certify(X0, Y0[:-1]),
        "y must be a 1-d array with one label per row (40), got shape (39,)",
    ),
]


@pytest.mark.parametrize("call, message", CASES)
def test_each_error_has_its_exact_message(call, message):
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        call()


def test_a_continuous_target_is_refused_by_name():
    with pytest.raises(ValueError, match="y"):
        CVaRSVM().fit(X0, np.linspace(0, 1, 40))


@pytest.mark.skipif(
    "MUTANT_UNDER_TEST" in os.environ,
    reason="mutmut's trampoline adds a frame between the caller and fit",
)
def test_the_convergence_warning_points_at_the_caller():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CVaRSVM(tol=0.0).fit(X0, Y0)
    found = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert found and all(w.filename == __file__ for w in found)


def test_an_inaccurate_solve_is_accepted_and_any_other_status_is_refused(monkeypatch):
    real = cp.Problem.solve

    def fake(status):
        def solve(self, *args, **kwargs):
            out = real(self, *args, **kwargs)
            self._status = status
            return out

        return solve

    monkeypatch.setattr(cp.Problem, "solve", fake("optimal_inaccurate"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CVaRSVM().fit(X0, Y0)
    assert model.solver_status_ == "optimal_inaccurate"
    monkeypatch.setattr(cp.Problem, "solve", fake("infeasible"))
    with pytest.raises(RuntimeError, match=r"^solver status infeasible$"):
        CVaRSVM().fit(X0, Y0)
