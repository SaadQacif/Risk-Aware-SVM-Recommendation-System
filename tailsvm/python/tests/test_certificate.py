"""The exact certificate of the CVaR-SVM (docs/theory.md, Proposition 21): it is valid for any
weights and any multipliers, so an inaccurate, perturbed or forged solver output can widen the
proved gap but never pass for optimal."""

import math
from fractions import Fraction

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from tailsvm.cvar_svm import CVaRSVM, _upper_cvar_exact, certify_exact  # noqa: E402


def data(n=80, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.where(X @ np.linspace(1.0, -0.5, d) + 0.5 * rng.normal(size=n) > 0, 1, -1)
    return X, y


def exact_objective(X, s, w, b, alpha, C):
    def margin(row):
        return sum(Fraction(x) * Fraction(v) for x, v in zip(row, w, strict=True)) + Fraction(b)

    hinge = [max(Fraction(0), 1 - int(si) * margin(row)) for row, si in zip(X, s, strict=True)]
    return sum(Fraction(v) ** 2 for v in w) / 2 + Fraction(C) * _upper_cvar_exact(
        hinge, Fraction(alpha)
    )


@pytest.mark.parametrize("alpha", [0.05, 0.3, 0.6, 1.0])
@pytest.mark.parametrize("intercept", [True, False])
def test_an_accurate_fit_is_certified(alpha, intercept):
    X, y = data(seed=1)
    m = CVaRSVM(alpha=alpha, C=5.0, fit_intercept=intercept).fit(X, y)
    cert = m.certify(X, y)
    assert cert.lower <= cert.upper
    assert cert.certifies(1e-6)
    assert cert.weight_radius < 1e-2
    # the exact and the float primal values agree to rounding
    assert float(cert.upper) == pytest.approx(m.objective_, rel=1e-12, abs=1e-12)
    # the repaired multipliers are exactly feasible
    n, cap = len(y), Fraction(5.0) / (Fraction(alpha) * len(y))
    s = np.where(y == m.classes_[1], 1, -1)
    assert all(0 <= r <= cap for r in cert.repaired) and sum(cert.repaired) <= 5
    if intercept:
        assert sum(r * int(si) for r, si in zip(cert.repaired, s, strict=True)) == 0
    assert n == len(cert.repaired)


def test_the_bounds_hold_for_perturbed_weights_and_any_multipliers():
    X, y = data(seed=2)
    s = np.where(y == 1, 1.0, -1.0)
    alpha, C = 0.6, 10.0
    best = CVaRSVM(alpha=alpha, C=C).fit(X, y)
    assert np.linalg.norm(best.coef_) > 0.5
    ref = best.certify(X, y)
    rng = np.random.default_rng(3)
    for k in range(25):
        w = best.coef_ + rng.normal(scale=10.0 ** -rng.uniform(0, 4), size=X.shape[1])
        b = best.intercept_ + rng.normal(scale=0.1)
        lam = [best.dual_coef_, rng.random(len(y)) * 10, -rng.random(len(y)),
               np.zeros(len(y)), rng.normal(size=len(y)) * 1e6][k % 5]  # fmt: skip
        cert = certify_exact(X, s, w, b, lam, alpha, C)
        # weak duality: every lower bound is below every upper bound, whatever the inputs
        assert cert.lower <= ref.upper and ref.lower <= cert.upper
        # the proved gap covers the true suboptimality, which is at least upper - ref.upper
        assert cert.upper - ref.upper <= cert.gap
        # the weight bound holds: |w - w*| <= r(w) and |w_best - w*| <= r(best)
        assert np.linalg.norm(w - best.coef_) <= cert.weight_radius + ref.weight_radius
        assert cert.upper == exact_objective(X, s, w, b, alpha, C)


def test_a_forged_solution_is_not_certified(monkeypatch):
    # The solver reports success, but the weights it returns are off by 20 percent.
    X, y = data(seed=4)
    real_fit = CVaRSVM.fit

    def forged(self, X, y):
        real_fit(self, X, y)
        self.true_coef_ = self.coef_.copy()
        self.coef_ = self.coef_ * 1.2
        return self

    monkeypatch.setattr(CVaRSVM, "fit", forged)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    assert np.linalg.norm(m.true_coef_) > 0.5  # a regime with a non-trivial solution
    cert = m.certify(X, y)
    assert not cert.certifies(1e-3)
    assert cert.weight_radius >= np.linalg.norm(m.coef_ - m.true_coef_) * (1 - 1e-6)


def test_a_wrong_intercept_is_charged_in_the_objective_but_never_bounded():
    X, y = data(seed=5)
    s = np.where(y == 1, 1.0, -1.0)
    m = CVaRSVM(alpha=0.3, C=2.0).fit(X, y)
    good = certify_exact(X, s, m.coef_, m.intercept_, m.dual_coef_, 0.3, 2.0)
    bad = certify_exact(X, s, m.coef_, m.intercept_ + 0.5, m.dual_coef_, 0.3, 2.0)
    assert bad.upper > good.upper and bad.gap > good.gap
    assert not hasattr(bad, "intercept_radius")


@pytest.mark.parametrize(
    "change",
    [
        {"coef": np.array([np.nan, 0.0, 0.0])},
        {"intercept": np.inf},
        {"dual_coef": np.full(80, np.nan)},
        {"alpha": 0.0},
        {"C": -1.0},
        {"s": np.zeros(80)},
        {"coef": np.zeros(2)},
    ],
)
def test_invalid_solver_output_is_refused(change):
    X, y = data()
    args = {"X": X, "s": np.where(y == 1, 1.0, -1.0), "coef": np.zeros(3), "intercept": 0.0,
            "dual_coef": np.zeros(80), "alpha": 0.2, "C": 1.0}  # fmt: skip
    args.update(change)
    with pytest.raises(ValueError):
        certify_exact(**args)


def test_zero_weights_and_zero_multipliers_give_the_trivial_bounds():
    X, y = data()
    s = np.where(y == 1, 1.0, -1.0)
    cert = certify_exact(X, s, np.zeros(3), 0.0, np.zeros(80), 0.2, 3.0)
    assert cert.upper == 3  # all hinge losses are 1, so C * CVaR = C
    assert cert.lower == 0 and cert.gap == 3
    assert cert.weight_radius >= math.sqrt(6)
