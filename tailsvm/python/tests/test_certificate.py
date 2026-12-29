# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""The exact certificate of the CVaR-SVM (docs/theory.md, Proposition 21): it is valid for any
weights and any multipliers, so an inaccurate, perturbed or forged solver output can widen the
proved gap but never pass for optimal."""

import math
import warnings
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


# Contracts of the verifier itself, pinned exactly (mutation testing showed them untested).


def test_certifies_compares_the_gap_with_a_relative_tolerance():
    from tailsvm.cvar_svm import ExactCertificate

    def cert(upper, gap):
        return ExactCertificate(Fraction(upper), Fraction(upper) - gap, gap, 0.0, ())

    tol = Fraction(1, 1024)  # a binary64 number, so that Fraction(tol) is exact
    assert cert(0.5, tol).certifies(2**-10)  # scale max(1, |upper|) = 1, equality passes
    assert not cert(0.5, tol * Fraction(3, 2)).certifies(2**-10)
    assert cert(4, 4 * tol).certifies(2**-10)  # scale |upper| = 4
    assert not cert(4, 4 * tol + Fraction(1, 10**9)).certifies(2**-10)
    assert cert(-4, 4 * tol).certifies(2**-10)


def test_the_square_root_is_rounded_up_and_tight():
    from tailsvm.cvar_svm import _sqrt_up

    for x in (Fraction(4), Fraction(1, 4), Fraction(0), Fraction(2), Fraction(1, 3),
              Fraction(10**30 + 1), Fraction(1, 10**300), Fraction(2) ** -1000):  # fmt: skip
        r = _sqrt_up(x)
        assert Fraction(r) ** 2 >= x
        # for a binary64 x the result is the smallest such float
        if Fraction(float(x)) == x and r > 0:
            assert Fraction(math.nextafter(r, -math.inf)) ** 2 < x
    assert _sqrt_up(Fraction(4)) == 2.0 and _sqrt_up(Fraction(1, 4)) == 0.5


def test_the_weight_radius_is_the_root_of_twice_the_gap():
    from tailsvm.cvar_svm import _sqrt_up

    X, y = data(seed=4)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    s = np.where(y == m.classes_[1], 1.0, -1.0)
    cert = certify_exact(X, s, 1.1 * m.coef_, m.intercept_, m.dual_coef_, 0.6, 10.0)
    assert cert.gap > 0 and cert.weight_radius == _sqrt_up(2 * cert.gap)


@pytest.mark.parametrize("which", ["s", "coef", "dual"])
def test_each_inconsistent_shape_is_refused(which):
    X, y = data(n=10, seed=5)
    s, w, lam = np.where(y == 1, 1.0, -1.0), np.zeros(3), np.zeros(10)
    bad = {"s": (s[:-1], w, lam), "coef": (s, w[:-1], lam), "dual": (s, w, lam[:-1])}[which]
    with pytest.raises(ValueError, match="inconsistent shapes"):
        certify_exact(X, bad[0], bad[1], 0.0, bad[2], 0.5, 1.0)


@pytest.mark.parametrize("alpha, C", [(0.0, 1.0), (1.5, 1.0), (0.5, 0.0), (0.5, -1.0)])
def test_alpha_and_C_outside_their_ranges_are_refused(alpha, C):
    X, y = data(n=10, seed=6)
    s = np.where(y == 1, 1.0, -1.0)
    with pytest.raises(ValueError, match="alpha in"):
        certify_exact(X, s, np.zeros(3), 0.0, np.zeros(10), alpha, C)


def test_C_below_one_and_alpha_one_are_accepted():
    X, y = data(n=10, seed=6)
    s = np.where(y == 1, 1.0, -1.0)
    cert = certify_exact(X, s, np.zeros(3), 0.0, np.zeros(10), 1.0, 0.5)
    assert cert.upper == Fraction(1, 2)  # zero weights: every hinge loss is 1


def test_without_an_intercept_the_intercept_argument_is_ignored():
    X, y = data(seed=7)
    m = CVaRSVM(alpha=0.6, C=10.0, fit_intercept=False).fit(X, y)
    s = np.where(y == m.classes_[1], 1.0, -1.0)
    a = certify_exact(X, s, m.coef_, 0.0, m.dual_coef_, 0.6, 10.0, fit_intercept=False)
    b = certify_exact(X, s, m.coef_, 5.0, m.dual_coef_, 0.6, 10.0, fit_intercept=False)
    assert a == b


def test_certify_checks_the_number_of_features():
    X, y = data(seed=8)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    with pytest.raises(ValueError):
        m.certify(np.c_[X, X[:, 0]], y)
    assert m.n_features_in_ == 3


def test_the_float_diagnostics_match_the_exact_certificate_and_the_kkt_conditions():
    for alpha, intercept in ((0.3, True), (0.6, False), (1.0, True)):
        X, y = data(seed=9)
        m = CVaRSVM(alpha=alpha, C=10.0, fit_intercept=intercept).fit(X, y)
        cert, d = m.certify(X, y), m.diagnostics_
        assert d["primal"] == m.objective_
        assert d["dual"] == pytest.approx(float(cert.lower), rel=1e-9, abs=1e-12)
        assert d["gap"] == pytest.approx(float(cert.gap), abs=1e-9)
        # the KKT residuals of the problem in docs/theory.md, Section 9, recomputed here
        s = np.where(y == m.classes_[1], 1.0, -1.0)
        lam, n = m.dual_coef_, len(y)
        cap = 10.0 / (alpha * n)
        f = s * (X @ m.coef_ + m.intercept_)
        xi = np.maximum(m.rho_ - f, 0.0)
        want = {
            "stationarity_w": np.max(np.abs(m.coef_ - X.T @ (lam * s))),
            "stationarity_b": abs(lam @ s) if intercept else 0.0,
            "dual_box": max(0.0, -lam.min(), (lam - cap).max()),
            "dual_sum": max(0.0, lam.sum() - 10.0),
            "complementarity_margin": np.max(np.abs(lam * (f - m.rho_ + xi))),
            "complementarity_slack": np.max(np.abs((cap - lam) * xi)),
            "complementarity_rho": abs((10.0 - lam.sum()) * (1.0 - m.rho_)),
        }
        for key, value in want.items():
            assert d["residuals"][key] == pytest.approx(value, rel=1e-9, abs=1e-12), key
            assert d["residuals"][key] < 1e-4, key


def test_a_gap_above_tol_warns():
    from sklearn.exceptions import ConvergenceWarning

    X, y = data(seed=10)
    with pytest.warns(ConvergenceWarning, match="relative duality gap"):
        CVaRSVM(alpha=0.6, C=10.0, tol=0.0).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CVaRSVM(alpha=0.6, C=10.0).fit(X, y)


@pytest.mark.parametrize("params", [{"alpha": 0.0}, {"alpha": 1.5}, {"C": 0.0}, {"tol": -1.0}])
def test_fit_refuses_parameters_outside_their_ranges(params):
    X, y = data(n=20, seed=11)
    with pytest.raises(ValueError):
        CVaRSVM(**params).fit(X, y)


def test_tol_zero_and_the_documented_defaults():
    m = CVaRSVM()
    assert (m.alpha, m.C, m.fit_intercept, m.solver, m.tol) == (0.1, 1.0, True, "CLARABEL", 1e-6)
    X, y = data(n=20, seed=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CVaRSVM(tol=0.0).fit(X, y)


def test_predict_is_the_sign_of_the_decision_function_in_label_space():
    X, y = data(seed=13)
    labels = np.where(y == 1, "spam", "ham")
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, labels)
    f = m.decision_function(X)
    assert list(m.classes_) == ["ham", "spam"]
    assert (m.predict(X) == np.where(f > 0, "spam", "ham")).all()
    assert set(m.predict(X)) == {"ham", "spam"}
    Z = np.zeros((1, 3))
    m.intercept_, m.coef_ = 0.0, np.zeros(3)
    assert m.predict(Z).tolist() == ["ham"]  # f = 0 is the negative class


def test_the_float_upper_cvar_matches_the_exact_one():
    from tailsvm.cvar_svm import upper_cvar

    rng = np.random.default_rng(14)
    for _ in range(50):
        losses = rng.random(int(rng.integers(1, 12))) * 3
        for alpha in (0.05, 0.25, 1 / 3, 0.5, 1.0):
            exact = _upper_cvar_exact([Fraction(v) for v in losses], Fraction(alpha))
            assert upper_cvar(losses, alpha) == pytest.approx(float(exact), rel=1e-12)
    for alpha in (0.0, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            upper_cvar([1.0], alpha)


def test_the_float_diagnostics_repair_arbitrary_multipliers_as_the_exact_certificate_does():
    X, y = data(seed=15)
    for intercept in (True, False):
        m = CVaRSVM(alpha=0.6, C=10.0, fit_intercept=intercept).fit(X, y)
        s = np.where(y == m.classes_[1], 1.0, -1.0)
        cap = 10.0 / (0.6 * len(y))
        rng = np.random.default_rng(16)
        for lam in (
            np.where(s > 0, 2 * cap, 0.1 * cap),  # positives above the box, pos > neg
            np.where(s > 0, 0.1 * cap, 0.9 * cap),  # neg > pos
            rng.random(len(y)) * 3 * cap,  # sum above C
            np.full(len(y), 0.01 * cap),
        ):
            m.dual_coef_ = lam
            d = m._diagnostics(X, s)
            cert = certify_exact(X, s, m.coef_, m.intercept_, lam, 0.6, 10.0, intercept)
            assert d["dual"] == pytest.approx(float(cert.lower), rel=1e-9, abs=1e-9)


def test_fit_records_status_tags_and_the_relative_gap_it_warns_about():
    X, y = data(seed=17)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    assert m.solver_status_ in ("optimal", "optimal_inaccurate")
    assert m.__sklearn_tags__().classifier_tags.multi_class is False
    for C, low, high in ((1.5, 1, 2), (10.0, 2, np.inf)):  # objectives on both sides of 2
        with pytest.warns(Warning) as record:
            m2 = CVaRSVM(alpha=0.6, C=C, tol=0.0).fit(X, y)
        assert low < abs(m2.objective_) < high
        relative = m2.diagnostics_["gap"] / max(1.0, abs(m2.objective_))
        assert f"relative duality gap {relative:.2e}" in str(record[0].message)


def test_decision_function_checks_the_number_of_features():
    X, y = data(seed=18)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    with pytest.raises(ValueError):
        m.decision_function(np.c_[X, X[:, 0]])
    assert m.n_features_in_ == 3 and m.decision_function(X).shape == (len(y),)
