# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from sklearn.svm import SVC, NuSVC  # noqa: E402

from tailsvm.cvar_svm import CVaRSVM, upper_cvar  # noqa: E402


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = np.where(X @ np.array([1.0, -0.5, 0.3]) + 0.4 * rng.normal(size=n) > 0, 1, -1)
    return X, y


def test_upper_cvar_matches_its_definition():
    v = np.array([0.0, 1.0, 2.0, 3.0])
    assert upper_cvar(v, 0.5) == pytest.approx(2.5)
    assert upper_cvar(v, 1.0) == pytest.approx(1.5)
    assert upper_cvar(v, 0.375) == pytest.approx((3 + 0.5 * 2) / 1.5)


def test_alpha_one_is_the_ordinary_svm():
    X, y = data()
    C = 5.0
    ours = CVaRSVM(alpha=1.0, C=C).fit(X, y)
    ref = SVC(kernel="linear", C=C / len(y), tol=1e-8).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_[0], atol=2e-3)
    assert ours.intercept_ == pytest.approx(ref.intercept_[0], abs=5e-3)


def test_solution_is_optimal_and_reports_its_cvar():
    X, y = data(seed=1)
    for alpha in (0.05, 0.2):
        m = CVaRSVM(alpha=alpha, C=10.0).fit(X, y)
        obj = 0.5 * m.coef_ @ m.coef_ + 10.0 * m.cvar_
        assert obj == pytest.approx(m.objective_, rel=1e-4)
        assert m.var_ >= -1e-6  # the optimal threshold is non-negative for alpha < 1
        other = CVaRSVM(alpha=1.0, C=10.0).fit(X, y)  # any other (w, b) is no better
        other_obj = 0.5 * other.coef_ @ other.coef_ + 10.0 * upper_cvar(
            other.hinge_losses(X, y), alpha
        )
        assert m.objective_ <= other_obj + 1e-6


def test_tail_losses_shrink_as_alpha_falls():
    X, y = data(seed=2)
    worst = [CVaRSVM(alpha=a, C=10.0).fit(X, y) for a in (1.0, 0.1)]
    tail = [upper_cvar(mdl.hinge_losses(X, y), 0.1) for mdl in worst]
    assert tail[1] <= tail[0] + 1e-6


def test_the_three_regimes():
    """c in (0, 1): the nu-SVM with nu = alpha, rescaled. c = 0: the soft-margin SVM with
    penalty C/(alpha n). Small alpha on noisy data: w = 0."""
    X, y = data(seed=0)
    n = len(y)
    mid = CVaRSVM(alpha=0.3, C=1.0).fit(X, y)
    assert 0 < mid.var_ < 1
    nu = NuSVC(nu=0.3, kernel="linear", tol=1e-10).fit(X, y)
    scale = np.linalg.norm(mid.coef_) / np.linalg.norm(nu.coef_[0])
    assert np.allclose(mid.coef_, scale * nu.coef_[0], atol=1e-4)
    assert mid.intercept_ == pytest.approx(scale * nu.intercept_[0], abs=1e-3)

    capped = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    assert abs(capped.var_) < 1e-6
    ref = SVC(kernel="linear", C=10.0 / (0.6 * n), tol=1e-10).fit(X, y)
    assert np.allclose(capped.coef_, ref.coef_[0], atol=2e-3)

    flat = CVaRSVM(alpha=0.1, C=10.0).fit(X, y)
    assert np.linalg.norm(flat.coef_) < 1e-4


# Certificates and the theory of docs/theory.md, Section 10.


def solve_dual(X, s, alpha, C, intercept=True):
    """(D) of Theorem 14, solved independently of the primal."""
    n = len(s)
    lam = cp.Variable(n)
    cons = [lam >= 0, lam <= C / (alpha * n), cp.sum(lam) <= C]
    if intercept:
        cons.append(s @ lam == 0)
    obj = cp.sum(lam) - 0.5 * cp.sum_squares(X.T @ cp.multiply(lam, s))
    prob = cp.Problem(cp.Maximize(obj), cons)
    prob.solve(solver="CLARABEL")
    return np.asarray(lam.value), prob.value


@pytest.mark.parametrize("alpha", [0.05, 0.2, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("intercept", [True, False])
def test_certificate_gap_and_kkt_residuals(alpha, intercept):
    X, y = data(n=200, seed=3)
    m = CVaRSVM(alpha=alpha, C=4.0, fit_intercept=intercept).fit(X, y)
    cert = m.diagnostics_
    scale = max(1.0, abs(cert["primal"]))
    assert -1e-9 * scale <= cert["gap"] <= 1e-6 * scale
    for name, r in cert["residuals"].items():
        assert r <= 1e-5 * scale, name


@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.7])
def test_primal_and_independent_dual_agree(alpha):
    """Strong duality and w = sum_i lambda_i y_i x_i (Theorem 14)."""
    X, y = data(n=150, seed=4)
    s = np.where(y > 0, 1.0, -1.0)
    m = CVaRSVM(alpha=alpha, C=3.0).fit(X, y)
    lam, dual_value = solve_dual(X, s, alpha, 3.0)
    assert dual_value == pytest.approx(m.objective_, rel=1e-6, abs=1e-8)
    assert np.allclose((lam * s) @ X, m.coef_, atol=1e-5)


def test_weak_duality_for_random_dual_feasible_points():
    X, y = data(n=120, seed=5)
    s = np.where(y > 0, 1.0, -1.0)
    alpha, C = 0.25, 2.0
    m = CVaRSVM(alpha=alpha, C=C).fit(X, y)
    rng = np.random.default_rng(0)
    cap = C / (alpha * len(s))
    for _ in range(200):
        lam = rng.uniform(0, cap, len(s))
        pos, neg = lam[s > 0].sum(), lam[s < 0].sum()
        lam[s > 0] *= min(pos, neg) / pos
        lam[s < 0] *= min(pos, neg) / neg
        lam *= min(1.0, C / lam.sum())
        v = (lam * s) @ X
        assert lam.sum() - 0.5 * v @ v <= m.objective_ + 1e-9


@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.6])
def test_nu_property_counts(alpha):
    """Proposition 15: |E| <= alpha n s / C, and |S| >= alpha n when rho < 1."""
    X, y = data(n=200, seed=6)
    C = 5.0
    m = CVaRSVM(alpha=alpha, C=C).fit(X, y)
    n = len(y)
    s = np.where(y > 0, 1.0, -1.0)
    f = s * m.decision_function(X)
    lam, total = m.dual_coef_, m.dual_coef_.sum()
    tol = 1e-6
    errors = np.sum(f < m.rho_ - tol)
    assert errors <= alpha * n * total / C + 1e-6
    if m.rho_ < 1 - 1e-6:
        assert total == pytest.approx(C, rel=1e-6)
        assert np.sum(lam > tol * C / (alpha * n)) >= np.floor(alpha * n)


def reduced_hulls_meet(Xp, Xm, mu):
    """Feasibility LP: is there u, v with 0 <= u, v <= mu, sum 1 each and Xp' u = Xm' v?"""
    from scipy.optimize import linprog

    p, q, d = len(Xp), len(Xm), Xp.shape[1]
    A_eq = np.zeros((d + 2, p + q))
    A_eq[:d, :p], A_eq[:d, p:] = Xp.T, -Xm.T
    A_eq[d, :p] = 1.0
    A_eq[d + 1, p:] = 1.0
    b_eq = np.r_[np.zeros(d), 1.0, 1.0]
    res = linprog(np.zeros(p + q), A_eq=A_eq, b_eq=b_eq, bounds=[(0, min(mu, 1.0))] * (p + q),
                  method="highs")  # fmt: skip
    return res.status == 0


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("alpha", [0.05, 0.15, 0.4, 0.8])
def test_trivial_solution_iff_reduced_hulls_meet(seed, alpha):
    """Proposition 16, checked against an independent feasibility LP."""
    rng = np.random.default_rng(seed)
    n = 80
    X = rng.normal(size=(n, 2))
    y = np.where(X @ np.array([1.0, 0.5]) + rng.normal(scale=1.0, size=n) > 0, 1, -1)
    m = CVaRSVM(alpha=alpha, C=2.0).fit(X, y)
    n_min = min(np.sum(y > 0), np.sum(y < 0))
    mu = max(2 / (alpha * n), 1 / n_min)
    meet = reduced_hulls_meet(X[y > 0], X[y < 0], mu)
    assert (np.linalg.norm(m.coef_) < 1e-4) == meet


def solve_nu_svm(X, s, nu):
    """The nu-SVM with rho free, of Theorem 17(b); None if it is unbounded."""
    n, d = X.shape
    w, b, rho, xi = cp.Variable(d), cp.Variable(), cp.Variable(), cp.Variable(n)
    cons = [cp.multiply(s, X @ w + b) >= rho - xi, xi >= 0]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) - nu * rho + cp.sum(xi) / n), cons)
    prob.solve(solver="CLARABEL")
    if prob.status != "optimal":
        return None
    return np.asarray(w.value), float(rho.value)


@pytest.mark.parametrize(("alpha", "C"), [(0.3, 1.0), (0.3, 50.0), (0.6, 10.0), (0.45, 0.5)])
def test_relation_to_nu_svm_and_soft_margin_svm(alpha, C):
    """Theorem 17(b): w = (C / alpha) w_nu if rho_nu <= alpha / C, else the SVM with C/(alpha n)."""
    X, y = data(n=200, seed=7)
    s = np.where(y > 0, 1.0, -1.0)
    n = len(y)
    m = CVaRSVM(alpha=alpha, C=C).fit(X, y)
    nu = solve_nu_svm(X, s, alpha)
    if nu is not None and nu[1] <= alpha / C:
        assert np.allclose(m.coef_, (C / alpha) * nu[0], atol=1e-4 * max(1.0, C / alpha))
    else:
        assert m.rho_ == pytest.approx(1.0, abs=1e-6)
        ref = SVC(kernel="linear", C=C / (alpha * n), tol=1e-10).fit(X, y)
        assert np.allclose(m.coef_, ref.coef_[0], atol=2e-3)


def test_tiny_alpha_minimises_the_largest_loss():
    """Theorem 17(c): for alpha n <= 1 the tail is the largest hinge loss."""
    X, y = data(n=50, seed=8)
    C = 3.0
    m = CVaRSVM(alpha=1 / 60, C=C).fit(X, y)
    s = np.where(y > 0, 1.0, -1.0)
    w, b = cp.Variable(3), cp.Variable()
    worst = cp.max(cp.pos(1 - cp.multiply(s, X @ w + b)))
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + C * worst))
    prob.solve(solver="CLARABEL")
    assert m.objective_ == pytest.approx(prob.value, rel=1e-6)


def test_a_large_gap_raises_a_convergence_warning(monkeypatch):
    from sklearn.exceptions import ConvergenceWarning

    X, y = data(n=60, seed=9)
    real = CVaRSVM._diagnostics

    def loose(self, X, s):
        cert = real(self, X, s)
        return {**cert, "gap": 1e-2}

    monkeypatch.setattr(CVaRSVM, "_diagnostics", loose)
    with pytest.warns(ConvergenceWarning):
        CVaRSVM(alpha=0.3).fit(X, y)
