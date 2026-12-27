"""A linear SVM that minimises the conditional value at risk of its hinge losses.

For labels y_i in {-1, +1}, hinge losses l_i(w, b) = max(0, 1 - y_i (w . x_i + b)) and a level
alpha in (0, 1], the estimator solves

    min_{w, b}  (1/2) |w|^2 + C * CVaR^up_alpha(l_1, ..., l_n),

where CVaR^up_alpha is the mean of the largest alpha-fraction of the losses (the upper tail,
since a loss is bad when large). By the Rockafellar-Uryasev form,

    CVaR^up_alpha(l) = min_c { c + (1 / (alpha n)) sum_i (l_i - c)^+ },

so the problem is a convex program in (w, b, c), solved here with cvxpy. At alpha = 1 it is the
ordinary soft-margin SVM with penalty C/n on the summed hinge loss. For alpha < 1 any c < 0 can
be raised to 0 without increasing the objective, so c >= 0, and since the losses are
non-negative, (l_i - c)^+ = (1 - c - y_i f_i)^+. Writing rho = 1 - c, the problem is

    min (1/2)|w|^2 + C * ( -rho + (1/(alpha n)) sum_i (rho - y_i f_i)^+ ) + C,  rho <= 1,

a nu-SVM with nu = alpha whose margin parameter is capped at 1. Three regimes follow. If the
fitted c lies in (0, 1), the cap does not bind and the solution is the nu-SVM solution (nu =
alpha) rescaled; if c = 0, the cap binds and the problem is the soft-margin SVM with penalty
C/(alpha n); if alpha is small compared with the share of points that a linear rule gets wrong,
the minimiser can be w = 0 (all three appear in the tests). `var_` is the fitted c and `cvar_`
the CVaR of the hinge losses at the solution.

Requires the optional dependency cvxpy: pip install "tailsvm[cvar]".

References:
    Rockafellar and Uryasev 2000, https://doi.org/10.21314/JOR.2000.038
    Schölkopf et al. 2000, https://doi.org/10.1162/089976600300015565
    Takeda and Sugiyama 2008, https://doi.org/10.1145/1390156.1390289
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data


def upper_cvar(losses: ArrayLike, alpha: float) -> float:
    """Mean of the largest alpha-fraction of the losses, with a fractional weight at the cut."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    v = np.sort(np.asarray(losses, float))[::-1]
    n = len(v)
    mass = alpha * n
    full = int(np.floor(mass))
    total = v[:full].sum() + (mass - full) * (v[full] if full < n else 0.0)
    return float(total / mass)


class CVaRSVM(ClassifierMixin, BaseEstimator):
    """CVaR-SVM: min (1/2)|w|^2 + C * CVaR^up_alpha(hinge losses), docs/theory.md, Section 10.

    The fit solves the quadratic program (P) of Lemma 13 and reads the multipliers of its margin
    constraints as a solution of the dual (D) of Theorem 14. After `fit`:

    coef_, intercept_   the weight vector and the intercept
    rho_, var_          the margin parameter rho and the threshold c = 1 - rho
    dual_coef_          the multipliers lambda_i >= 0, one per training point
    objective_          J(w, b), evaluated exactly from the hinge losses
    cvar_               CVaR^up_alpha of the hinge losses at the solution
    tol                 the fit warns (ConvergenceWarning) when gap / max(1, |J|) exceeds it
    certificate_        dict with the primal value, a dual value at a dual-feasible repair of the
                        multipliers, their gap (an upper bound on J(w, b) - min J, Remark 18) and
                        the residual of every optimality condition of Theorem 14
    """

    def __init__(self, alpha: float = 0.1, C: float = 1.0, fit_intercept: bool = True,
                 solver: str | None = "CLARABEL", tol: float = 1e-6):  # fmt: skip
        self.alpha = alpha
        self.C = C
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.tol = tol

    def fit(self, X: ArrayLike, y: ArrayLike) -> CVaRSVM:
        import cvxpy as cp

        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if not self.C > 0:
            raise ValueError("C must be positive")
        if not self.tol >= 0:
            raise ValueError("tol must be non-negative")
        X, y = validate_data(self, X, y, dtype=float)
        check_classification_targets(y)
        if type_of_target(y, input_name="y", raise_unknown=True) != "binary":
            raise ValueError("Only binary classification is supported. CVaRSVM needs 2 classes.")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("CVaRSVM needs 2 classes, got 1 class")
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        n, d = X.shape
        w, rho, xi = cp.Variable(d), cp.Variable(), cp.Variable(n)
        b = cp.Variable() if self.fit_intercept else 0.0
        margin = cp.multiply(s, X @ w + b)
        constraints = [margin >= rho - xi, xi >= 0, rho <= 1]
        cost = 0.5 * cp.sum_squares(w) + self.C * (1 - rho) + self.C / (self.alpha * n) * cp.sum(xi)
        problem = cp.Problem(cp.Minimize(cost), constraints)
        problem.solve(solver=self.solver)
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"solver status {problem.status}")
        self.solver_status_ = problem.status
        self.coef_ = np.asarray(w.value, float)
        self.intercept_ = float(np.asarray(b.value, float)) if isinstance(b, cp.Variable) else 0.0
        self.rho_ = min(float(np.asarray(rho.value, float)), 1.0)
        self.var_ = 1.0 - self.rho_
        self.dual_coef_ = np.maximum(np.asarray(constraints[0].dual_value, float), 0.0)
        self.cvar_ = upper_cvar(self.hinge_losses(X, y), self.alpha)
        self.objective_ = 0.5 * float(self.coef_ @ self.coef_) + self.C * self.cvar_
        self.certificate_ = self._certificate(X, s)
        relative = self.certificate_["gap"] / max(1.0, abs(self.objective_))
        if relative > self.tol:
            message = (f"CVaRSVM: relative duality gap {relative:.2e} exceeds tol = {self.tol:.0e} "
                       f"(solver status {problem.status})")  # fmt: skip
            warnings.warn(message, ConvergenceWarning, stacklevel=2)
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def _certificate(self, X, s) -> dict:
        n = len(s)
        cap = self.C / (self.alpha * n)
        lam = self.dual_coef_
        # a dual-feasible repair of the multipliers (Remark 18)
        rep = np.clip(lam, 0.0, cap)
        if self.fit_intercept:
            pos, neg = rep[s > 0].sum(), rep[s < 0].sum()
            if pos > neg:
                rep[s > 0] *= neg / pos
            elif neg > pos:
                rep[s < 0] *= pos / neg
        if rep.sum() > self.C:
            rep *= self.C / rep.sum()
        v = (rep * s) @ X
        dual = float(rep.sum() - 0.5 * v @ v)
        f = s * self.decision_function(X)
        xi = np.maximum(self.rho_ - f, 0.0)
        residuals = {
            "stationarity_w": float(np.max(np.abs(self.coef_ - (lam * s) @ X), initial=0.0)),
            "stationarity_b": float(abs(lam @ s)) if self.fit_intercept else 0.0,
            "dual_box": float(max(0.0, -lam.min(), (lam - cap).max())),
            "dual_sum": float(max(0.0, lam.sum() - self.C)),
            "complementarity_margin": float(np.max(np.abs(lam * (f - self.rho_ + xi)))),
            "complementarity_slack": float(np.max(np.abs((cap - lam) * xi))),
            "complementarity_rho": float(abs((self.C - lam.sum()) * (1.0 - self.rho_))),
        }
        return {
            "primal": self.objective_,
            "dual": dual,
            "gap": self.objective_ - dual,
            "residuals": residuals,
        }

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self)
        X = validate_data(self, X, dtype=float, reset=False)
        return X @ self.coef_ + self.intercept_

    def predict(self, X: ArrayLike) -> np.ndarray:
        return np.where(self.decision_function(X) > 0, self.classes_[1], self.classes_[0])

    def hinge_losses(self, X: ArrayLike, y: ArrayLike) -> np.ndarray:
        s = np.where(np.asarray(y) == self.classes_[1], 1.0, -1.0)
        return np.maximum(0.0, 1.0 - s * self.decision_function(X))
