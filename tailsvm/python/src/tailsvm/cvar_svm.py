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

import numpy as np


def upper_cvar(losses, alpha: float) -> float:
    """Mean of the largest alpha-fraction of the losses, with a fractional weight at the cut."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    v = np.sort(np.asarray(losses, float))[::-1]
    n = len(v)
    mass = alpha * n
    full = int(np.floor(mass))
    total = v[:full].sum() + (mass - full) * (v[full] if full < n else 0.0)
    return float(total / mass)


class CVaRSVM:
    def __init__(self, alpha: float = 0.1, C: float = 1.0, fit_intercept: bool = True,
                 solver: str | None = "CLARABEL"):  # fmt: skip
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if C <= 0:
            raise ValueError("C must be positive")
        self.alpha, self.C, self.fit_intercept, self.solver = alpha, C, fit_intercept, solver

    def fit(self, X, y) -> CVaRSVM:
        import cvxpy as cp

        X = np.asarray(X, float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("CVaRSVM is a binary classifier")
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        n, d = X.shape
        w, c = cp.Variable(d), cp.Variable()
        b = cp.Variable() if self.fit_intercept else 0.0
        hinge = cp.pos(1 - cp.multiply(s, X @ w + b))
        tail = c + cp.sum(cp.pos(hinge - c)) / (self.alpha * n)
        problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + self.C * tail))
        problem.solve(solver=self.solver)
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"solver status {problem.status}")
        self.coef_ = np.asarray(w.value, float)
        self.intercept_ = float(b.value) if self.fit_intercept else 0.0
        self.var_ = float(c.value)
        self.objective_ = float(problem.value)
        self.cvar_ = upper_cvar(self.hinge_losses(X, y), self.alpha)
        return self

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict(self, X) -> np.ndarray:
        return np.where(self.decision_function(X) > 0, self.classes_[1], self.classes_[0])

    def hinge_losses(self, X, y) -> np.ndarray:
        s = np.where(np.asarray(y) == self.classes_[1], 1.0, -1.0)
        return np.maximum(0.0, 1.0 - s * self.decision_function(X))
