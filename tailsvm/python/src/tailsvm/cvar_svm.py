# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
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

Two checks of a fit are kept apart. `diagnostics_` holds the solver's duality gap and the residual
of every optimality condition, computed in floating point: they describe the solve and prove
nothing. `certify(X, y)` recomputes, in exact rational arithmetic on the float data and the
returned weights, an upper bound J(w, b) on the optimum and a lower bound D(lambda) at a dual
point made exactly feasible, so that J(w, b) - min J <= J(w, b) - D(lambda) holds as a theorem,
and from the strong convexity of the objective in w, |w - w*| <= sqrt(2 (J(w, b) - D(lambda)))
(docs/theory.md, Proposition 21). Neither the intercept nor the margin parameter is bounded:
they need not be unique.

Requires the optional dependency cvxpy, installed with the extra cvar of the package.

References:
    Rockafellar and Uryasev 2000, https://doi.org/10.21314/JOR.2000.038
    Schölkopf et al. 2000, https://doi.org/10.1162/089976600300015565
    Takeda and Sugiyama 2008, https://doi.org/10.1145/1390156.1390289
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data

from .risk import _check_alpha, _check_positive, _dyadic, _float_array, _real_scalar, _scale


@dataclass(frozen=True)
class ExactCertificate:
    """Bounds on a CVaR-SVM fit, proved in exact rational arithmetic (Proposition 21).

    upper            J(w, b) at the given weights, exactly: an upper bound on min J
    lower            D(lambda) at the repaired multipliers, exactly: a lower bound on min J
    gap              upper - lower, an upper bound on J(w, b) - min J
    weight_radius    a float at least sqrt(2 * gap), an upper bound on |w - w*|
    repaired         the exactly feasible multipliers that give `lower`
    """

    upper: Fraction
    lower: Fraction
    gap: Fraction
    weight_radius: float
    repaired: tuple[Fraction, ...] = field(repr=False)

    def certifies(self, tol: float) -> bool:
        """Whether the proved gap is at most tol * max(1, |J(w, b)|)."""
        return self.gap <= Fraction(tol) * max(Fraction(1), abs(self.upper))


def _sqrt_up(x: Fraction) -> float:
    """The smallest float r >= 0 with r * r >= x in exact arithmetic, for a rational x >= 0, or
    inf when no finite float qualifies: the square root rounded upwards.

    x is first scaled by a power of 4 into [1/4, 16), whose float conversion and square root
    cannot overflow or underflow, and the root is scaled back by the power of 2. The estimate
    is within a few ulps of the root, and exact comparisons of r * r with x step it to the
    smallest float that qualifies, so the result never depends on the size of x."""
    if x < 0:
        raise ValueError("x must be non-negative")
    if x == 0:
        return 0.0
    e = (x.numerator.bit_length() - x.denominator.bit_length()) // 2
    y = x / Fraction(4) ** e  # exact for either sign of e
    try:
        r = math.ldexp(math.sqrt(float(y)), e)
    except OverflowError:
        return math.inf
    while math.isfinite(r) and Fraction(r) * Fraction(r) < x:
        r = math.nextafter(r, math.inf)
    if not math.isfinite(r):
        return math.inf
    while r > 0:
        below = math.nextafter(r, 0.0)
        if Fraction(below) * Fraction(below) < x:
            break
        r = below
    return r


def _upper_cvar_exact(losses: list[Fraction], alpha: Fraction) -> Fraction:
    v = sorted(losses, reverse=True)
    mass = alpha * len(v)
    full = math.floor(mass)
    total = sum(v[:full], Fraction(0))
    if full < len(v):
        total += (mass - full) * v[full]
    return total / mass


def certify_exact(X: ArrayLike, s: ArrayLike, coef: ArrayLike, intercept: float,
                  dual_coef: ArrayLike, alpha: float, C: float,
                  fit_intercept: bool = True) -> ExactCertificate:  # fmt: skip
    """Exact bounds for weights (coef, intercept) of the CVaR-SVM with labels s in {-1, +1},
    from any multipliers: they are clipped to [0, C/(alpha n)], the larger class is scaled down
    to balance the classes (when there is an intercept), and all are scaled so that their sum is
    at most C. Every input is converted to float64 first and checked after the conversion, so
    the bounds are for the objective with the float64 values of the data and of alpha and C,
    each read at its exact rational value. Non-finite inputs raise.
    """
    message = "a certificate needs finite data, weights and multipliers"
    X = _float_array(X, message)
    s = _float_array(s, "labels must be +-1, alpha in (0, 1] and C > 0")
    w_f = _float_array(coef, message).ravel()
    lam_f = _float_array(dual_coef, message).ravel()
    intercept = _real_scalar(intercept, message)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("a certificate needs at least one training point")
    n, d = X.shape
    if s.shape != (n,) or lam_f.shape != (n,) or w_f.shape != (d,):
        raise ValueError("X, s, coef and dual_coef have inconsistent shapes")
    if not all(np.all(np.isfinite(a)) for a in (X, w_f, lam_f, np.array([intercept]))):
        raise ValueError("a certificate needs finite data, weights and multipliers")
    try:
        alpha = _check_alpha(alpha)  # converted first, so an alpha that rounds to 0 is refused
    except ValueError:
        alpha = math.nan
    try:
        C = _check_positive(C, "C")  # converted first, so a C that rounds to 0 is refused
    except ValueError:
        C = math.nan
    if not np.all((s == 1) | (s == -1)) or not 0 < alpha <= 1 or not C > 0:
        raise ValueError("labels must be +-1, alpha in (0, 1] and C > 0")
    Xq = [[Fraction(v) for v in row] for row in X.tolist()]
    sq = [int(v) for v in s.tolist()]
    wq = [Fraction(v) for v in w_f.tolist()]
    bq = Fraction(float(intercept)) if fit_intercept else Fraction(0)
    a, Cq = Fraction(float(alpha)), Fraction(float(C))
    # the primal value at (w, b)
    hinge = [max(Fraction(0), 1 - si * (sum(x * w for x, w in zip(row, wq, strict=True)) + bq))
             for row, si in zip(Xq, sq, strict=True)]  # fmt: skip
    upper: Fraction = sum((w * w for w in wq), Fraction(0)) / 2 + Cq * _upper_cvar_exact(hinge, a)
    # an exactly feasible dual point
    cap = Cq / (a * n)
    rep = [min(max(Fraction(v), Fraction(0)), cap) for v in lam_f.tolist()]
    if fit_intercept:
        pos = sum((r for r, si in zip(rep, sq, strict=True) if si > 0), Fraction(0))
        neg = sum((r for r, si in zip(rep, sq, strict=True) if si < 0), Fraction(0))
        if pos > neg:
            rep = [r * neg / pos if si > 0 else r for r, si in zip(rep, sq, strict=True)]
        elif neg > pos:
            rep = [r * pos / neg if si < 0 else r for r, si in zip(rep, sq, strict=True)]
    total = sum(rep, Fraction(0))
    if total > Cq:
        rep = [r * Cq / total for r in rep]
    v = [sum((r * si * row[j] for r, si, row in zip(rep, sq, Xq, strict=True)), Fraction(0))
         for j in range(d)]  # fmt: skip
    lower: Fraction = sum(rep, Fraction(0)) - sum((x * x for x in v), Fraction(0)) / 2
    gap = upper - lower
    return ExactCertificate(upper, lower, gap, _sqrt_up(2 * gap), tuple(rep))


def upper_cvar(losses: ArrayLike, alpha: float) -> float:
    """Mean of the largest alpha-fraction of the losses, with a fractional weight at the cut,
    correctly rounded.

    The losses must be a non-empty 1-d array of finite values, of any sign. With m = alpha n
    and f the integer part of m, the value is (sum of the f largest + (m - f) times the next one)
    / m. It is a weighted mean of the losses, so it lies between the smallest and the largest;
    every loss is a multiple of a common power of two, so the sum is formed exactly in integers,
    and the one rounding is the final division. The result is therefore the float nearest the
    exact value: it neither overflows nor loses the terms that cancel."""
    a = _check_alpha(alpha)
    v = _float_array(losses, "losses must be a non-empty 1-d array of finite values")
    if v.ndim != 1 or len(v) == 0 or not np.all(np.isfinite(v)):
        raise ValueError("losses must be a non-empty 1-d array of finite values")
    v = np.sort(v)[::-1]
    n = len(v)
    num, den = a.as_integer_ratio()
    mass = Fraction(num * n, den)  # alpha n, exactly
    full = min(math.floor(mass), n)
    E = _scale(v[: full + 1])
    total = sum(_dyadic(x, E) for x in v[:full].tolist())
    if full < n:
        total += (mass - full) * _dyadic(float(v[full]), E)
    return float(Fraction(total) / (mass * (1 << E)))  # correctly rounded, within the losses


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
    diagnostics_        dict, in floating point: the primal value, a dual value at a repair of
                        the multipliers, their gap and the residual of every optimality condition
                        of Theorem 14. Solver diagnostics, not a proof; see `certify`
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

        alpha = _check_alpha(self.alpha)  # converted to float64 first, then checked
        C = _check_positive(self.C, "C")
        tol = _real_scalar(self.tol, "tol must be non-negative")
        if not tol >= 0:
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
        cost = 0.5 * cp.sum_squares(w) + C * (1 - rho) + C / (alpha * n) * cp.sum(xi)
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
        self.cvar_ = upper_cvar(self.hinge_losses(X, y), alpha)
        self.objective_ = 0.5 * float(self.coef_ @ self.coef_) + C * self.cvar_
        self.diagnostics_ = self._diagnostics(X, s)
        relative = self.diagnostics_["gap"] / max(1.0, abs(self.objective_))
        if relative > tol:
            message = (f"CVaRSVM: relative duality gap {relative:.2e} exceeds tol = {tol:.0e} "
                       f"(solver status {problem.status})")  # fmt: skip
            warnings.warn(message, ConvergenceWarning, stacklevel=2)
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def certify(self, X: ArrayLike, y: ArrayLike) -> ExactCertificate:
        """Exact bounds for the fitted weights on the training data (X, y): see `certify_exact`
        and docs/theory.md, Proposition 21. The cost is O(n d) rational operations."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=float, reset=False)
        s = self._signs(y, len(X))
        return certify_exact(X, s, self.coef_, self.intercept_, self.dual_coef_, self.alpha,
                             self.C, self.fit_intercept)  # fmt: skip

    def _diagnostics(self, X, s) -> dict:
        n = len(s)
        C = _check_positive(self.C, "C")
        cap = C / (_check_alpha(self.alpha) * n)
        lam = self.dual_coef_
        # a dual-feasible repair of the multipliers (Remark 18)
        rep = np.clip(lam, 0.0, cap)
        if self.fit_intercept:
            pos, neg = rep[s > 0].sum(), rep[s < 0].sum()
            if pos > neg:
                rep[s > 0] *= neg / pos
            elif neg > pos:
                rep[s < 0] *= pos / neg
        if rep.sum() > C:
            rep *= C / rep.sum()
        v = (rep * s) @ X
        dual = float(rep.sum() - 0.5 * v @ v)
        f = s * self.decision_function(X)
        xi = np.maximum(self.rho_ - f, 0.0)
        residuals = {
            "stationarity_w": float(np.max(np.abs(self.coef_ - (lam * s) @ X), initial=0.0)),
            "stationarity_b": float(abs(lam @ s)) if self.fit_intercept else 0.0,
            "dual_box": float(max(0.0, -lam.min(), (lam - cap).max())),
            "dual_sum": float(max(0.0, lam.sum() - C)),
            "complementarity_margin": float(np.max(np.abs(lam * (f - self.rho_ + xi)))),
            "complementarity_slack": float(np.max(np.abs((cap - lam) * xi))),
            "complementarity_rho": float(abs((C - lam.sum()) * (1.0 - self.rho_))),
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
        """Hinge losses max(0, 1 - s f(x)) of the rows of X with labels y, s = +1 for
        classes_[1] and -1 for classes_[0]. Raises ValueError for a label outside classes_ or a
        length that differs from the number of rows."""
        f = self.decision_function(X)
        return np.maximum(0.0, 1.0 - self._signs(y, len(f)) * f)

    def _signs(self, y: ArrayLike, n: int) -> np.ndarray:
        check_is_fitted(self)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != n:
            raise ValueError(f"y must be a 1-d array with one label per row ({n}), got shape "
                             f"{y.shape}")  # fmt: skip
        known = np.isin(y, self.classes_)
        if not known.all():
            raise ValueError(f"y has labels outside classes_ {list(self.classes_)}: "
                             f"{list(np.unique(y[~known])[:5])}")  # fmt: skip
        return np.where(y == self.classes_[1], 1.0, -1.0)
