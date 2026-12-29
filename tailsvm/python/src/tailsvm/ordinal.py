# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Ordinal support vector machines that return a predictive distribution over ordered labels.

`ThresholdSVM` (Frank and Hall 2001) fits one linear SVM for each event y > v_t, with the squared
hinge loss max(0, 1 - a)^2 and an l2 penalty. Over all measurable scores that loss is minimised by
2 P(y > v_t | x) - 1 (Bartlett, Jordan and McAuliffe 2006, Example 3), but the fitted score is
linear, shrunk by the penalty and not confined to [-1, 1], so it is not a probability. Each score
is therefore mapped to a probability by Platt's sigmoid, fitted on decision values of data the
classifier did not see (K-fold cross-fitting). The K - 1 estimates are then sorted into
non-increasing order, which for every convex phi does not increase sum_t phi(G_hat_t - G_t)
(rearrangement; docs/theory.md, Proposition 6), and differenced into a distribution.

`OrdinalSVM` (after Chu and Keerthi 2007) learns one score w . x shared by all thresholds, with a
squared hinge on every threshold, and maps the score to a distribution by a cumulative-logit
model fitted on cross-fitted scores, which is monotone by construction.

Both accept an optional `featurizer` with `fit_transform` and `transform`. When it is given, it is
refitted on the fitting part of every calibration fold, so no calibration label reaches the
features of the model it calibrates.

References:
    Frank and Hall 2001, https://doi.org/10.1007/3-540-44795-4_13
    Bartlett, Jordan and McAuliffe 2006, https://doi.org/10.1198/016214505000000907
    Platt 2000, https://ei.is.mpg.de/publications/974
    Chernozhukov et al. 2009, https://doi.org/10.1093/biomet/asp030
    Chu and Keerthi 2007, https://doi.org/10.1162/neco.2007.19.3.792
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import NotFittedError
from sklearn.svm import LinearSVC
from sklearn.utils import column_or_1d
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .risk import _NOT_REAL, _check_positive, _float_array

_TINY = 1e-300


def rearrange(H: ArrayLike) -> np.ndarray:
    """Sort each row of exceedance probabilities into non-increasing order and clip to [0, 1].
    H must be a 2-d array of finite real values."""
    message = "H must be a 2-d array of finite values"
    H = _float_array(H, message)
    if H.ndim != 2 or not np.all(np.isfinite(H)):
        raise ValueError(message)
    return np.clip(-np.sort(-H, axis=1), 0.0, 1.0)


def exceedance_to_dist(H: ArrayLike) -> np.ndarray:
    """Rows of P(y > v_t), t = 1..K-1, non-increasing, to rows of P(y = v_j), j = 1..K. A 1-d H
    is one row; values outside [0, 1], NaN and increasing steps are refused, since they give no
    distribution (`rearrange` makes any finite rows valid)."""
    message = "H must hold rows of non-increasing probabilities in [0, 1]"
    H = _float_array(H, message)
    if H.ndim not in (1, 2):
        raise ValueError(message)
    H = np.atleast_2d(H)
    if not np.all((H >= 0) & (H <= 1)) or np.any(np.diff(H, axis=1) > 0):  # also rejects NaN
        raise ValueError(message)
    S = np.c_[np.ones(len(H)), H, np.zeros(len(H))]
    return S[:, :-1] - S[:, 1:]


class PlattScaler:
    """p = 1 / (1 + exp(A f + B)), fitted by maximum likelihood on Platt's smoothed targets
    t+ = (N+ + 1) / (N+ + 2) and t- = 1 / (N- + 2)."""

    def fit(self, f: ArrayLike, y: ArrayLike) -> PlattScaler:
        """f: a non-empty 1-d array of finite decision values; y: their labels in {0, 1}."""
        message = "f must be a non-empty 1-d array of finite values"
        f = _float_array(f, message)
        if f.ndim != 1 or len(f) == 0 or not np.all(np.isfinite(f)):
            raise ValueError(message)
        message = "y must be a 1-d array of labels in {0, 1} of the length of f"
        labels = _float_array(y, message)
        if labels.shape != f.shape or not np.all((labels == 0) | (labels == 1)):
            raise ValueError(message)
        y = labels.astype(int)
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

        def nll(ab):
            z = ab[0] * f + ab[1]
            value = np.sum(t * np.logaddexp(0, z) + (1 - t) * np.logaddexp(0, -z))
            g = t - expit(-z)
            return value, np.array([g @ f, g.sum()])

        start = np.array([0.0, np.log((n_neg + 1) / (n_pos + 1))])
        res = minimize(nll, start, jac=True, method="L-BFGS-B")
        self.A_, self.B_ = (float(v) for v in res.x)
        self.converged_ = bool(res.success)
        return self

    def predict(self, f: ArrayLike) -> np.ndarray:
        """The calibrated probability of each decision value in f, an array of real values;
        an infinite value gives 0 or 1, and NaN is refused."""
        if not hasattr(self, "A_"):
            raise NotFittedError("PlattScaler is not fitted; call fit first")
        message = "f must be an array of real values, not NaN"
        f = _float_array(f, message)
        if np.any(np.isnan(f)):
            raise ValueError(message)
        return expit(-(self.A_ * f + self.B_))


def _folds(n: int, k: int, seed: int, groups=None, labels=None) -> np.ndarray:
    """Fold label of each row. With `groups`, every row of a group gets the same fold; otherwise
    the folds are stratified by `labels`, so a label with at least k rows is in every fold."""
    if k < 2:
        raise ValueError("n_folds must be at least 2")
    rng = np.random.default_rng(seed)
    if groups is None:
        fold = np.empty(n, int)
        labels = np.zeros(n, int) if labels is None else np.asarray(labels)
        start = 0
        for value in np.unique(labels):
            rows = rng.permutation(np.flatnonzero(labels == value))
            fold[rows] = (start + np.arange(len(rows))) % k
            start += len(rows)
        return fold
    groups = np.asarray(groups)
    if groups.shape != (n,):
        raise ValueError("groups must have one entry per row")
    names, index = np.unique(groups, return_inverse=True)
    if len(names) < k:
        raise ValueError(f"need at least n_folds = {k} groups, got {len(names)}")
    return (rng.permutation(len(names)) % k)[index]


def _take(X, idx):
    return X[idx] if not isinstance(X, list) else [X[i] for i in np.flatnonzero(idx)]


class _OrdinalBase(ClassifierMixin, BaseEstimator):
    """Shared fitting logic. Labels are ordered by sorting; `classes_` holds them in that order.

    Without a featurizer, X is validated as a finite numeric array (dense or CSR). With one, X
    is passed to the featurizer as given, which may be any sequence the featurizer accepts.
    """

    def _validate_X(self, X, reset: bool):
        if self.featurizer is not None:
            return X
        return validate_data(self, X, accept_sparse="csr", dtype=float, reset=reset)

    def _labels(self, X, y):
        if self.featurizer is None:
            X, y = validate_data(self, X, y, accept_sparse="csr", dtype=float)
        else:
            y = column_or_1d(y)
            if len(y) != len(X):
                raise ValueError("X and y have different numbers of rows")
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError(f"an ordinal model needs 2 classes or more, got {len(classes)} class")
        self.classes_ = classes
        self.levels_ = classes  # the ordered labels, the same as classes_
        return X, np.searchsorted(classes, y)

    def _crossfit(self, X, k, groups):
        """(hold, X_fit, X_hold) per fold, with the featurizer refitted on the fitting part."""
        fold = _folds(len(k), self.n_folds, self.random_state + 1, groups, labels=k)
        for f in range(self.n_folds):
            hold = fold == f
            if self.featurizer is None:
                yield hold, _take(X, ~hold), _take(X, hold)
            else:
                feat = copy.deepcopy(self.featurizer)
                Xf = feat.fit_transform(_take(X, ~hold))
                yield hold, Xf, feat.transform(_take(X, hold))

    def _design(self, X, fit: bool):
        if self.featurizer is None:
            return X
        if fit:
            self.featurizer_ = copy.deepcopy(self.featurizer)
            return self.featurizer_.fit_transform(X)
        return self.featurizer_.transform(X)

    def _check_params(self):
        _check_positive(self.C, "C")  # converted to float64 first, then checked
        try:  # a complex value, a string or a duration is not a number of folds
            real = not isinstance(self.n_folds, (bool, np.bool_, *_NOT_REAL))
            whole = real and int(self.n_folds) == self.n_folds
        except (TypeError, ValueError, OverflowError):
            whole = False
        if not whole or self.n_folds < 2:
            raise ValueError("n_folds must be an integer of at least 2")
        if self.n_folds > np.iinfo(np.int64).max:  # no data set has more rows to split
            raise ValueError("n_folds must be at most the number of rows")

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.featurizer is None
        return tags

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Most probable label of each row (the mode of the predictive distribution)."""
        check_is_fitted(self)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_mean(self, X: ArrayLike) -> np.ndarray:
        """Mean of the predictive distribution, in the units of numeric labels."""
        check_is_fitted(self)
        if not np.issubdtype(self.classes_.dtype, np.number):
            raise TypeError("predict_mean needs numeric labels")
        from .risk import mean

        return mean(self.classes_.astype(float), self.predict_proba(X))

    def predict_cvar(self, X: ArrayLike, alpha: float) -> np.ndarray:
        """Lower-tail CVaR_alpha of the predictive distribution of each row."""
        from .risk import lower_cvar

        check_is_fitted(self)
        if not np.issubdtype(self.classes_.dtype, np.number):
            raise TypeError("predict_cvar needs numeric labels")
        return lower_cvar(self.classes_.astype(float), self.predict_proba(X), alpha)


class ThresholdSVM(_OrdinalBase):
    """Frank-Hall threshold SVM with cross-fitted Platt calibration and rearrangement.

    Parameters
    ----------
    C : float
        Penalty of each threshold's linear SVM (squared hinge loss, l2 penalty).
    n_folds : int
        Folds of the cross-fitting that produces the decision values Platt's sigmoid is fitted on.
    random_state : int
        Seed of the fold assignment.
    featurizer : object or None
        Optional transformer with `fit_transform` and `transform`, refitted on the fitting part
        of every calibration fold.

    Attributes
    ----------
    classes_ : ndarray
        The ordered labels.
    svms_, platt_ : lists
        One fitted LinearSVC and one PlattScaler per threshold.
    convergence_ : dict
        Iterations of every LinearSVC fit and whether every Platt fit converged.
    """

    def __init__(self, C: float = 1.0, n_folds: int = 5, random_state: int = 0, featurizer=None):
        self.C = C
        self.n_folds = n_folds
        self.random_state = random_state
        self.featurizer = featurizer

    def _svm(self):
        C = _check_positive(self.C, "C")
        return LinearSVC(C=C, loss="squared_hinge", dual=False, max_iter=10_000, tol=1e-6)

    def fit(self, X: ArrayLike, y: ArrayLike, groups: ArrayLike | None = None) -> ThresholdSVM:
        """Fit on X and ordinal labels y. With `groups`, rows of one group share a fold."""
        self._check_params()
        X, k = self._labels(X, y)
        n = len(k)
        D = self._design(X, fit=True)
        targets = [(k > t).astype(int) for t in range(len(self.classes_) - 1)]
        oof = np.empty((n, len(targets)))
        iters = []
        for hold, X_fit, X_hold in self._crossfit(X, k, groups):
            for t, yt in enumerate(targets):
                if len(np.unique(yt[~hold])) < 2:
                    raise ValueError(f"threshold {t} has one class in a calibration fold")
                svm = self._svm().fit(X_fit, yt[~hold])
                iters.append(int(np.max(svm.n_iter_)))
                oof[hold, t] = svm.decision_function(X_hold)
        self.platt_ = [PlattScaler().fit(oof[:, t], yt) for t, yt in enumerate(targets)]
        self.svms_ = [self._svm().fit(D, yt) for yt in targets]
        iters += [int(np.max(s.n_iter_)) for s in self.svms_]
        self.convergence_ = {
            "svm_iterations": iters,
            "svm_max_iter": 10_000,
            "platt_converged": all(p.converged_ for p in self.platt_),
        }
        return self

    def threshold_scores(self, X: ArrayLike) -> np.ndarray:
        """Raw decision value of each threshold's SVM, shape (n, K - 1). This is not a
        scikit-learn decision_function, whose columns would correspond to classes."""
        check_is_fitted(self)
        D = self._design(self._validate_X(X, reset=False), fit=False)
        return np.column_stack([s.decision_function(D) for s in self.svms_])

    def exceedance(self, X: ArrayLike) -> np.ndarray:
        """Calibrated P(y > v_t) for each threshold, before rearrangement (may cross)."""
        F = self.threshold_scores(X)
        return np.column_stack([p.predict(F[:, t]) for t, p in enumerate(self.platt_)])

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Predictive distribution over `classes_`, one row per sample."""
        return exceedance_to_dist(rearrange(self.exceedance(X)))


def svor_objective(params, X: Any, k, n_levels, C):
    """0.5 |w|^2 + C sum_i sum_t max(0, 1 - s_it (w . x_i - b_t))^2, s_it = +1 if k_i > t else -1.
    Returns the value and its gradient in (w, b)."""
    d = X.shape[1]
    w, b = params[:d], params[d:]
    f = X @ w
    S = np.where(k[:, None] > np.arange(n_levels - 1)[None, :], 1.0, -1.0)
    h = np.maximum(1.0 - S * (f[:, None] - b[None, :]), 0.0)
    g = -2.0 * C * h * S
    return 0.5 * w @ w + C * np.sum(h**2), np.r_[w + X.T @ g.sum(axis=1), -g.sum(axis=0)]


def cumulative_logit_nll(params, z, k, n_levels):
    """Negative log-likelihood of P(k <= j) = sigmoid(theta_j - beta z) and its gradient.
    params = (beta, theta_1, log steps), so the thresholds stay ordered."""
    beta, a = params[0], params[1:]
    theta = np.cumsum(np.r_[a[0], np.exp(a[1:])])
    eta = beta * z
    up = np.r_[theta, np.inf][k] - eta
    lo = np.r_[-np.inf, theta][k] - eta
    Fu, Fl = expit(up), expit(lo)
    fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
    p = np.maximum(Fu - Fl, _TINY)
    g_eta = (fu - fl) / p
    g_theta = np.zeros(n_levels - 1)
    np.add.at(g_theta, k[k < n_levels - 1], -fu[k < n_levels - 1] / p[k < n_levels - 1])
    np.add.at(g_theta, k[k > 0] - 1, fl[k > 0] / p[k > 0])
    tail = np.cumsum(g_theta[::-1])[::-1]
    return -np.log(p).sum(), np.r_[g_eta @ z, tail * np.r_[1.0, np.exp(a[1:])]]


class OrdinalSVM(_OrdinalBase):
    """One score shared by all thresholds, mapped to a distribution by a cross-fitted
    cumulative-logit calibration.

    Parameters are those of `ThresholdSVM`; C is the penalty of the squared hinge summed over
    thresholds. After `fit`, `w_` is the score's weight vector, `beta_` and `theta_` the
    calibration, and `convergence_` the optimiser's report for the final score fit and the
    calibration.
    """

    def __init__(self, C: float = 0.01, n_folds: int = 5, random_state: int = 0, featurizer=None):
        self.C = C
        self.n_folds = n_folds
        self.random_state = random_state
        self.featurizer = featurizer

    def _score_fit(self, X, k, K):
        x0 = np.r_[np.zeros(X.shape[1]), np.linspace(-1, 1, K - 1)]
        C = _check_positive(self.C, "C")
        res = minimize(svor_objective, x0, args=(X, k, K, C), jac=True, method="L-BFGS-B",
                       options={"maxiter": 5000, "gtol": 1e-6})  # fmt: skip
        if not res.success:
            raise RuntimeError(f"OrdinalSVM did not converge: {res.message}")
        return res.x[: X.shape[1]], res

    def fit(self, X: ArrayLike, y: ArrayLike, groups: ArrayLike | None = None) -> OrdinalSVM:
        """Fit on X and ordinal labels y. With `groups`, rows of one group share a fold."""
        self._check_params()
        X, k = self._labels(X, y)
        K, n = len(self.classes_), len(k)
        D = self._design(X, fit=True)
        oof = np.empty(n)
        for hold, X_fit, X_hold in self._crossfit(X, k, groups):
            oof[hold] = X_hold @ self._score_fit(X_fit, k[~hold], K)[0]
        self.s_mean_, self.s_sd_ = float(oof.mean()), float(oof.std()) or 1.0
        z = (oof - self.s_mean_) / self.s_sd_
        counts = np.bincount(k, minlength=K)
        cum = np.cumsum(counts)[:-1] / n
        theta0 = np.log(cum / (1 - cum))
        x0 = np.r_[0.0, theta0[0], np.log(np.maximum(np.diff(theta0), 1e-6))]
        res = minimize(cumulative_logit_nll, x0, args=(z, k, K), jac=True, method="L-BFGS-B")
        self.beta_ = float(res.x[0])
        self.theta_ = np.cumsum(np.r_[res.x[1], np.exp(res.x[2:])])
        self.w_, final = self._score_fit(D, k, K)
        self.convergence_ = {
            "score_iterations": int(final.nit),
            "score_message": str(final.message),
            "calibration_converged": bool(res.success),
        }
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # one shared score orders the classes along a line, so classes that are not ordered
        # that way, like scikit-learn's test blobs, cannot all be predicted well
        tags.classifier_tags.poor_score = True
        return tags

    def score_values(self, X: ArrayLike) -> np.ndarray:
        """The shared score w . x of each row. This is not a scikit-learn decision_function,
        whose columns would correspond to classes."""
        check_is_fitted(self)
        return self._design(self._validate_X(X, reset=False), fit=False) @ self.w_

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Predictive distribution over `classes_`, one row per sample."""
        z = (self.score_values(X) - self.s_mean_) / self.s_sd_
        cdf = expit(self.theta_[None, :] - (self.beta_ * z)[:, None])
        cdf = np.c_[np.zeros(len(z)), cdf, np.ones(len(z))]
        return np.diff(cdf, axis=1)
