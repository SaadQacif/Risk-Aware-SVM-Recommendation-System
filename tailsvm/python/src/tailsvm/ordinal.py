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

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.svm import LinearSVC

_TINY = 1e-300


def rearrange(H) -> np.ndarray:
    """Sort each row of exceedance probabilities into non-increasing order and clip to [0, 1]."""
    return np.clip(-np.sort(-np.asarray(H, dtype=float), axis=1), 0.0, 1.0)


def exceedance_to_dist(H) -> np.ndarray:
    """Rows of P(y > v_t), t = 1..K-1, non-increasing, to rows of P(y = v_j), j = 1..K."""
    H = np.atleast_2d(np.asarray(H, dtype=float))
    S = np.c_[np.ones(len(H)), H, np.zeros(len(H))]
    return S[:, :-1] - S[:, 1:]


class PlattScaler:
    """p = 1 / (1 + exp(A f + B)), fitted by maximum likelihood on Platt's smoothed targets
    t+ = (N+ + 1) / (N+ + 2) and t- = 1 / (N- + 2)."""

    def fit(self, f, y) -> PlattScaler:
        f, y = np.asarray(f, float), np.asarray(y, int)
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
        return self

    def predict(self, f) -> np.ndarray:
        return expit(-(self.A_ * np.asarray(f, float) + self.B_))


def _folds(n: int, k: int, seed: int) -> np.ndarray:
    if k < 2:
        raise ValueError("n_folds must be at least 2")
    return np.random.default_rng(seed).permutation(n) % k


def _take(X, idx):
    return X[idx] if not isinstance(X, list) else [X[i] for i in np.flatnonzero(idx)]


class _Base:
    def __init__(self, C, n_folds, seed, featurizer):
        self.C, self.n_folds, self.seed, self.featurizer = C, n_folds, seed, featurizer

    def _labels(self, y):
        y = np.asarray(y)
        self.levels_ = np.unique(y)
        if len(self.levels_) < 2:
            raise ValueError("need at least two distinct labels")
        return np.searchsorted(self.levels_, y)

    def _crossfit(self, X, n):
        """(hold, X_fit, X_hold) per fold, with the featurizer refitted on the fitting part."""
        fold = _folds(n, self.n_folds, self.seed + 1)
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

    def predict(self, X) -> np.ndarray:
        """Mean of the predictive distribution, in the units of the labels."""
        return self.predict_proba(X) @ self.levels_.astype(float)


class ThresholdSVM(_Base):
    """Frank-Hall threshold SVM with cross-fitted Platt calibration and rearrangement."""

    def __init__(self, C: float = 1.0, n_folds: int = 5, seed: int = 0, featurizer=None):
        super().__init__(C, n_folds, seed, featurizer)

    def _svm(self):
        return LinearSVC(C=self.C, loss="squared_hinge", dual=False, max_iter=10_000, tol=1e-6)

    def fit(self, X, y) -> ThresholdSVM:
        k = self._labels(y)
        n = len(k)
        D = self._design(X, fit=True)
        targets = [(k > t).astype(int) for t in range(len(self.levels_) - 1)]
        oof = np.empty((n, len(targets)))
        for hold, X_fit, X_hold in self._crossfit(X, n):
            for t, yt in enumerate(targets):
                if len(np.unique(yt[~hold])) < 2:
                    raise ValueError(f"threshold {t} has one class in a calibration fold")
                oof[hold, t] = self._svm().fit(X_fit, yt[~hold]).decision_function(X_hold)
        self.platt_ = [PlattScaler().fit(oof[:, t], yt) for t, yt in enumerate(targets)]
        self.svms_ = [self._svm().fit(D, yt) for yt in targets]
        return self

    def exceedance(self, X) -> np.ndarray:
        """Calibrated P(y > v_t) for each threshold, before rearrangement (may cross)."""
        D = self._design(X, fit=False)
        pairs = zip(self.svms_, self.platt_, strict=True)
        return np.column_stack([p.predict(s.decision_function(D)) for s, p in pairs])

    def predict_proba(self, X) -> np.ndarray:
        """Predictive distribution over `levels_`, one row per sample."""
        return exceedance_to_dist(rearrange(self.exceedance(X)))


def svor_objective(params, X, k, n_levels, C):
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


class OrdinalSVM(_Base):
    """One score shared by all thresholds, mapped to a distribution by a cross-fitted
    cumulative-logit calibration."""

    def __init__(self, C: float = 0.01, n_folds: int = 5, seed: int = 0, featurizer=None):
        super().__init__(C, n_folds, seed, featurizer)

    def _score_fit(self, X, k, K):
        x0 = np.r_[np.zeros(X.shape[1]), np.linspace(-1, 1, K - 1)]
        res = minimize(svor_objective, x0, args=(X, k, K, self.C), jac=True,
                       method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-6})  # fmt: skip
        if not res.success:
            raise RuntimeError(f"OrdinalSVM did not converge: {res.message}")
        return res.x[: X.shape[1]]

    def fit(self, X, y) -> OrdinalSVM:
        k = self._labels(y)
        K, n = len(self.levels_), len(k)
        D = self._design(X, fit=True)
        oof = np.empty(n)
        for hold, X_fit, X_hold in self._crossfit(X, n):
            oof[hold] = X_hold @ self._score_fit(X_fit, k[~hold], K)
        self.s_mean_, self.s_sd_ = float(oof.mean()), float(oof.std()) or 1.0
        z = (oof - self.s_mean_) / self.s_sd_
        cum = np.cumsum(np.bincount(k, minlength=K))[:-1] / n
        theta0 = np.log(cum / (1 - cum))
        x0 = np.r_[0.0, theta0[0], np.log(np.maximum(np.diff(theta0), 1e-6))]
        res = minimize(cumulative_logit_nll, x0, args=(z, k, K), jac=True, method="L-BFGS-B")
        self.beta_ = float(res.x[0])
        self.theta_ = np.cumsum(np.r_[res.x[1], np.exp(res.x[2:])])
        self.w_ = self._score_fit(D, k, K)
        return self

    def score(self, X) -> np.ndarray:
        return self._design(X, fit=False) @ self.w_

    def predict_proba(self, X) -> np.ndarray:
        z = (self.score(X) - self.s_mean_) / self.s_sd_
        cdf = expit(self.theta_[None, :] - (self.beta_ * z)[:, None])
        cdf = np.c_[np.zeros(len(z)), cdf, np.ones(len(z))]
        return np.diff(cdf, axis=1)
