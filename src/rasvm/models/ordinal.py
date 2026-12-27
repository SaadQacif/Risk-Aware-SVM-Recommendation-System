"""Cumulative-logit ordinal regression (McCullagh 1980) on fold-safe features.

P(r <= v_j | x) = sigmoid(theta_j - x . w),  j = 1..K-1, theta_1 < ... < theta_{K-1}.

Thresholds are parametrised as theta_1 = a_1, theta_j = theta_{j-1} + exp(a_j), so they stay
ordered. The fit minimises the negative log-likelihood plus (l2/2)|w|^2 with L-BFGS and an
analytic gradient (checked against finite differences in the tests).

Features per (user, item): shrunk user and item means and variances and log counts from
`RatingStats`, optionally followed by item side features such as genre flags. For the training
rows these are computed out of fold (K-fold within the training data), so a row's own rating
never enters its own features; otherwise the model would learn to over-trust the means. At
prediction time the statistics come from all training ratings.

References:
    McCullagh 1980, https://doi.org/10.1111/j.2517-6161.1980.tb01109.x
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from ..features import RatingStats

_TINY = 1e-300  # floor for category probabilities inside the log; never reached on real fits


def _stats_block(stats: RatingStats, users, items) -> np.ndarray:
    f = stats.transform(users, items)
    return np.c_[
        f.user_mean, f.user_var, np.log1p(f.user_n), f.item_mean, f.item_var, np.log1p(f.item_n)
    ]


def nll_and_grad(params, X, y, n_levels, l2):
    """Negative log-likelihood + (l2/2)|w|^2 and its gradient. y holds category indices 0..K-1."""
    d = X.shape[1]
    w, a = params[:d], params[d:]
    steps = np.r_[a[0], np.exp(a[1:])]
    theta = np.cumsum(steps)  # K-1 ordered thresholds
    eta = X @ w
    up = np.r_[theta, np.inf][y] - eta
    lo = np.r_[-np.inf, theta][y] - eta
    Fu, Fl = expit(up), expit(lo)
    fu, fl = Fu * (1 - Fu), Fl * (1 - Fl)
    p = np.maximum(Fu - Fl, _TINY)
    value = -np.log(p).sum() + 0.5 * l2 * w @ w
    g_eta = (fu - fl) / p
    grad_w = X.T @ g_eta + l2 * w
    g_theta = np.zeros(n_levels - 1)
    has_up = y < n_levels - 1
    has_lo = y > 0
    np.add.at(g_theta, y[has_up], -fu[has_up] / p[has_up])
    np.add.at(g_theta, y[has_lo] - 1, fl[has_lo] / p[has_lo])
    tail = np.cumsum(g_theta[::-1])[::-1]  # sum_{j >= m} g_theta_j
    grad_a = tail * np.r_[1.0, np.exp(a[1:])]
    return value, np.r_[grad_w, grad_a]


class OrdinalLogit:
    def __init__(self, l2: float = 1.0, prior: float = 5.0, n_folds: int = 5, seed: int = 0):
        self.l2, self.prior, self.n_folds, self.seed = l2, prior, n_folds, seed

    def _side(self, items) -> np.ndarray:
        if self.item_features_ is None:
            return np.zeros((len(items), 0))
        F = self.item_features_.reindex(np.asarray(items)).fillna(0.0)
        return F.to_numpy(dtype=float)

    def oof_features(self, train: pd.DataFrame) -> np.ndarray:
        """Training-row features, each computed without the fold that holds the row."""
        n = len(train)
        fold = np.random.default_rng(self.seed).permutation(n) % self.n_folds
        out = np.empty((n, 6))
        for f in range(self.n_folds):
            hold = fold == f
            st = RatingStats(self.prior).fit(train[~hold])
            out[hold] = _stats_block(
                st, train["user"].to_numpy()[hold], train["item"].to_numpy()[hold]
            )
        return out

    def fit(self, train: pd.DataFrame, item_features: pd.DataFrame | None = None) -> OrdinalLogit:
        self.item_features_ = item_features
        self.levels_ = np.sort(train["rating"].unique()).astype(float)
        K = len(self.levels_)
        if K < 2:
            raise ValueError("need at least two rating levels")
        y = np.searchsorted(self.levels_, train["rating"].to_numpy(dtype=float))
        X = np.c_[self.oof_features(train), self._side(train["item"])]
        self.x_mean_, self.x_sd_ = X.mean(axis=0), X.std(axis=0)
        self.x_sd_[self.x_sd_ == 0] = 1.0
        Xs = (X - self.x_mean_) / self.x_sd_
        cum = np.cumsum(np.bincount(y, minlength=K))[:-1] / len(y)
        theta0 = np.log(cum / (1 - cum))  # thresholds of the no-feature model
        a0 = np.r_[theta0[0], np.log(np.maximum(np.diff(theta0), 1e-6))]
        x0 = np.r_[np.zeros(X.shape[1]), a0]
        res = minimize(
            nll_and_grad, x0, args=(Xs, y, K, self.l2), jac=True, method="L-BFGS-B",
            options={"maxiter": 2000, "gtol": 1e-8},
        )  # fmt: skip
        if not res.success:
            raise RuntimeError(f"ordinal fit did not converge: {res.message}")
        d = X.shape[1]
        self.w_ = res.x[:d]
        self.theta_ = np.cumsum(np.r_[res.x[d], np.exp(res.x[d + 1 :])])
        self.result_ = res
        self.stats_ = RatingStats(self.prior).fit(train)
        return self

    def predict_dist(self, users, items):
        X = np.c_[_stats_block(self.stats_, users, items), self._side(items)]
        eta = ((X - self.x_mean_) / self.x_sd_) @ self.w_
        cdf = expit(self.theta_[None, :] - eta[:, None])
        cdf = np.c_[np.zeros(len(eta)), cdf, np.ones(len(eta))]
        return self.levels_, np.diff(cdf, axis=1)

    def predict(self, users, items) -> np.ndarray:
        levels, P = self.predict_dist(users, items)
        return P @ levels
