"""Non-personalised and bias-only baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import RatingStats


class Popularity:
    """Score = number of training ratings of the item. A ranking score, not a rating."""

    def fit(self, train: pd.DataFrame) -> Popularity:
        self.counts_ = train.groupby("item").size()
        return self

    def predict(self, users, items) -> np.ndarray:
        return self.counts_.reindex(np.asarray(items), fill_value=0).to_numpy(dtype=float)


class ItemMean:
    """Item mean shrunk towards the global mean with `prior` pseudo-ratings."""

    def __init__(self, prior: float = 5.0):
        self.prior = prior

    def fit(self, train: pd.DataFrame) -> ItemMean:
        self.stats_ = RatingStats(self.prior).fit(train)
        return self

    def predict(self, users, items) -> np.ndarray:
        items = np.asarray(items)
        return self.stats_.transform(np.zeros_like(items), items)["item_mean"].to_numpy()


class Biases:
    """r_ui ~ mu + b_u + b_i, fitted by exact alternating ridge minimisation of

        sum_(u,i) (r_ui - mu - b_u - b_i)^2 + lam_u * sum_u b_u^2 + lam_i * sum_i b_i^2

    with mu the training mean. Each half-step is the exact minimiser in its block, so the
    objective never increases; iteration stops when it changes by less than `tol` (relative).
    """

    def __init__(self, lam_u: float = 10.0, lam_i: float = 10.0, max_iter: int = 100, tol=1e-10):
        self.lam_u, self.lam_i, self.max_iter, self.tol = lam_u, lam_i, max_iter, tol

    def objective(self, u, i, r) -> float:
        e = r - self.mu_ - self.bu_[u] - self.bi_[i]
        return float(e @ e + self.lam_u * self.bu_ @ self.bu_ + self.lam_i * self.bi_ @ self.bi_)

    def fit(self, train: pd.DataFrame) -> Biases:
        self.users_ = pd.Index(np.unique(train["user"]))
        self.items_ = pd.Index(np.unique(train["item"]))
        u = self.users_.get_indexer(train["user"])
        i = self.items_.get_indexer(train["item"])
        r = train["rating"].to_numpy(dtype=float)
        self.mu_ = float(r.mean())
        nu, ni = len(self.users_), len(self.items_)
        cu, ci = np.bincount(u, minlength=nu), np.bincount(i, minlength=ni)
        self.bu_, self.bi_ = np.zeros(nu), np.zeros(ni)
        self.history_ = [self.objective(u, i, r)]
        for _ in range(self.max_iter):
            self.bi_ = np.bincount(i, r - self.mu_ - self.bu_[u], ni) / (ci + self.lam_i)
            self.bu_ = np.bincount(u, r - self.mu_ - self.bi_[i], nu) / (cu + self.lam_u)
            self.history_.append(self.objective(u, i, r))
            prev, cur = self.history_[-2], self.history_[-1]
            if prev - cur <= self.tol * max(prev, 1.0):
                break
        return self

    def _b(self, index, values, keys):
        pos = index.get_indexer(np.asarray(keys))
        return np.where(pos >= 0, values[np.maximum(pos, 0)], 0.0)

    def predict(self, users, items) -> np.ndarray:
        return (
            self.mu_ + self._b(self.users_, self.bu_, users) + self._b(self.items_, self.bi_, items)
        )
