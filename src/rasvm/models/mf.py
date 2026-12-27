"""Biased matrix factorisation fitted by alternating least squares (ALS).

Model: r_ui ~ mu + b_u + b_i + p_u . q_i, with mu the training mean. Objective

    L = sum_(u,i) (r_ui - mu - b_u - b_i - p_u . q_i)^2
        + lam * (sum_u |p_u|^2 + b_u^2 + sum_i |q_i|^2 + b_i^2).

With the item side fixed, each user's (p_u, b_u) is a ridge regression on the items they rated
(design [q_i, 1], target r_ui - mu - b_i), solved exactly; then the same for items. Every
half-step is an exact block minimiser, so L never increases (Koren, Bell and Volinsky 2009 for the
model; the monotonicity is the usual block-coordinate argument and is checked in the tests).

References:
    Koren, Bell and Volinsky 2009, https://doi.org/10.1109/MC.2009.263
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _solve_block(rows, cols, target, fixed, n_rows, lam):
    """Exact ridge solve per row a, over the entries j of that row:

    minimise sum_j (target_aj - [x_a, c_a] . [fixed_j, 1])^2 + lam * |[x_a, c_a]|^2.
    """
    d = fixed.shape[1] + 1
    Z = np.c_[fixed, np.ones(len(fixed))]
    out = np.zeros((n_rows, d))
    order = np.argsort(rows, kind="stable")
    rows_s, cols_s, t_s = rows[order], cols[order], target[order]
    bounds = np.searchsorted(rows_s, np.arange(n_rows + 1))
    eye = lam * np.eye(d)
    for a in range(n_rows):
        lo, hi = bounds[a], bounds[a + 1]
        if lo == hi:
            continue
        Za = Z[cols_s[lo:hi]]
        out[a] = np.linalg.solve(Za.T @ Za + eye, Za.T @ t_s[lo:hi])
    return out[:, :-1], out[:, -1]


class BiasedMF:
    def __init__(self, rank: int = 10, lam: float = 10.0, n_iter: int = 15, seed: int = 0):
        self.rank, self.lam, self.n_iter, self.seed = rank, lam, n_iter, seed

    def _index(self, train):
        u = self.users_.get_indexer(train["user"])
        i = self.items_.get_indexer(train["item"])
        return u, i, train["rating"].to_numpy(dtype=float)

    def objective(self, train: pd.DataFrame) -> float:
        u, i, r = self._index(train)
        e = r - self.mu_ - self.bu_[u] - self.bi_[i] - np.einsum("nk,nk->n", self.P_[u], self.Q_[i])
        reg = (self.P_**2).sum() + (self.Q_**2).sum() + self.bu_ @ self.bu_ + self.bi_ @ self.bi_
        return float(e @ e + self.lam * reg)

    def fit(self, train: pd.DataFrame) -> BiasedMF:
        self.users_ = pd.Index(np.unique(train["user"]))
        self.items_ = pd.Index(np.unique(train["item"]))
        u, i, r = self._index(train)
        self.mu_ = float(r.mean())
        rng = np.random.default_rng(self.seed)
        nu, ni = len(self.users_), len(self.items_)
        self.P_ = rng.normal(0, 0.1, (nu, self.rank))
        self.Q_ = rng.normal(0, 0.1, (ni, self.rank))
        self.bu_, self.bi_ = np.zeros(nu), np.zeros(ni)
        self.history_ = [self.objective(train)]
        for _ in range(self.n_iter):
            self.P_, self.bu_ = _solve_block(
                u, i, r - self.mu_ - self.bi_[i], self.Q_, nu, self.lam
            )
            self.Q_, self.bi_ = _solve_block(
                i, u, r - self.mu_ - self.bu_[u], self.P_, ni, self.lam
            )
            self.history_.append(self.objective(train))
        return self

    def predict(self, users, items) -> np.ndarray:
        pu = self.users_.get_indexer(np.asarray(users))
        qi = self.items_.get_indexer(np.asarray(items))
        su, si = pu >= 0, qi >= 0
        P = np.where(su[:, None], self.P_[np.maximum(pu, 0)], 0.0)
        Q = np.where(si[:, None], self.Q_[np.maximum(qi, 0)], 0.0)
        bu = np.where(su, self.bu_[np.maximum(pu, 0)], 0.0)
        bi = np.where(si, self.bi_[np.maximum(qi, 0)], 0.0)
        return self.mu_ + bu + bi + np.einsum("nk,nk->n", P, Q)
