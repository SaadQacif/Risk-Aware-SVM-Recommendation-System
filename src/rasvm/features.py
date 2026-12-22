"""Rating statistics fitted on training ratings only.

`RatingStats.fit` takes the training ratings; `transform` takes (user, item) pairs and nothing
else, so a test rating cannot reach a feature through this interface. Means are shrunk towards
the global training mean with `prior` pseudo-ratings, so users or items unseen in training get
the global mean and a count of 0 instead of an error or a NaN.

For a user with ratings r_1..r_n and global mean m:

    shrunk_mean = (sum r_j + prior * m) / (n + prior)
    shrunk_var  = (sum (r_j - shrunk_mean)^2 + prior * (s2 + (m - shrunk_mean)^2)) / (n + prior)

where s2 is the global training variance. Both are the mean and variance of the pooled sample
made of the n ratings and `prior` pseudo-ratings with mean m and variance s2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class _Table:
    ids: np.ndarray
    n: np.ndarray
    mean: np.ndarray
    var: np.ndarray


def _group_stats(keys, r, m, s2, prior) -> _Table:
    df = pd.DataFrame({"k": keys, "r": r})
    g = df.groupby("k")["r"]
    n = g.size()
    s = g.sum()
    mean = (s + prior * m) / (n + prior)
    df = df.join(mean.rename("mu"), on="k")
    ss = ((df["r"] - df["mu"]) ** 2).groupby(df["k"]).sum()
    var = (ss + prior * (s2 + (m - mean) ** 2)) / (n + prior)
    return _Table(n.index.to_numpy(), n.to_numpy(), mean.to_numpy(), var.loc[n.index].to_numpy())


class RatingStats:
    def __init__(self, prior: float = 5.0):
        if prior < 0:
            raise ValueError("prior must be >= 0")
        self.prior = float(prior)
        self._fitted = False

    def fit(self, train: pd.DataFrame) -> RatingStats:
        """`train` needs columns user, item, rating."""
        r = train["rating"].to_numpy(dtype=float)
        if len(r) == 0:
            raise ValueError("no training ratings")
        self.global_mean_ = float(r.mean())
        self.global_var_ = float(r.var())
        self.users_ = _group_stats(
            train["user"].to_numpy(), r, self.global_mean_, self.global_var_, self.prior
        )
        self.items_ = _group_stats(
            train["item"].to_numpy(), r, self.global_mean_, self.global_var_, self.prior
        )
        self._fitted = True
        return self

    def _lookup(self, table: _Table, keys: np.ndarray):
        pos = pd.Index(table.ids).get_indexer(keys)
        seen = pos >= 0
        n = np.where(seen, table.n[pos], 0)
        mean = np.where(seen, table.mean[pos], self.global_mean_)
        var = np.where(seen, table.var[pos], self.global_var_)
        return n, mean, var

    def transform(self, users, items) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("call fit first")
        users, items = np.asarray(users), np.asarray(items)
        if users.shape != items.shape:
            raise ValueError("users and items must have the same shape")
        un, um, uv = self._lookup(self.users_, users)
        inn, im, iv = self._lookup(self.items_, items)
        return pd.DataFrame(
            {
                "user_n": un,
                "user_mean": um,
                "user_var": uv,
                "item_n": inn,
                "item_mean": im,
                "item_var": iv,
            }
        )
