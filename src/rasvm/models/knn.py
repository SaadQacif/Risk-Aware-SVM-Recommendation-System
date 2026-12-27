"""Item-based kNN on residuals of the bias model (Koren 2010, Sarwar et al. 2001).

Residuals z_ui = r_ui - (mu + b_u + b_i) from `Biases`. Similarity between items i and j over the
n_ij users who rated both, shrunk towards 0:

    s_ij = (sum_u z_ui z_uj) / sqrt(sum_u z_ui^2 * sum_u z_uj^2) * n_ij / (n_ij + shrink),

with the sums over co-raters. Each item keeps its k most similar items N_k(i) (positive
similarities only). Prediction:

    r_hat_ui = baseline_ui + sum_{j in N_k(i), u rated j} s_ij z_uj / sum_{same j} s_ij,

falling back to the baseline when u rated none of N_k(i).

References:
    Koren 2010, https://doi.org/10.1145/1644873.1644874
    Sarwar et al. 2001, https://doi.org/10.1145/371920.372071
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .simple import Biases


class ItemKNN:
    def __init__(
        self, k: int = 40, shrink: float = 100.0, lam_u: float = 10.0, lam_i: float = 10.0
    ):
        self.k, self.shrink, self.lam_u, self.lam_i = k, shrink, lam_u, lam_i

    def fit(self, train: pd.DataFrame) -> ItemKNN:
        self.base_ = Biases(self.lam_u, self.lam_i).fit(train)
        self.users_, self.items_ = self.base_.users_, self.base_.items_
        u = self.users_.get_indexer(train["user"])
        i = self.items_.get_indexer(train["item"])
        z = train["rating"].to_numpy(dtype=float) - self.base_.predict(train["user"], train["item"])
        nu, ni = len(self.users_), len(self.items_)
        Z = sp.csr_matrix((z, (u, i)), shape=(nu, ni))
        B = sp.csr_matrix((np.ones_like(z), (u, i)), shape=(nu, ni))
        Z2 = Z.multiply(Z)
        num = (Z.T @ Z).toarray()
        # sum over co-raters of z_ui^2 (for the i side) and z_uj^2 (for the j side)
        si = (Z2.T @ B).toarray()
        n = (B.T @ B).toarray()
        den = np.sqrt(si * si.T)
        with np.errstate(invalid="ignore", divide="ignore"):
            S = np.where(den > 0, num / den, 0.0) * n / (n + self.shrink)
        np.fill_diagonal(S, 0.0)
        S[S < 0] = 0.0
        keep = np.zeros_like(S, dtype=bool)
        if self.k < ni:
            top = np.argpartition(-S, self.k, axis=1)[:, : self.k]
            keep[np.arange(ni)[:, None], top] = True
        else:
            keep[:] = True
        S = np.where(keep & (S > 0), S, 0.0)
        self.S_ = sp.csr_matrix(S)  # row i: weights of i's neighbours
        self.Z_, self.B_ = Z, B
        self.__dict__.pop("_scores", None)  # a refit must not reuse the old cached scores
        return self

    def score_matrix(self) -> np.ndarray:
        """Predicted ratings for every training user x training item."""
        num = (self.Z_ @ self.S_.T).toarray()
        den = (self.B_ @ self.S_.T).toarray()
        base = self.base_.mu_ + self.base_.bu_[:, None] + self.base_.bi_[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            adj = np.where(den > 0, num / den, 0.0)
        return base + adj

    def predict(self, users, items) -> np.ndarray:
        """Look-up in the full score matrix; users or items unseen in training get the baseline.

        The matrix (training users x training items) is computed once and cached; computing it
        is two sparse products, which is far cheaper than per-pair neighbour sums for large
        batches.
        """
        if not hasattr(self, "_scores"):
            self._scores = self.score_matrix()
        users, items = np.asarray(users), np.asarray(items)
        pu, qi = self.users_.get_indexer(users), self.items_.get_indexer(items)
        out = self.base_.predict(users, items)
        ok = (pu >= 0) & (qi >= 0)
        out[ok] = self._scores[pu[ok], qi[ok]]
        return out
