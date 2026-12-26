"""Matrix factorisation with a Gaussian noise model, discretised to rating levels.

P(r = v_j) = Phi((c_j - m) / s) - Phi((c_{j-1} - m) / s), cut points c_j halfway between levels
(c_0 = -inf, c_K = +inf), m the MF prediction. The noise scale s is the root mean squared
residual of out-of-fold MF predictions within the training data, so it is not optimistically
small. This is the usual way to read a distribution off a point predictor, and the comparison
point for the ordinal models in hypothesis H1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .mf import BiasedMF


class GaussianMF:
    def __init__(self, rank: int = 10, lam: float = 15.0, n_iter: int = 15, n_folds: int = 5,
                 seed: int = 0):  # fmt: skip
        self.rank, self.lam, self.n_iter, self.n_folds, self.seed = rank, lam, n_iter, n_folds, seed

    def _mf(self):
        return BiasedMF(rank=self.rank, lam=self.lam, n_iter=self.n_iter, seed=self.seed)

    def fit(self, train: pd.DataFrame) -> GaussianMF:
        self.levels_ = np.sort(train["rating"].unique()).astype(float)
        fold = np.random.default_rng(self.seed + 1).permutation(len(train)) % self.n_folds
        resid = np.empty(len(train))
        for f in range(self.n_folds):
            hold = fold == f
            part = self._mf().fit(train[~hold])
            resid[hold] = train["rating"].to_numpy(float)[hold] - part.predict(
                train["user"].to_numpy()[hold], train["item"].to_numpy()[hold]
            )
        self.sigma_ = float(np.sqrt(np.mean(resid**2)))
        self.mf_ = self._mf().fit(train)
        return self

    def predict_dist(self, users, items):
        m = self.mf_.predict(users, items)
        cuts = (self.levels_[1:] + self.levels_[:-1]) / 2
        cdf = norm.cdf((cuts[None, :] - m[:, None]) / self.sigma_)
        cdf = np.c_[np.zeros(len(m)), cdf, np.ones(len(m))]
        return self.levels_, np.diff(cdf, axis=1)

    def predict(self, users, items) -> np.ndarray:
        return self.mf_.predict(users, items)
