"""Calibrated linear SVMs for P(dislike) on the Jester dense block.

For each of the 10 dense-block jokes, a LinearSVC predicts whether a user dislikes it from the
user's history outside the block: ratings / 10 (0 where missing), a missing-indicator per joke,
the history mean and the history count / 100. The decision values are calibrated with Platt's
method fitted on 5-fold cross-fitted decision values of the training users, as for the MovieLens
models (docs/theory.md, Remark 5). Training users' dense-block ratings are the only labels used.

References:
    Platt 2000, https://ei.is.mpg.de/publications/974
"""

from __future__ import annotations

import numpy as np
from sklearn.svm import LinearSVC

from ..data.jester import DENSE_JOKES
from .svm import Platt

DENSE = np.array(DENSE_JOKES) - 1


def history_features(R: np.ndarray) -> np.ndarray:
    """Features from the non-dense jokes of each row of a users x 100 matrix (NaN = missing)."""
    H = np.delete(R, DENSE, axis=1).astype(float)
    seen = ~np.isnan(H)
    count = seen.sum(axis=1)
    mean = np.where(count > 0, np.nansum(H, axis=1) / np.maximum(count, 1), 0.0) / 10
    return np.c_[np.where(seen, H, 0.0) / 10, seen, mean, count / 100]


class DenseBlockSVM:
    def __init__(self, cut: float = -5.0, C: float = 0.01, n_folds: int = 5, seed: int = 0):
        self.cut, self.C, self.n_folds, self.seed = cut, C, n_folds, seed

    def _svm(self):
        return LinearSVC(C=self.C, dual=False, max_iter=10_000, tol=1e-6)

    def fit(self, R: np.ndarray) -> DenseBlockSVM:
        """R: training users x 100, NaN = missing. Rows missing a joke are skipped for that joke."""
        X = history_features(R)
        self.svms_, self.platt_ = [], []
        for j in DENSE:
            ok = ~np.isnan(R[:, j])
            Xj, y = X[ok], (R[ok, j] <= self.cut).astype(int)
            fold = np.random.default_rng([self.seed, j]).permutation(len(y)) % self.n_folds
            f = np.empty(len(y))
            for k in range(self.n_folds):
                h = fold == k
                f[h] = self._svm().fit(Xj[~h], y[~h]).decision_function(Xj[h])
            self.platt_.append(Platt().fit(f, y))
            self.svms_.append(self._svm().fit(Xj, y))
        return self

    def predict_proba(self, history: np.ndarray) -> np.ndarray:
        """P(rating <= cut) for each user x dense joke, from the users' histories."""
        X = history_features(history)
        return np.column_stack(
            [
                p.predict(s.decision_function(X))
                for s, p in zip(self.svms_, self.platt_, strict=True)
            ]
        )
