# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tailsvm import OrdinalSVM, ThresholdSVM, exceedance_to_dist, rearrange
from tailsvm.ordinal import _folds


def ordinal_data(n=1500, d=6, seed=0, heteroscedastic=True):
    """Cumulative-logit truth; with heteroscedastic noise the shape varies across samples."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    scale = np.exp(0.5 * X[:, 0]) if heteroscedastic else np.ones(n)
    theta = np.array([-1.5, -0.5, 0.5, 1.5])
    F = 1 / (1 + np.exp(-(theta[None, :] - (X @ w)[:, None]) / scale[:, None]))
    u = rng.random(n)
    y = 1 + (u[:, None] > F).sum(axis=1)
    return X, y, F


def test_rearrangement_and_distribution():
    H = np.array([[0.9, 0.95, 0.4, 0.5], [0.2, 0.1, 0.0, -0.1]])
    R = rearrange(H)
    assert np.all(np.diff(R, axis=1) <= 0) and R.min() >= 0
    P = exceedance_to_dist(R)
    assert np.allclose(P.sum(axis=1), 1) and P.min() >= 0


@pytest.mark.parametrize("model", [ThresholdSVM(C=0.1), OrdinalSVM(C=0.01)])
def test_distributions_are_valid_and_close_to_the_truth(model):
    X, y, F = ordinal_data()
    model.fit(X[:1200], y[:1200])
    P = model.predict_proba(X[1200:])
    assert np.allclose(P.sum(axis=1), 1) and P.min() >= -1e-12
    assert list(model.levels_) == [1, 2, 3, 4, 5]
    true = np.diff(np.c_[np.zeros(300), F[1200:], np.ones(300)], axis=1)
    ll_model = -np.log(P[np.arange(300), y[1200:] - 1]).mean()
    ll_true = -np.log(true[np.arange(300), y[1200:] - 1]).mean()
    ll_flat = -np.log(np.bincount(y[:1200], minlength=6)[1:][y[1200:] - 1] / 1200).mean()
    assert ll_true < ll_model < ll_flat


def test_featurizer_is_refitted_inside_every_calibration_fold():
    """A featurizer that memorises the labels it was fitted on would leak them into the
    calibration if it were fitted once on all data. Count how often it is refitted and check
    that each calibration fold's featurizer never saw that fold's rows."""
    X, y, _ = ordinal_data(n=600)
    seen = []

    class Recorder:
        def fit_transform(self, Z):
            seen.append({int(r) for r in Z[:, -1]})
            return Z[:, :-1]

        def transform(self, Z):
            return Z[:, :-1]

    Xi = np.c_[X, np.arange(len(X))]
    model = ThresholdSVM(C=0.1, n_folds=4, featurizer=Recorder()).fit(Xi, y)
    assert len(seen) == 5 and seen[0] == set(range(len(X)))  # the final fit, then four folds
    fold = _folds(len(X), 4, model.random_state + 1, labels=np.searchsorted(model.classes_, y))
    for f in range(4):
        assert seen[f + 1] == set(np.flatnonzero(fold != f).tolist())
    assert model.predict_proba(Xi[:5]).shape == (5, 5)


def test_one_class_fold_is_reported():
    X = np.random.default_rng(1).normal(size=(20, 2))
    y = np.r_[np.ones(19, int), 2]
    with pytest.raises(ValueError):
        ThresholdSVM(n_folds=5).fit(X, y)
