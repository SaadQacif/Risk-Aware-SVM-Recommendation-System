# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""The estimators follow scikit-learn's estimator API: its own checks, pipelines, search,
grouped cross-fitting, sparse input and the ordinal prediction methods."""

import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from tailsvm import OrdinalSVM, ThresholdSVM, lower_cvar
from tailsvm.ordinal import _folds

pytest.importorskip("cvxpy")
from tailsvm.cvar_svm import CVaRSVM  # noqa: E402


@parametrize_with_checks([ThresholdSVM(n_folds=2), OrdinalSVM(n_folds=2), CVaRSVM()])
def test_scikit_learn_estimator_checks(estimator, check):
    check(estimator)


def ordinal_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    z = X @ np.array([1.0, -0.6, 0.4, 0.0]) + rng.logistic(size=n) * np.exp(0.4 * X[:, 3])
    y = 1 + np.searchsorted([-1.5, -0.5, 0.5, 1.5], z)
    return X, y


@pytest.mark.parametrize("model", [ThresholdSVM(C=0.1), OrdinalSVM(C=0.01)])
def test_pipeline_and_grid_search(model):
    X, y = ordinal_data()
    pipe = make_pipeline(StandardScaler(), model)
    name = pipe.steps[-1][0]
    search = GridSearchCV(pipe, {f"{name}__C": [0.01, 0.1]}, scoring="neg_log_loss", cv=3)
    search.fit(X, y)
    P = search.predict_proba(X[:7])
    assert P.shape == (7, 5) and np.allclose(P.sum(1), 1)


def test_get_set_params_and_clone():
    m = ThresholdSVM(C=0.3, n_folds=3)
    assert m.get_params() == {"C": 0.3, "n_folds": 3, "random_state": 0, "featurizer": None}
    c = clone(m.set_params(C=0.7))
    assert c.C == 0.7 and not hasattr(c, "classes_")


def test_prediction_methods():
    X, y = ordinal_data()
    m = ThresholdSVM(C=0.1).fit(X, y)
    P = m.predict_proba(X[:20])
    assert np.array_equal(m.predict(X[:20]), m.classes_[P.argmax(1)])
    assert np.allclose(m.predict_mean(X[:20]), P @ m.classes_)
    assert np.allclose(m.predict_cvar(X[:20], 0.2), lower_cvar(m.classes_, P, 0.2))
    assert m.threshold_scores(X[:20]).shape == (20, 4)


def test_string_labels_have_no_mean():
    X, y = ordinal_data()
    labels = np.array(["a", "b", "c", "d", "e"])[y - 1]
    m = ThresholdSVM(C=0.1).fit(X, labels)
    assert set(m.predict(X[:10])) <= set(labels)
    with pytest.raises(TypeError):
        m.predict_mean(X[:3])


def test_grouped_cross_fitting_keeps_each_group_in_one_fold():
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 40, 500)
    fold = _folds(500, 5, 3, groups=groups)
    for g in np.unique(groups):
        assert len(np.unique(fold[groups == g])) == 1
    X, y = ordinal_data(n=500)
    a = ThresholdSVM(C=0.1).fit(X, y, groups=groups)
    assert a.predict_proba(X[:5]).shape == (5, 5)
    with pytest.raises(ValueError):
        _folds(10, 5, 0, groups=np.r_[np.zeros(5), np.ones(5)])


def test_stratified_folds_put_every_frequent_label_in_every_fold():
    labels = np.repeat(np.arange(4), [5, 9, 40, 6])
    fold = _folds(len(labels), 5, 0, labels=labels)
    for v in range(4):
        assert set(fold[labels == v]) == set(range(5))


@pytest.mark.parametrize("model", [ThresholdSVM(C=0.1), OrdinalSVM(C=0.01)])
def test_sparse_input_matches_dense(model):
    X, y = ordinal_data(n=400)
    X[np.abs(X) < 0.8] = 0.0
    dense = clone(model).fit(X, y).predict_proba(X[:30])
    sp = clone(model).fit(sparse.csr_matrix(X), y).predict_proba(sparse.csr_matrix(X[:30]))
    assert np.allclose(dense, sp, atol=1e-6)


def test_convergence_reports():
    X, y = ordinal_data()
    t = ThresholdSVM(C=0.1).fit(X, y)
    assert t.convergence_["platt_converged"]
    assert max(t.convergence_["svm_iterations"]) < t.convergence_["svm_max_iter"]
    o = OrdinalSVM(C=0.01).fit(X, y)
    assert o.convergence_["calibration_converged"]
