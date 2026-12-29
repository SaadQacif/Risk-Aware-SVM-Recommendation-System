# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Estimator lifecycle: determinism, serialization, cloning, use from several threads and
scikit-learn metadata routing."""

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold

from tailsvm import ConformalRiskControl, OrdinalSVM, ThresholdSVM, lower_cvar


def ordinal_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    z = X @ np.array([1.0, -0.6, 0.4]) + rng.logistic(size=n) * np.exp(0.3 * X[:, 2])
    return X, 1 + np.searchsorted([-1.5, -0.5, 0.5, 1.5], z)


MODELS = [ThresholdSVM(C=0.1), OrdinalSVM(C=0.01)]


@pytest.mark.parametrize("model", MODELS)
def test_refitting_with_the_same_seed_is_bitwise_identical(model):
    X, y = ordinal_data()
    a = clone(model).fit(X, y).predict_proba(X)
    b = clone(model).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("model", MODELS)
def test_pickle_round_trip_keeps_every_prediction(model):
    X, y = ordinal_data()
    fitted = clone(model).fit(X, y)
    restored = pickle.loads(pickle.dumps(fitted))
    for method in ("predict_proba", "predict", "predict_mean"):
        assert np.array_equal(getattr(restored, method)(X), getattr(fitted, method)(X))
    assert np.array_equal(restored.predict_cvar(X, 0.2), fitted.predict_cvar(X, 0.2))


@pytest.mark.parametrize("model", MODELS)
def test_predictions_from_several_threads_match_the_serial_ones(model):
    X, y = ordinal_data()
    fitted = clone(model).fit(X, y)
    chunks = np.array_split(np.arange(len(X)), 16)
    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(lambda idx: fitted.predict_proba(X[idx]), chunks))
    assert np.array_equal(np.vstack(parts), fitted.predict_proba(X))


def test_risk_functions_from_several_threads_match_the_serial_ones():
    rng = np.random.default_rng(0)
    P = rng.random((20_000, 5))
    P /= P.sum(axis=1, keepdims=True)
    serial = lower_cvar(np.arange(1.0, 6.0), P, 0.2)
    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(lambda c: lower_cvar(np.arange(1.0, 6.0), c, 0.2),
                              np.array_split(P, 8)))  # fmt: skip
    assert np.array_equal(np.concatenate(parts), serial)


def test_fitted_conformal_control_pickles_and_is_shared_safely():
    rng = np.random.default_rng(1)
    P, Y = rng.random((50, 8)), (rng.random((50, 8)) < 0.3).astype(float)
    crc = ConformalRiskControl(0.1).fit(P, Y)
    again = pickle.loads(pickle.dumps(crc))
    assert again.lambda_ == crc.lambda_ and again.feasible_ == crc.feasible_
    new = rng.random((200, 8))
    with ThreadPoolExecutor(max_workers=4) as pool:
        masks = list(pool.map(lambda i: crc.keep(new[i : i + 50]), range(0, 200, 50)))
    assert np.array_equal(np.vstack(masks), crc.keep(new))


def test_clone_drops_fitted_state():
    X, y = ordinal_data()
    m = ThresholdSVM(C=0.1).fit(X, y)
    c = clone(m)
    assert not hasattr(c, "classes_") and c.get_params() == m.get_params()


class Spy(ThresholdSVM):
    """Records the groups that fit receives."""

    seen: list = []

    def fit(self, X, y, groups=None):
        Spy.seen.append(None if groups is None else len(np.unique(groups)))
        return super().fit(X, y, groups=groups)


def test_metadata_routing_sends_groups_to_the_splitter_and_to_fit():
    X, y = ordinal_data()
    groups = np.repeat(np.arange(40), 10)
    Spy.seen = []
    with sklearn.config_context(enable_metadata_routing=True):
        model = Spy(C=0.1, n_folds=2).set_fit_request(groups=True)
        search = GridSearchCV(model, {"C": [0.1, 1.0]}, cv=GroupKFold(n_splits=2),
                              scoring="neg_log_loss")  # fmt: skip
        search.fit(X, y, groups=groups)
    # four fits on half the groups each, then the refit on all forty
    assert Spy.seen[:-1] == [20] * 4 and Spy.seen[-1] == 40


def test_without_a_request_groups_are_not_routed_to_fit():
    X, y = ordinal_data()
    groups = np.repeat(np.arange(40), 10)
    Spy.seen = []
    with sklearn.config_context(enable_metadata_routing=True):
        search = GridSearchCV(Spy(C=0.1, n_folds=2).set_fit_request(groups=False),
                              {"C": [0.1]}, cv=GroupKFold(n_splits=2))  # fmt: skip
        search.fit(X, y, groups=groups)
    assert set(Spy.seen) == {None}


cp = pytest.importorskip("cvxpy")


def test_cvar_svm_pickles_with_its_diagnostics_and_certifies_after_loading():
    from tailsvm.cvar_svm import CVaRSVM

    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 3))
    y = np.where(X[:, 0] + 0.3 * rng.normal(size=80) > 0, 1, -1)
    m = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    again = pickle.loads(pickle.dumps(m))
    assert np.array_equal(again.decision_function(X), m.decision_function(X))
    assert again.diagnostics_ == m.diagnostics_
    assert again.certify(X, y) == m.certify(X, y)
