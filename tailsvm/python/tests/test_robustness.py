# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Invalid, degenerate and extreme inputs: each is either rejected with a clear error or handled
exactly."""

import numpy as np
import pytest

from tailsvm import (
    ConformalRiskControl,
    OrdinalSVM,
    ThresholdSVM,
    exposure,
    lower_cvar,
    lower_cvar_variational,
    mean,
    wasserstein1,
)

LEVELS = np.arange(1.0, 6.0)


@pytest.mark.parametrize(
    ("levels", "P", "alpha"),
    [
        ([1.0, np.inf], [[0.5, 0.5]], 0.5),
        ([1.0, np.nan], [[0.5, 0.5]], 0.5),
        ([2.0, 1.0], [[0.5, 0.5]], 0.5),
        ([], np.empty((1, 0)), 0.5),
        ([1.0, 2.0], [[np.nan, 1.0]], 0.5),
        ([1.0, 2.0], [[np.inf, 1.0]], 0.5),
        ([1.0, 2.0], [[0.5, 0.6]], 0.5),
        ([1.0, 2.0], [[-0.5, 1.5]], 0.5),
        ([1.0, 2.0, 3.0], [[0.5, 0.5]], 0.5),
        ([1.0, 2.0], [[0.5, 0.5]], 0.0),
        ([1.0, 2.0], [[0.5, 0.5]], -0.1),
        ([1.0, 2.0], [[0.5, 0.5]], 1.5),
        ([1.0, 2.0], [[0.5, 0.5]], np.nan),
    ],
)
def test_invalid_risk_inputs_are_rejected(levels, P, alpha):
    for f in (lower_cvar, lower_cvar_variational):
        with pytest.raises(ValueError):
            f(levels, P, alpha)


def test_empty_batches_give_empty_results():
    assert lower_cvar(LEVELS, np.empty((0, 5)), 0.3).shape == (0,)
    assert mean(LEVELS, np.empty((0, 5))).shape == (0,)


def test_degenerate_and_zero_probability_distributions():
    point = np.eye(5)
    for a in (1e-12, 0.3, 1.0):
        assert np.array_equal(lower_cvar(LEVELS, point, a), LEVELS)
    P = np.array([[0.0, 0.0, 0.6, 0.0, 0.4]])
    assert lower_cvar(LEVELS, P, 0.5)[0] == 3.0
    assert lower_cvar(LEVELS, P, 1.0)[0] == pytest.approx(3.8)


def test_nearly_identical_distributions():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(5), size=50)
    Q = P.copy()
    Q[:, 0] += 1e-13
    Q[:, 4] -= 1e-13
    w = wasserstein1(LEVELS, P, Q)
    assert np.all(w <= 5e-13)
    for a in (0.05, 0.5, 1.0):
        assert np.all(np.abs(lower_cvar(LEVELS, P, a) - lower_cvar(LEVELS, Q, a)) <= w / a + 1e-12)


def test_extreme_levels_agree_across_forms():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.full(5, 0.3), size=200)
    for a in (1e-300, 1e-12, 1e-6, 1 - 1e-12, 1.0):
        assert np.allclose(lower_cvar(LEVELS, P, a), lower_cvar_variational(LEVELS, P, a))


def test_large_levels_keep_relative_accuracy():
    """Levels near 1e12 with tiny steps: no catastrophic cancellation."""
    levels = 1e12 + np.arange(5.0)
    P = np.array([[0.1, 0.2, 0.3, 0.2, 0.2]])
    assert lower_cvar(levels, P, 0.3)[0] - 1e12 == pytest.approx(
        (0.1 * 0 + 0.2 * 1) / 0.3, abs=1e-3
    )


def test_invalid_conformal_inputs_are_rejected():
    with pytest.raises(ValueError):
        ConformalRiskControl(np.nan)
    for p, y in ([], []), ([[np.nan]], [[1.0]]), ([[0.5]], [[2.0]]), ([[1.5]], [[1.0]]):
        with pytest.raises(ValueError):
            ConformalRiskControl(0.2).fit(p, y)
    with pytest.raises(ValueError):
        exposure([[np.nan]], [[1.0]], 0.1)


@pytest.mark.parametrize("model", [ThresholdSVM(), OrdinalSVM()])
def test_invalid_model_inputs_are_rejected(model):
    X = np.random.default_rng(0).normal(size=(40, 3))
    y = np.tile([1, 2, 3, 4], 10)
    for bad in (X[:, :0], np.where(X > 1, np.nan, X), np.where(X > 1, np.inf, X)):
        with pytest.raises(ValueError):
            model.fit(bad, y)
    with pytest.raises(ValueError):
        model.set_params(n_folds=1).fit(X, y)
    with pytest.raises(ValueError):
        model.set_params(n_folds=2, C=0.0).fit(X, y)


def test_ordinal_svm_reports_non_convergence(monkeypatch):
    import tailsvm.ordinal as ordinal

    real = ordinal.minimize

    def stuck(fun, x0, **kw):
        res = real(fun, x0, **kw)
        if fun is ordinal.svor_objective:
            res.success, res.message = False, "stopped early"
        return res

    monkeypatch.setattr(ordinal, "minimize", stuck)
    X = np.random.default_rng(0).normal(size=(40, 3))
    with pytest.raises(RuntimeError, match="did not converge"):
        OrdinalSVM().fit(X, np.tile([1, 2, 3, 4], 10))
