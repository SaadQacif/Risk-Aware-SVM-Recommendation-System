# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Every public function refuses an input that does not convert to real float64 values with
the error the specification documents, ValueError, and never with a TypeError, an
OverflowError or an AttributeError from inside NumPy or Python (SPEC, Section 6). The exact
reference `lower_cvar_exact` is the documented exception: it takes integers and fractions only
and raises TypeError for anything else."""

import functools
import inspect

import numpy as np
import pytest

import tailsvm
from tailsvm import PlattScaler, exceedance_to_dist, rankers, rearrange, risk
from tailsvm.conformal import ConformalRiskControl, exposure, observed_minus_catalogue, risk_floor
from tailsvm.cvar_svm import CVaRSVM, certify_exact, upper_cvar
from tailsvm.ordinal import OrdinalSVM, ThresholdSVM

L, P = [1.0, 2.0, 3.0], [[0.2, 0.3, 0.5]]
XS = np.random.default_rng(0).normal(size=(30, 2))
YS = np.digitize(XS @ [1.0, 0.5], [-0.5, 0.5])  # labels 0, 1, 2


@functools.cache
def fitted(model):
    return model(C=1.0).fit(XS, YS)


@functools.cache
def crc():
    return ConformalRiskControl(0.5).fit([[0.1]], [[1.0]])


@functools.cache
def platt():
    return PlattScaler().fit([-1.0, 0.5, 2.0], [0, 1, 1])


X2, S2 = [[1.0], [-1.0]], [1.0, -1.0]
PM = np.array([[0.1, 0.2, 0.3]])
BAD = {
    "None": None,
    "string": "x",
    "object": object(),
    "complex": 1j,
    "complex list": [1j, 2, 3],
    "string rows": [["a", "b", "c"]],
    "dict": {"a": 1},
    "None rows": [[None, None, None]],
    "integer beyond float range": 2**2000,
    "date": np.datetime64("2020-01-01"),
    "bytes": b"ab",
    "bool": True,
    "string matrix": np.array([["a", "b", "c"]]),
    "complex matrix": np.array([[1j, 2, 3]]),
    "object matrix": np.array([[object()] * 3], dtype=object),
    # values that NumPy converts to float with no error, so that a naive conversion would
    # accept them: the real part of a NumPy complex number (with only a warning), a numeric
    # string, the day count of a date and the length of a duration; each would be a valid
    # argument of most calls once converted
    "numpy complex": np.complex128(0.5 + 0.5j),
    "numpy complex vector": np.array([0.2 + 0.1j, 0.3, 0.5]),
    "numpy complex rows": np.array([[0.2 + 0.1j, 0.3, 0.5]]),
    "object complex vector": np.array([0.2, np.complex128(0.3), 0.5], dtype=object),
    "object complex rows": np.array([[0.2, np.complex128(0.3), 0.5]], dtype=object),
    "numeric string": "0.5",
    "numeric strings": ["0.2", "0.3", "0.5"],
    "numeric string rows": [["0.2", "0.3", "0.5"]],
    "dates": np.array([1, 2, 3], dtype="datetime64[D]"),
    "duration": np.timedelta64(3, "D"),
    "durations": np.array([1, 2, 3], dtype="timedelta64[D]"),
    "numeric string array": np.array("0.5"),
    "complex array": np.array(0.5 + 0.5j),
}
CALLS = {
    "mean, levels": lambda b: risk.mean(b, P),
    "mean, rows": lambda b: risk.mean(L, b),
    "prob_at_most, t": lambda b: risk.prob_at_most(L, P, b),
    "lower_cvar, levels": lambda b: risk.lower_cvar(b, P, 0.5),
    "lower_cvar, rows": lambda b: risk.lower_cvar(L, b, 0.5),
    "lower_cvar, alpha": lambda b: risk.lower_cvar(L, P, b),
    "lower_cvar exact, rows": lambda b: risk.lower_cvar(L, b, 0.5, exact=True),
    "variational, rows": lambda b: risk.lower_cvar_variational(L, b, 0.5),
    "rounding bound, levels": lambda b: risk.cvar_rounding_bound(b, 0.5),
    "rounding bound, alpha": lambda b: risk.cvar_rounding_bound(L, b),
    "wasserstein1, rows": lambda b: risk.wasserstein1(L, b, P),
    "order gap, error": lambda b: risk.cvar_order_gap(b, 0.5),
    "order gap, alpha": lambda b: risk.cvar_order_gap(0.1, b),
    "lexicographic, keys": lambda b: rankers.lexicographic(b, [1.0]),
    "lexicographic, secondary key": lambda b: rankers.lexicographic([1.0], b),
    "lexicographic, tol": lambda b: rankers.lexicographic([1.0], [1.0], tol=b),
    "cvar_rank, rows": lambda b: rankers.cvar_rank(L, b, 0.5),
    "cvar_rank, alpha": lambda b: rankers.cvar_rank(L, P, b),
    "rank, tie_tol": lambda b: rankers.rank(L, P, 1, by="cvar", alpha=0.5, tie_tol=b),
    "risk_floor, R0": lambda b: risk_floor(b, 9, 0.5),
    "risk_floor, n": lambda b: risk_floor(0.5, b, 0.5),
    "risk_floor, eps": lambda b: risk_floor(0.5, 9, b),
    "upper_cvar, losses": lambda b: upper_cvar(b, 0.5),
    "upper_cvar, alpha": lambda b: upper_cvar([1.0, 2.0], b),
    "exposure, p_bad": lambda b: exposure(b, [[1.0]], 0.5),
    "exposure, lam": lambda b: exposure([[0.1]], [[1.0]], b),
    "conformal fit, p_bad": lambda b: ConformalRiskControl(0.5).fit(b, [[1.0]]),
    "conformal fit, y_bad": lambda b: ConformalRiskControl(0.5).fit([[0.1]], b),
    "conformal fit, y_bad beside a matrix": lambda b: ConformalRiskControl(0.5).fit(PM, b),
    "exposure, y_bad beside a matrix": lambda b: exposure(PM, b, 0.5),
    "conformal keep": lambda b: ConformalRiskControl(0.5).fit([[0.1]], [[1.0]]).keep(b),
    "observed_minus_catalogue, pi": lambda b: observed_minus_catalogue(b, [0, 1], 1),
    "observed_minus_catalogue, m": lambda b: observed_minus_catalogue([0.5, 0.5], [0, 1], b),
    "certify_exact, X": lambda b: certify_exact(b, S2, [0.0], 0.0, [0.0, 0.0], 0.5, 1.0),
    "certify_exact, intercept": lambda b: certify_exact(X2, S2, [0.0], b, [0.0, 0.0], 0.5, 1.0),
    "certify_exact, alpha": lambda b: certify_exact(X2, S2, [0.0], 0.0, [0.0, 0.0], b, 1.0),
    "certify_exact, C": lambda b: certify_exact(X2, S2, [0.0], 0.0, [0.0, 0.0], 0.5, b),
    "CVaRSVM, C": lambda b: CVaRSVM(C=b).fit(X2, [1, -1]),
    "CVaRSVM, alpha": lambda b: CVaRSVM(alpha=b).fit(X2, [1, -1]),
    "CVaRSVM, tol": lambda b: CVaRSVM(tol=b).fit(X2, [1, -1]),
    "ThresholdSVM, C": lambda b: ThresholdSVM(C=b).fit(np.ones((6, 1)), [0, 1, 2, 0, 1, 2]),
    "ThresholdSVM, n_folds": lambda b: ThresholdSVM(n_folds=b).fit(np.ones((6, 1)), [0, 1, 2] * 2),
    "OrdinalSVM, C": lambda b: OrdinalSVM(C=b).fit(np.ones((6, 1)), [0, 1, 2, 0, 1, 2]),
    "OrdinalSVM, n_folds": lambda b: OrdinalSVM(n_folds=b).fit(np.ones((6, 1)), [0, 1, 2] * 2),
    "ThresholdSVM.predict_cvar, alpha": lambda b: fitted(ThresholdSVM).predict_cvar(XS[:2], b),
    "OrdinalSVM.predict_cvar, alpha": lambda b: fitted(OrdinalSVM).predict_cvar(XS[:2], b),
    "cvar_rank, levels": lambda b: rankers.cvar_rank(b, P, 0.5),
    "variational, levels": lambda b: risk.lower_cvar_variational(b, P, 0.5),
    "variational, alpha": lambda b: risk.lower_cvar_variational(L, P, b),
    "prob_at_most, levels": lambda b: risk.prob_at_most(b, P, 2.0),
    "prob_at_most, rows": lambda b: risk.prob_at_most(L, b, 2.0),
    "wasserstein1, levels": lambda b: risk.wasserstein1(b, P, P),
    "wasserstein1, second rows": lambda b: risk.wasserstein1(L, P, b),
    "rank, levels": lambda b: rankers.rank(b, P, 1),
    "rank, rows": lambda b: rankers.rank(L, b, 1),
    "rank, k": lambda b: rankers.rank(L, P, b),
    "score, levels": lambda b: rankers.score(b, P),
    "score, rows": lambda b: rankers.score(L, b),
    "score, by": lambda b: rankers.score(L, P, by=b),
    "score, alpha": lambda b: rankers.score(L, P, by="cvar", alpha=b),
    "score, cut": lambda b: rankers.score(L, P, by="dislike", cut=b),
    "score, lam": lambda b: rankers.score(L, P, by="penalty", cut=2.0, lam=b),
    "score, tie_tol": lambda b: rankers.score(L, P, by="cvar", alpha=0.5, tie_tol=b),
    "exposure, y_bad": lambda b: exposure([[0.1]], b, 0.5),
    "ConformalRiskControl, epsilon": lambda b: ConformalRiskControl(b),
    "ConformalRiskControl.exposure, p_bad": lambda b: crc().exposure(b, [[1.0]]),
    "ConformalRiskControl.exposure, y_bad": lambda b: crc().exposure([[0.1]], b),
    "observed_minus_catalogue, indicator": lambda b: observed_minus_catalogue([0.5, 0.5], b, 1),
    "rearrange, H": lambda b: rearrange(b),
    "exceedance_to_dist, H": lambda b: exceedance_to_dist(b),
    "PlattScaler.fit, f": lambda b: PlattScaler().fit(b, [0, 1, 1]),
    "PlattScaler.fit, y": lambda b: PlattScaler().fit([-1.0, 0.5, 2.0], b),
    "PlattScaler.predict, f": lambda b: platt().predict(b),
    "certify_exact, s": lambda b: certify_exact(X2, b, [0.0], 0.0, [0.0, 0.0], 0.5, 1.0),
    "certify_exact, coef": lambda b: certify_exact(X2, S2, b, 0.0, [0.0, 0.0], 0.5, 1.0),
    "certify_exact, dual_coef": lambda b: certify_exact(X2, S2, [0.0], 0.0, b, 0.5, 1.0),
}

# the public argument that each call above checks, as (function or Class.method, parameter)
TARGETS = {
    "mean, levels": ("mean", "levels"),
    "mean, rows": ("mean", "P"),
    "prob_at_most, t": ("prob_at_most", "t"),
    "prob_at_most, levels": ("prob_at_most", "levels"),
    "prob_at_most, rows": ("prob_at_most", "P"),
    "lower_cvar, levels": ("lower_cvar", "levels"),
    "lower_cvar, rows": ("lower_cvar", "P"),
    "lower_cvar, alpha": ("lower_cvar", "alpha"),
    "lower_cvar exact, rows": ("lower_cvar", "P"),
    "variational, levels": ("lower_cvar_variational", "levels"),
    "variational, rows": ("lower_cvar_variational", "P"),
    "variational, alpha": ("lower_cvar_variational", "alpha"),
    "rounding bound, levels": ("cvar_rounding_bound", "levels"),
    "rounding bound, alpha": ("cvar_rounding_bound", "alpha"),
    "wasserstein1, levels": ("wasserstein1", "levels"),
    "wasserstein1, rows": ("wasserstein1", "P"),
    "wasserstein1, second rows": ("wasserstein1", "Q"),
    "order gap, error": ("cvar_order_gap", "error"),
    "order gap, alpha": ("cvar_order_gap", "alpha"),
    "lexicographic, keys": ("lexicographic", "primary"),
    "lexicographic, secondary key": ("lexicographic", "secondary"),
    "lexicographic, tol": ("lexicographic", "tol"),
    "cvar_rank, levels": ("cvar_rank", "levels"),
    "cvar_rank, rows": ("cvar_rank", "P"),
    "cvar_rank, alpha": ("cvar_rank", "alpha"),
    "rank, levels": ("rank", "levels"),
    "rank, rows": ("rank", "P"),
    "rank, k": ("rank", "k"),
    "rank, tie_tol": ("rank", "kwargs"),
    "score, levels": ("score", "levels"),
    "score, rows": ("score", "P"),
    "score, by": ("score", "by"),
    "score, alpha": ("score", "alpha"),
    "score, cut": ("score", "cut"),
    "score, lam": ("score", "lam"),
    "score, tie_tol": ("score", "tie_tol"),
    "risk_floor, R0": ("risk_floor", "R0"),
    "risk_floor, n": ("risk_floor", "n"),
    "risk_floor, eps": ("risk_floor", "eps"),
    "upper_cvar, losses": ("upper_cvar", "losses"),
    "upper_cvar, alpha": ("upper_cvar", "alpha"),
    "exposure, p_bad": ("exposure", "p_bad"),
    "exposure, y_bad": ("exposure", "y_bad"),
    "exposure, y_bad beside a matrix": ("exposure", "y_bad"),
    "exposure, lam": ("exposure", "lam"),
    "observed_minus_catalogue, pi": ("observed_minus_catalogue", "pi"),
    "observed_minus_catalogue, indicator": ("observed_minus_catalogue", "recommended_disliked"),
    "observed_minus_catalogue, m": ("observed_minus_catalogue", "m"),
    "rearrange, H": ("rearrange", "H"),
    "exceedance_to_dist, H": ("exceedance_to_dist", "H"),
    "certify_exact, X": ("certify_exact", "X"),
    "certify_exact, s": ("certify_exact", "s"),
    "certify_exact, coef": ("certify_exact", "coef"),
    "certify_exact, intercept": ("certify_exact", "intercept"),
    "certify_exact, dual_coef": ("certify_exact", "dual_coef"),
    "certify_exact, alpha": ("certify_exact", "alpha"),
    "certify_exact, C": ("certify_exact", "C"),
    "ConformalRiskControl, epsilon": ("ConformalRiskControl.__init__", "epsilon"),
    "conformal fit, p_bad": ("ConformalRiskControl.fit", "p_bad"),
    "conformal fit, y_bad": ("ConformalRiskControl.fit", "y_bad"),
    "conformal fit, y_bad beside a matrix": ("ConformalRiskControl.fit", "y_bad"),
    "conformal keep": ("ConformalRiskControl.keep", "p_bad"),
    "ConformalRiskControl.exposure, p_bad": ("ConformalRiskControl.exposure", "p_bad"),
    "ConformalRiskControl.exposure, y_bad": ("ConformalRiskControl.exposure", "y_bad"),
    "PlattScaler.fit, f": ("PlattScaler.fit", "f"),
    "PlattScaler.fit, y": ("PlattScaler.fit", "y"),
    "PlattScaler.predict, f": ("PlattScaler.predict", "f"),
    "CVaRSVM, C": ("CVaRSVM.__init__", "C"),
    "CVaRSVM, alpha": ("CVaRSVM.__init__", "alpha"),
    "CVaRSVM, tol": ("CVaRSVM.__init__", "tol"),
    "ThresholdSVM, C": ("ThresholdSVM.__init__", "C"),
    "ThresholdSVM, n_folds": ("ThresholdSVM.__init__", "n_folds"),
    "OrdinalSVM, C": ("OrdinalSVM.__init__", "C"),
    "OrdinalSVM, n_folds": ("OrdinalSVM.__init__", "n_folds"),
    "ThresholdSVM.predict_cvar, alpha": ("ThresholdSVM.predict_cvar", "alpha"),
    "OrdinalSVM.predict_cvar, alpha": ("OrdinalSVM.predict_cvar", "alpha"),
}

# public arguments outside this test, each with the reason. The estimators' data and labels go
# through scikit-learn's validation, which raises its own errors (SPEC, Section 6).
SKLEARN = "validated by scikit-learn"
ESTIMATOR_ARGUMENTS = {
    "X": SKLEARN,
    "y": SKLEARN,
    "groups": "group labels, only compared for equality",
    "random_state": "a seed, passed to NumPy",
    "featurizer": "an object with fit_transform and transform",
    "fit_intercept": "a flag, read by its truth",
    "solver": "the name of a CVXPY solver, passed to CVXPY",
}
OTHER_ARGUMENTS = {
    ("lower_cvar", "exact"): "a flag, read by its truth",
    ("risk_floor", "certified"): "a flag, read by its truth",
    ("lower_cvar_exact", "levels"): "takes integers and fractions only, with TypeError",
    ("lower_cvar_exact", "probs"): "takes integers and fractions only, with TypeError",
    ("lower_cvar_exact", "alpha"): "takes integers and fractions only, with TypeError",
    ("certify_exact", "fit_intercept"): "a flag, read by its truth",
}
ESTIMATORS = ("CVaRSVM", "OrdinalSVM", "ThresholdSVM")


# the inputs of BAD that are valid for one argument: a count may be any positive integer,
# however large, and an array of decision values may hold booleans, as every array argument may
VALID = {
    ("risk_floor, n", "integer beyond float range"),
    ("rank, k", "integer beyond float range"),
    ("PlattScaler.predict, f", "bool"),
    ("certify_exact, coef", "bool"),  # one weight, for one feature
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(CALLS))
def test_an_unconvertible_input_raises_value_error(name):
    for label, bad in BAD.items():
        try:
            CALLS[name](bad)
        except ValueError:
            continue
        except Exception as e:  # pragma: no cover - the failure message names the case
            pytest.fail(f"{name} with {label} raised {type(e).__name__}: {e}")
        if (name, label) not in VALID:
            pytest.fail(f"{name} accepted {label}")  # pragma: no cover


@pytest.mark.parametrize("bad", [None, "x", 0.5, [0.5, 0.5], float("nan")])
def test_the_exact_reference_takes_integers_and_fractions_only(bad):
    with pytest.raises(TypeError):
        risk.lower_cvar_exact([1, 2], [1, 0], bad)


def test_empty_candidate_sets_follow_the_specification():
    # no users, or a user with no candidates, cannot be calibrated on; keep accepts an empty
    # candidate list and keeps nothing (SPEC, Section 2)
    for p, y in (([], []), ([[]], [[]]), ([[0.2], []], [[1.0], []])):
        with pytest.raises(ValueError):
            ConformalRiskControl(0.5).fit(p, y)
        with pytest.raises(ValueError):
            exposure(p, y, 0.5)
    fitted = ConformalRiskControl(0.5).fit([[0.1]], [[1.0]])
    masks = fitted.keep([[], [0.2]])
    assert masks[0].shape == (0,) and masks[1].tolist() == [False]


# the message each core function gives when an input does not convert: a value used for most of
# the inputs in BAD, then the inputs whose conversion succeeds far enough to fail a later check
KEYS = "primary and secondary must be 1-d arrays of the same length"
PI = "pi must match the catalogue and sum to m"
SHAPE = "distributions must have shape (n, 3), got ()"
LIMITS = "p_bad must lie in [0, 1] and y_bad in {0, 1}"
MATRIX = "p_bad must lie in [0, 1]"
ROWS = {"None": SHAPE, "None rows": "probabilities must be finite", "bool": SHAPE}
# inputs that are not real numbers but have the shape of users' probabilities or labels
NOT_REAL = (
    "numpy complex vector",
    "numpy complex rows",
    "object complex vector",
    "object complex rows",
    "numeric strings",
    "numeric string rows",
    "dates",
    "durations",
)
USERS = {
    label: LIMITS
    for label in (
        "string",
        "complex list",
        "string rows",
        "dict",
        "string matrix",
        "complex matrix",
        "object matrix",
        "numeric string",
        *NOT_REAL,
    )
}
FIT = USERS
# a y_bad whose conversion succeeds next to a p_bad matrix and then fails the label check, or
# that is not real
BESIDE = {
    label: LIMITS
    for label in (
        "string rows",
        "None rows",
        "complex list",
        "string matrix",
        "complex matrix",
        "object matrix",
        *NOT_REAL,
    )
}
LEVELS = "levels must be a non-empty 1-d array of finite values"
ALPHA = "alpha must be in (0, 1]"
FOLDS = "n_folds must be an integer of at least 2"
HUGE_FOLDS = {"integer beyond float range": "n_folds must be at most the number of rows"}
POSITIVE = "C must be a positive finite number"
MESSAGES = {
    "mean, levels": ("levels must be a non-empty 1-d array of finite values", {}),
    "mean, rows": ("each row must be a probability vector", ROWS),
    "prob_at_most, t": ("t must be a real number, not NaN", {}),
    "lower_cvar, levels": ("levels must be a non-empty 1-d array of finite values", {}),
    "lower_cvar, rows": ("each row must be a probability vector", ROWS),
    "lower_cvar, alpha": ("alpha must be in (0, 1]", {}),
    "lower_cvar exact, rows": ("each row must be a probability vector", ROWS),
    "variational, rows": ("each row must be a probability vector", ROWS),
    "rounding bound, levels": ("levels must be a non-empty 1-d array of finite values", {}),
    "rounding bound, alpha": ("alpha must be in (0, 1]", {}),
    "wasserstein1, rows": ("each row must be a probability vector", ROWS),
    "order gap, error": ("error must be non-negative", {}),
    "order gap, alpha": ("alpha must be in (0, 1]", {}),
    "lexicographic, keys": (KEYS, {}),
    "lexicographic, secondary key": (KEYS, {}),
    "lexicographic, tol": ("tol must be non-negative", {}),
    "cvar_rank, rows": ("each row must be a probability vector", ROWS),
    "cvar_rank, alpha": ("alpha must be in (0, 1]", {}),
    "rank, tie_tol": ("tie_tol must be non-negative", {}),
    "risk_floor, R0": ("eps must be in (0, 1) and R0 in [0, 1]", {}),
    "risk_floor, n": ("n must be a positive integer", {}),
    "risk_floor, eps": ("eps must be in (0, 1) and R0 in [0, 1]", {}),
    "exposure, p_bad": ("p_bad and y_bad must match user by user", USERS),
    "exposure, lam": ("lam must be in [0, 1]", {}),
    "conformal fit, p_bad": ("p_bad and y_bad must match user by user", FIT),
    "conformal fit, y_bad": ("p_bad and y_bad must match user by user", USERS),
    "conformal fit, y_bad beside a matrix": ("p_bad and y_bad must match user by user", BESIDE),
    "exposure, y_bad beside a matrix": ("p_bad and y_bad must match user by user", BESIDE),
    "conformal keep": (
        "every user's p_bad must be a 1-d array in [0, 1]",
        {
            label: MATRIX
            for label in (
                "string matrix",
                "complex matrix",
                "object matrix",
                "numpy complex rows",
                "object complex rows",
            )
        },
    ),
    "observed_minus_catalogue, pi": (PI, {}),
    "CVaRSVM, C": (POSITIVE, {}),
    "ThresholdSVM, C": (POSITIVE, {}),
    "OrdinalSVM, C": (POSITIVE, {}),
    "upper_cvar, losses": ("losses must be a non-empty 1-d array of finite values", {}),
    "upper_cvar, alpha": (ALPHA, {}),
    "CVaRSVM, alpha": (ALPHA, {}),
    "CVaRSVM, tol": ("tol must be non-negative", {}),
    "ThresholdSVM, n_folds": (FOLDS, HUGE_FOLDS),
    "OrdinalSVM, n_folds": (FOLDS, HUGE_FOLDS),
    "ThresholdSVM.predict_cvar, alpha": (ALPHA, {}),
    "OrdinalSVM.predict_cvar, alpha": (ALPHA, {}),
    "cvar_rank, levels": (LEVELS, {}),
    "variational, levels": (LEVELS, {}),
    "variational, alpha": (ALPHA, {}),
    "prob_at_most, levels": (LEVELS, {}),
    "prob_at_most, rows": ("each row must be a probability vector", ROWS),
    "wasserstein1, levels": (LEVELS, {}),
    "wasserstein1, second rows": ("each row must be a probability vector", ROWS),
    "rank, levels": (LEVELS, {}),
    "rank, rows": ("each row must be a probability vector", ROWS),
    "rank, k": ("k must be a non-negative integer", {}),
    "score, levels": (LEVELS, {}),
    "score, rows": ("each row must be a probability vector", ROWS),
    "score, alpha": (ALPHA, {"None": "cvar needs alpha"}),
    "score, cut": ("t must be a real number, not NaN", {"None": "dislike needs cut"}),
    "score, lam": ("lam must be finite and non-negative", {"None": "penalty needs cut and lam"}),
    "score, tie_tol": ("tie_tol must be non-negative", {}),
    # an integer beyond the float range is a real number, outside (0, 1)
    "ConformalRiskControl, epsilon": (
        "epsilon must be a real number in (0, 1)",
        {"integer beyond float range": "epsilon must be in (0, 1)"},
    ),
    # an indicator that converts to an array of the wrong length fails the length check first
    "observed_minus_catalogue, indicator": (
        "recommended_disliked must hold indicators in {0, 1}",
        {label: PI for label in ("None", "None rows", "bool")},
    ),
    "rearrange, H": ("H must be a 2-d array of finite values", {}),
    "exceedance_to_dist, H": ("H must hold rows of non-increasing probabilities in [0, 1]", {}),
    "PlattScaler.fit, f": ("f must be a non-empty 1-d array of finite values", {}),
    "PlattScaler.fit, y": ("y must be a 1-d array of labels in {0, 1} of the length of f", {}),
    "PlattScaler.predict, f": ("f must be an array of real values, not NaN", {}),
    # an m beyond the float range converts as an integer and then fails the sum check
    "observed_minus_catalogue, m": (
        "m must be a positive integer",
        {"integer beyond float range": PI},
    ),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(MESSAGES))
def test_a_conversion_failure_gives_the_documented_message(name):
    default, exceptions = MESSAGES[name]
    for label, bad in BAD.items():
        if (name, label) in VALID:
            continue
        with pytest.raises(ValueError) as error:
            CALLS[name](bad)
        assert str(error.value) == exceptions.get(label, default), (name, label)


def test_real_numbers_of_other_types_are_accepted_as_their_float64_values():
    # zero-dimensional arrays, NumPy scalars, fractions and decimals of real numbers are valid
    from decimal import Decimal
    from fractions import Fraction

    expected = risk.lower_cvar(L, P, 0.5)
    for a in (np.array(0.5), np.float32(0.5), np.array(0.5, dtype=np.float16), Fraction(1, 2)):
        assert risk.lower_cvar(L, P, a).tolist() == expected.tolist()
    assert risk.lower_cvar(L, [[Fraction(1, 5), Decimal("0.3"), 0.5]], 0.5).tolist() == (
        expected.tolist()
    )
    assert risk_floor(np.array(0.5), 9, np.array(0.5)) == risk_floor(0.5, 9, 0.5)


def public_arguments():
    """Every parameter of every public function and of every public method that tailsvm
    defines, for the names in tailsvm.__all__, CVaRSVM and the module-level functions of
    tailsvm.cvar_svm."""
    from tailsvm import cvar_svm

    names = {n: getattr(tailsvm, n) for n in [*tailsvm.__all__, "CVaRSVM"]}
    names |= {n: f for n, f in vars(cvar_svm).items() if inspect.isfunction(f)
              and not n.startswith("_") and f.__module__ == cvar_svm.__name__}  # fmt: skip
    out = set()
    for name, obj in names.items():
        if not inspect.isclass(obj):
            out |= {(name, p) for p in inspect.signature(obj).parameters}
            continue
        for method, f in inspect.getmembers(obj, inspect.isfunction):
            if method.startswith("_") and method != "__init__":
                continue
            if "mutmut" in method:  # copies that the mutation tool adds to a class
                continue
            if not f.__module__.startswith("tailsvm"):
                continue
            out |= {(f"{name}.{method}", p) for p in list(inspect.signature(f).parameters)[1:]}
    return out


def test_every_public_argument_is_checked_or_named_with_a_reason():
    checked = set(TARGETS.values())
    assert set(TARGETS) == set(CALLS)
    left = set()
    for target, parameter in public_arguments() - checked:
        owner = target.split(".")[0]
        if owner in ESTIMATORS and parameter in ESTIMATOR_ARGUMENTS:
            continue
        if (target, parameter) not in OTHER_ARGUMENTS:
            left.add((target, parameter))
    assert not left, sorted(left)
    assert checked <= public_arguments(), sorted(checked - public_arguments())
