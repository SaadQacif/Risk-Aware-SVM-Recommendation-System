"""Every public function refuses an input that does not convert to real float64 values with
the error the specification documents, ValueError, and never with a TypeError, an
OverflowError or an AttributeError from inside NumPy or Python (SPEC, Section 6). The exact
reference `lower_cvar_exact` is the documented exception: it takes integers and fractions only
and raises TypeError for anything else."""

import numpy as np
import pytest

from tailsvm import rankers, risk
from tailsvm.conformal import ConformalRiskControl, exposure, observed_minus_catalogue, risk_floor
from tailsvm.cvar_svm import CVaRSVM, certify_exact, upper_cvar
from tailsvm.ordinal import OrdinalSVM, ThresholdSVM

L, P = [1.0, 2.0, 3.0], [[0.2, 0.3, 0.5]]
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
        # risk_floor takes any positive integer count, however large
        if (name, label) != ("risk_floor, n", "integer beyond float range"):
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
        if (name, label) == ("risk_floor, n", "integer beyond float range"):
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
