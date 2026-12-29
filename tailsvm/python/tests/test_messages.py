# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Every error the core functions raise, with its exact message: the messages are part of the
interface (docs and users match on them), so a changed message is a changed interface."""

import math
import re
from fractions import Fraction

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from tailsvm import (
    ConformalRiskControl,
    cvar_order_gap,
    cvar_rank,
    exposure,
    lexicographic,
    lower_cvar,
    lower_cvar_exact,
    mean,
    observed_minus_catalogue,
    prob_at_most,
    rank,
    risk_floor,
    score,
    wasserstein1,
)
from tailsvm.conformal import _exact

L = [0.0, 1.0, 2.0]
P = [[0.2, 0.3, 0.5]]
SPREAD = "the spread of the levels, v_K - v_1, must be at most half the largest float"
ROW = "each row must be a probability vector"
ALPHA = "alpha must be in (0, 1]"
USERS = "p_bad must lie in [0, 1] and y_bad in {0, 1}"
FLOOR = "eps must be in (0, 1) and R0 in [0, 1]"
UNFIT = "ConformalRiskControl is not fitted; call fit first"

CASES = [
    (lambda: mean([], P), ValueError, "levels must be a non-empty 1-d array of finite values"),
    (
        lambda: mean([0.0, math.nan], P),
        ValueError,
        "levels must be a non-empty 1-d array of finite values",
    ),
    (lambda: mean([1.0, 0.0, 2.0], P), ValueError, "levels must be strictly increasing"),
    (lambda: mean([-1e308, 1e308], [[0.5, 0.5]]), ValueError, SPREAD),
    (lambda: mean(L, [[0.5, 0.5]]), ValueError, "distributions must have shape (n, 3), got (1, 2)"),
    (lambda: mean(L, [[0.5, math.nan, 0.5]]), ValueError, "probabilities must be finite"),
    (lambda: mean(L, [[0.5, 0.6, 0.5]]), ValueError, ROW),
    (lambda: mean(L, [[-0.1, 0.6, 0.5]]), ValueError, ROW),
    (lambda: lower_cvar(L, P, 0.0), ValueError, ALPHA),
    (lambda: lower_cvar(L, P, "half"), ValueError, ALPHA),
    (lambda: lower_cvar(L, P, math.nan), ValueError, ALPHA),
    (lambda: prob_at_most(L, P, math.nan), ValueError, "t must not be NaN"),
    (
        lambda: lower_cvar_exact([0, 1], [Fraction(1, 2), 0.5], Fraction(1, 2)),
        TypeError,
        "exact CVaR needs int or Fraction inputs, not floats",
    ),
    (lambda: lower_cvar_exact([0, 1], [1], 1), ValueError, "2 levels but 1 probabilities"),
    (
        lambda: lower_cvar_exact([1, 0], [Fraction(1, 2)] * 2, 1),
        ValueError,
        "levels must be strictly increasing",
    ),
    (
        lambda: lower_cvar_exact([0, 1], [Fraction(1, 2), Fraction(1, 3)], 1),
        ValueError,
        "probs must be a probability vector",
    ),
    (lambda: lower_cvar_exact([0, 1], [Fraction(1, 2)] * 2, 2), ValueError, ALPHA),
    (lambda: wasserstein1(L, P, P + P), ValueError, "P and Q must have the same shape"),
    (lambda: cvar_order_gap(-1.0, 0.5), ValueError, "error must be non-negative"),
    (
        lambda: lexicographic([1.0, 2.0], [1.0]),
        ValueError,
        "primary and secondary must be 1-d arrays of the same length",
    ),
    (lambda: lexicographic([math.nan], [1.0]), ValueError, "ranking keys must not be NaN"),
    (lambda: lexicographic([1.0], [1.0], tol=-1.0), ValueError, "tol must be non-negative"),
    (lambda: lexicographic([1.0], [1.0], tol="x"), ValueError, "tol must be non-negative"),
    (lambda: lexicographic([1.0], [1.0], tol=math.nan), ValueError, "tol must be non-negative"),
    (lambda: score(L, P, by="cvar"), ValueError, "cvar needs alpha"),
    (
        lambda: score(L, P, by="cvar", alpha=0.5, tie_tol=-1.0),
        ValueError,
        "tie_tol must be non-negative",
    ),
    (
        lambda: score(L, P, by="cvar", alpha=0.5, tie_tol=math.nan),
        ValueError,
        "tie_tol must be non-negative",
    ),
    (
        lambda: score(L, P, by="cvar", alpha=0.5, tie_tol="x"),
        ValueError,
        "tie_tol must be non-negative",
    ),
    (lambda: score(L, P, by="dislike"), ValueError, "dislike needs cut"),
    (lambda: score(L, P, by="penalty", cut=1.0), ValueError, "penalty needs cut and lam"),
    (
        lambda: score(L, P, by="penalty", cut=1.0, lam=-1.0),
        ValueError,
        "lam must be finite and non-negative",
    ),
    (
        lambda: score(L, P, by="penalty", cut=1.0, lam="x"),
        ValueError,
        "lam must be finite and non-negative",
    ),
    (lambda: score(L, P, by="median"), ValueError, "unknown ranker 'median'"),
    (lambda: rank(L, P, -1), ValueError, "k must be a non-negative integer"),
    (lambda: cvar_rank(L, P, 2.0), ValueError, ALPHA),
    (
        lambda: exposure([[0.5]], [[1.0, 0.0]], 0.5),
        ValueError,
        "p_bad and y_bad must match user by user",
    ),
    (
        lambda: exposure([[0.5], [0.5]], [[1.0]], 0.5),
        ValueError,
        "p_bad and y_bad must match user by user",
    ),
    (lambda: exposure([], [], 0.5), ValueError, "need at least one user"),
    (
        lambda: exposure([[0.5], []], [[1.0], []], 0.5),
        ValueError,
        "every user needs at least one candidate",
    ),
    (lambda: exposure([[1.5]], [[1.0]], 0.5), ValueError, USERS),
    (lambda: exposure([[0.5]], [[2.0]], 0.5), ValueError, USERS),
    (lambda: exposure([[0.5]], [[1.0]], 2.0), ValueError, "lam must be in [0, 1]"),
    (lambda: exposure([[0.5]], [[1.0]], "x"), ValueError, "lam must be in [0, 1]"),
    (lambda: risk_floor(0.5, 0, 0.1), ValueError, "n must be a positive integer"),
    (lambda: risk_floor(0.5, 10, 1.5), ValueError, FLOOR),
    (lambda: risk_floor(0.5, 10, "x"), ValueError, FLOOR),
    (lambda: risk_floor(1.5, 10, 0.1), ValueError, FLOOR),
    (lambda: risk_floor("x", 10, 0.1), ValueError, FLOOR),
    (
        lambda: observed_minus_catalogue([0.5, 0.5], [1, 0], 0),
        ValueError,
        "m must be a positive integer",
    ),
    (
        lambda: observed_minus_catalogue([0.5, 0.6], [1, 0], 1),
        ValueError,
        "pi must match the catalogue and sum to m",
    ),
    (
        lambda: observed_minus_catalogue([0.5, 0.5], [2, 0], 1),
        ValueError,
        "recommended_disliked must hold indicators in {0, 1}",
    ),
    (
        lambda: observed_minus_catalogue([1.5, -0.5], [1, 0], 1),
        ValueError,
        "each pi must be a probability in [0, 1]",
    ),
    (
        lambda: ConformalRiskControl(0.1).fit(np.zeros((0, 2)), np.zeros((0, 2))),
        ValueError,
        "p_bad and y_bad must be non-empty and of the same shape",
    ),
    (
        lambda: ConformalRiskControl(0.1).fit(np.full((2, 2), 1.5), np.zeros((2, 2))),
        ValueError,
        USERS,
    ),
    (lambda: ConformalRiskControl(1.0), ValueError, "epsilon must be in (0, 1)"),
    (lambda: ConformalRiskControl("x"), ValueError, "epsilon must be a real number in (0, 1)"),
    (lambda: ConformalRiskControl(np.int64(0)), ValueError, "epsilon must be in (0, 1)"),
    (lambda: ConformalRiskControl(0.1).keep(np.zeros((1, 1))), NotFittedError, UNFIT),
    (lambda: ConformalRiskControl(0.1).exposure([[0.5]], [[1.0]]), NotFittedError, UNFIT),
    (lambda: _exact(True), ValueError, "expected a real number"),
    (lambda: _exact(math.inf), ValueError, "expected a finite number"),
]


@pytest.mark.parametrize("call, kind, message", CASES)
def test_each_error_has_its_exact_message(call, kind, message):
    with pytest.raises(kind, match="^" + re.escape(message) + "$"):
        call()


def test_keep_checks_its_inputs_with_exact_messages():
    model = ConformalRiskControl(0.5).fit(np.array([[0.1, 0.9]]), np.array([[1.0, 0.0]]))
    with pytest.raises(ValueError, match=r"^p_bad must lie in \[0, 1\]$"):
        model.keep(np.array([[1.5, 0.5]]))
    with pytest.raises(ValueError, match=r"^every user's p_bad must be a 1-d array in \[0, 1\]$"):
        model.keep([[0.5], [[0.5]]])


def test_exact_values_at_the_edges():
    from tailsvm.risk import _float_up

    assert lower_cvar_exact([0, 1], [0, 1], 1) == 1
    assert _float_up(Fraction(1, 2)) == 0.5
    assert _float_up(Fraction(1, 3)) == math.nextafter(1 / 3, 1.0) or float(Fraction(1, 3)) >= (
        Fraction(1, 3)
    )
    assert Fraction(_float_up(Fraction(1, 3))) >= Fraction(1, 3)
    assert _float_up(Fraction(10) ** 400) == math.inf
