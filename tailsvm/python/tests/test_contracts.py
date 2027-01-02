# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Each input check and each documented output of tailsvm/SPEC.md, pinned exactly, so that a
change to a check, a message or a formula fails a test (these were found by mutation testing)."""

import math
from fractions import Fraction

import numpy as np
import pytest

from tailsvm import (
    ConformalRiskControl,
    lower_cvar_exact,
    mean,
    prob_at_most,
    rank,
    risk_floor,
    score,
)
from tailsvm.conformal import _first_true
from tailsvm.rankers import lexicographic
from tailsvm.risk import cvar_rounding_bound, lower_cvar

LEVELS = np.arange(1.0, 6.0)
U, ETA = Fraction(2) ** -53, Fraction(2) ** -1074


@pytest.mark.parametrize("K", [1, 2, 5, 40])
@pytest.mark.parametrize("alpha", [1.0, 0.2, 1e-30, 5e-324])
@pytest.mark.parametrize("scale", [1.0, 1e-200, 1e200])
def test_rounding_bound_is_the_formula_rounded_up(K, alpha, scale):
    levels = scale * np.linspace(-1.0, 2.0, K)
    spread = Fraction(float(levels[-1] - levels[0]))
    big = max(abs(Fraction(float(levels[0]))), abs(Fraction(float(levels[-1]))))
    gamma = 3 * K * U / (1 - 3 * K * U)
    exact = gamma * spread + U * big + 3 * K * ETA + 3 * K * spread * ETA / Fraction(alpha)
    got = Fraction(cvar_rounding_bound(levels, alpha))
    assert exact <= got <= exact * (1 + Fraction(2) ** -45) + ETA * 64


def test_penalty_score_is_mean_minus_lam_times_dislike():
    rng = np.random.default_rng(0)
    P = rng.random((30, 5))
    P /= P.sum(axis=1, keepdims=True)
    for lam in (0.0, 0.5, 3.0):
        want = mean(LEVELS, P) - lam * prob_at_most(LEVELS, P, 2)
        assert np.array_equal(score(LEVELS, P, by="penalty", cut=2, lam=lam), want)
    assert np.array_equal(score(LEVELS, P, by="dislike", cut=2), -prob_at_most(LEVELS, P, 2))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"by": "cvar"}, "cvar needs alpha"),
        ({"by": "dislike"}, "dislike needs cut"),
        ({"by": "penalty", "cut": 2}, "penalty needs cut and lam"),
        ({"by": "penalty", "lam": 1.0}, "penalty needs cut and lam"),
        ({"by": "penalty", "cut": 2, "lam": -0.5}, "lam must be finite and non-negative"),
        ({"by": "penalty", "cut": 2, "lam": math.inf}, "lam must be finite and non-negative"),
        ({"by": "median"}, "unknown ranker 'median'"),
    ],
)
def test_score_argument_errors(kwargs, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        score(LEVELS, np.full((2, 5), 0.2), **kwargs)


def test_rank_keeps_input_order_among_many_ties_and_returns_integers():
    P = np.tile([0.2, 0.2, 0.2, 0.2, 0.2], (1000, 1))
    P[::7] = [0.0, 0.0, 0.0, 0.0, 1.0]
    top = rank(LEVELS, P, 300)
    best = np.flatnonzero(P[:, -1] == 1.0)
    assert top[: len(best)].tolist() == best.tolist()
    assert top[len(best) :].tolist() == [i for i in range(1000) if i % 7][: 300 - len(best)]
    r = lexicographic(np.r_[0.0, 1.0], np.r_[0.0, 0.0])
    assert r.dtype.kind == "i" and r.tolist() == [1, 2]
    with pytest.raises(ValueError, match="^k must be a non-negative integer$"):
        rank(LEVELS, P, -1)


def test_the_tie_grid_is_floor_of_x_over_tol_plus_one_half():
    tol = 1.0
    x = np.array([-0.51, -0.49, 0.0, 0.49, 0.51, 1.49, 1.51])
    same = np.zeros(len(x))
    # cells: [-1.5, -0.5) [-0.5, 0.5) [0.5, 1.5) [1.5, 2.5)
    assert lexicographic(x, same, tol=tol).tolist() == [1, 2, 2, 2, 3, 3, 4]


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: lexicographic([1.0, 2.0], [1.0]), "primary and secondary must be 1-d arrays"),
        (lambda: lexicographic([[1.0]], [[1.0]]), "primary and secondary must be 1-d arrays"),
        (lambda: lexicographic([np.nan], [0.0]), "ranking keys must not be NaN"),
        (lambda: lexicographic([0.0], [np.nan]), "ranking keys must not be NaN"),
        (lambda: lexicographic([0.0], [0.0], tol=-1.0), "tol must be non-negative"),
        (lambda: lexicographic([0.0], [0.0], tol=np.nan), "tol must be non-negative"),
    ],
)
def test_lexicographic_errors(call, message):
    with pytest.raises(ValueError, match=message):
        call()


F = Fraction


@pytest.mark.parametrize(
    "levels, probs, alpha, error, message",
    [
        ([1, 2], [0.5, 0.5], F(1, 2), TypeError, "exact CVaR needs int or Fraction inputs"),
        ([1, 2], [F(1)], F(1, 2), ValueError, "2 levels but 1 probabilities"),
        ([], [], F(1, 2), ValueError, "0 levels but 0 probabilities"),
        ([1, 1], [F(1, 2), F(1, 2)], F(1, 2), ValueError, "levels must be strictly increasing"),
        ([1, 2, 2], [F(1, 3)] * 3, F(1, 2), ValueError, "levels must be strictly increasing"),
        ([1, 2], [F(1, 2), F(1, 3)], F(1, 2), ValueError, "probs must be a probability vector"),
        ([1, 2], [F(3, 2), F(-1, 2)], F(1, 2), ValueError, "probs must be a probability vector"),
        ([1, 2], [F(1, 2), F(1, 2)], F(0), ValueError, r"alpha must be in \(0, 1\]"),
        ([1, 2], [F(1, 2), F(1, 2)], F(3, 2), ValueError, r"alpha must be in \(0, 1\]"),
    ],
)
def test_exact_reference_errors(levels, probs, alpha, error, message):
    with pytest.raises(error, match=message):
        lower_cvar_exact(levels, probs, alpha)


def test_exact_reference_values():
    assert lower_cvar_exact([1], [F(1)], F(1, 3)) == 1
    assert lower_cvar_exact([0, 1, 2], [F(1, 4), F(1, 4), F(1, 2)], F(1)) == F(5, 4)
    assert lower_cvar_exact([0, 1, 2], [F(1, 4), F(1, 4), F(1, 2)], F(1, 2)) == F(1, 2)
    assert lower_cvar_exact([0, 1, 2], [F(1, 4), F(1, 4), F(1, 2)], F(3, 4)) == F(1)


def test_risk_floor_values_and_errors():
    assert risk_floor(0.3, 9, 0.5) == 0.3
    assert risk_floor(0.9, 9, 0.5) == pytest.approx(0.3)
    assert risk_floor(1.0, 1, 0.99) == pytest.approx(-0.01)
    for args in ((0.3, 0, 0.5), (0.3, 1.5, 0.5), (0.3, True, 0.5), (-0.1, 9, 0.5), (1.1, 9, 0.5),
                 (0.3, 9, 0.0), (0.3, 9, 1.0)):  # fmt: skip
        with pytest.raises(ValueError):
            risk_floor(*args)
        with pytest.raises(ValueError):
            risk_floor(*args, certified=True)


def test_the_certified_risk_floor_is_the_largest_float_not_above_the_exact_bound():
    above = 0
    for n in range(1, 120):
        for eps in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1 / 3):
            for R0 in (0.0, 0.07, 1.0):
                exact = min(F(R0), F(eps) - F(2, n + 1))
                low, near = risk_floor(R0, n, eps, certified=True), risk_floor(R0, n, eps)
                assert F(low) <= exact < F(math.nextafter(low, math.inf))
                assert near == float(exact)
                assert low in (near, math.nextafter(near, -math.inf))
                above += F(near) > exact
    assert above > 100  # the nearest float often lies above the exact bound
    zero = risk_floor(1.0, 3, 0.5, certified=True)
    assert zero == 0.0 and math.copysign(1.0, zero) == 1.0
    tiny = 2.0**-1074  # an exact bound between 0 and the smallest float, and one just below 0
    assert risk_floor(1.0, 2**1076 - 1, tiny, certified=True) == 0.0
    assert risk_floor(1.0, 2**1074 - 1, tiny, certified=True) == -tiny


def test_the_exact_search_finds_the_first_true_index_of_every_monotone_predicate():
    for n in range(0, 40):
        for k in range(0, n + 1):
            calls = []

            def pred(i, k=k, calls=calls):
                calls.append(i)
                return i >= k

            assert _first_true(pred, n) == k
            assert len(calls) <= max(1, math.ceil(math.log2(n + 1)) + 1)


def test_the_float_pass_is_right_away_from_the_boundary():
    rng = np.random.default_rng(3)
    for _ in range(50):
        P = np.round(rng.random((40, 7)), 4)
        Y = (rng.random((40, 7)) < 0.4).astype(float)
        for eps in (0.05, 0.1, 0.3, 0.6):
            crc = ConformalRiskControl(eps).fit(P, Y)
            assert not crc.exact_fallback_
            assert crc.n_ == 40
            assert crc.risk_at_zero_ == pytest.approx(Y.mean())


def test_keep_accepts_the_ends_of_the_interval_and_rejects_beyond_them():
    crc = ConformalRiskControl(0.5).fit(np.array([[0.2, 0.9]]), np.array([[0.0, 1.0]]))
    assert crc.keep(np.array([[0.0, 1.0]])).tolist() == [[True, False]]
    assert [m.tolist() for m in crc.keep([np.array([0.0, 1.0])])] == [[True, False]]
    for bad in (np.array([[1.5, 0.2]]), np.array([[-0.1, 0.2]])):
        with pytest.raises(ValueError, match=r"p_bad must lie in \[0, 1\]"):
            crc.keep(bad)
    with pytest.raises(ValueError, match="every user's p_bad must be a 1-d array"):
        crc.keep([np.array([[0.2]])])


@pytest.mark.parametrize(
    "P, Y",
    [
        (np.array([[1.5, 0.2]]), np.array([[1.0, 0.0]])),
        (np.array([[-0.1, 0.2]]), np.array([[1.0, 0.0]])),
        (np.array([[0.5, 0.2]]), np.array([[2.0, 0.0]])),
        (np.array([[0.5, 0.2]]), np.array([[1.0, 0.0, 1.0]])),
        (np.empty((0, 3)), np.empty((0, 3))),
        (np.empty((2, 0)), np.empty((2, 0))),
    ],
)
def test_matrix_inputs_to_fit_are_checked_like_ragged_ones(P, Y):
    with pytest.raises(ValueError):
        ConformalRiskControl(0.3).fit(P, Y)
    with pytest.raises(ValueError):
        ConformalRiskControl(0.3).fit(list(P), list(Y))


def test_exposure_accepts_the_ends_of_the_strictness_interval_only():
    from tailsvm import exposure

    P, Y = [np.array([0.2, 0.9])], [np.array([1.0, 1.0])]
    assert exposure(P, Y, 0.0).tolist() == [1.0]
    assert exposure(P, Y, 1.0).tolist() == [0.0]
    for lam in (-0.1, 1.1):
        with pytest.raises(ValueError, match=r"lam must be in \[0, 1\]"):
            exposure(P, Y, lam)


def test_observed_minus_catalogue_checks_its_inputs():
    from tailsvm import observed_minus_catalogue

    assert observed_minus_catalogue([0.5, 0.5, 1.0], [False, False, False], 2) == 0.0
    assert observed_minus_catalogue([0.5, 0.5, 1.0], [True, False, False], 2) == pytest.approx(
        0.5 * (0.5 - 2 / 3)
    )
    for pi, a in (([0.5, 0.5], [True, False, False]), ([0.5, 0.5, 0.5], [True, False, False])):
        with pytest.raises(ValueError, match="pi must match the catalogue and sum to m"):
            observed_minus_catalogue(pi, a, 2)


# Inputs where rounding pushes a summary past the end of its exact range, so that the clip is
# what keeps the documented range (found by search; mutation testing showed them untested).
_ROUND_UP_PROBS = (
    [1e10, 1e10 + 0.001, 1e10 + 1.001, 1e10 + 1.002],
    [[0.048384499995104725, 0.33475190198895227, 0.49820317158903993, 0.11866042642690304]],
)
_CVAR_BELOW = [3.6231334044184953, 3.8040875798603992, 8.503646726300525]


def test_clipped_summaries_stay_in_their_exact_range():
    from tailsvm import mean, prob_at_most, wasserstein1

    lv, P = _ROUND_UP_PROBS
    assert prob_at_most(lv, P, lv[-1]).tolist() == [1.0]
    hi = [1e10, 1e10 + 2e-6]
    assert mean(hi, [[0.009015856463683226, 0.9909841435363168]]).tolist() == [hi[1]]
    lo = [-7.0, -6.999999999999999, -6.999999999999998]
    assert mean(lo, [[0.5288347544876701, 0.45932684893387893, 0.011838396578450922]]).tolist() == [
        -7.0
    ]
    # the unclipped form (B) is v_3 minus a rounded sum of gaps that exceeds v_3 - v_1
    assert lower_cvar(_CVAR_BELOW, [[1.0, 0.0, 0.0]], 1e-300).tolist() == [_CVAR_BELOW[0]]
    spread = _CVAR_BELOW[-1] - _CVAR_BELOW[0]
    assert wasserstein1(_CVAR_BELOW, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]).tolist() == [spread]


def test_boundaries_of_the_input_contract_are_inclusive():
    from tailsvm import cvar_order_gap

    half = np.finfo(float).max / 2
    assert lower_cvar([0.0, half], [[0.5, 0.5]], 1.0).tolist() == [half / 2]
    with pytest.raises(ValueError):
        lower_cvar([0.0, np.nextafter(half, np.inf)], [[0.5, 0.5]], 0.5)
    assert np.isfinite(lower_cvar([0.0, 1.0], [[-1e-9, 1.0]], 0.5)).all()
    with pytest.raises(ValueError):
        lower_cvar([0.0, 1.0], [[-2e-9, 1.0]], 0.5)
    assert cvar_order_gap(0.0, 0.5) == 0.0


def test_the_rounding_bound_is_pinned_bit_for_bit():
    import json
    from pathlib import Path

    cases = json.loads((Path(__file__).parent / "vectors.json").read_text())["cvar"]
    for c in cases:
        got = cvar_rounding_bound(np.array(c["levels"], float), float(c["alpha"]))
        assert got == c["bound"], c
    tiny = np.array([0.0, 1e-320, 2e-320, 3e-320])
    assert cvar_rounding_bound(tiny, 1.0) == 13 * 5e-324  # 12 eta and a little, rounded up
    assert cvar_rounding_bound(tiny, 5e-324) == 0x11CAD * 5e-324
    assert cvar_rounding_bound(np.array([0.0, np.finfo(float).max / 2]), 5e-324) == np.inf


def test_score_passes_the_tie_tolerance_to_the_cvar_ranker():
    levels = [1.0, 2.0, 3.0]
    # A has the larger CVaR_0.5 by 2e-6 and the smaller mean
    P = [[0.5 - 1e-6, 0.5 + 1e-6, 0.0], [0.5, 0.0, 0.5]]
    assert score(levels, P, by="cvar", alpha=0.5).tolist() == [2, 1]
    # on a grid of spacing 1e-3 the CVaRs tie and the mean decides
    assert score(levels, P, by="cvar", alpha=0.5, tie_tol=1e-3).tolist() == [1, 2]


@pytest.mark.parametrize("epsilon", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_epsilon_must_lie_strictly_inside_the_unit_interval(epsilon):
    with pytest.raises(ValueError):
        ConformalRiskControl(epsilon).fit([[0.5]], [[1.0]])


def test_float_pass_needs_no_exact_search_with_unequal_candidate_counts():
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = int(rng.integers(5, 40))
        P = [np.round(rng.random(int(rng.integers(1, 9))), 4) for _ in range(n)]
        Y = [(rng.random(len(p)) < 0.4).astype(float) for p in P]
        for eps in (0.05, 0.2, 0.5):
            c = ConformalRiskControl(eps).fit(P, Y)
            assert not c.exact_fallback_
            exact = sum(
                Fraction(int((y * (1 - p > 0.0)).sum()), len(p)) for p, y in zip(P, Y, strict=True)
            )
            assert c.risk_at_zero_ == pytest.approx(float(exact / n), rel=1e-12)
    # infeasible targets are found by the float pass too
    c = ConformalRiskControl(0.05).fit([[0.5]] * 5, [[1.0]] * 5)
    assert not c.feasible_ and c.lambda_ == 1.0 and not c.exact_fallback_


def test_float_pass_inflation_is_one_over_n_plus_one():
    # bounds 3/4 R + 1/4 at the candidates 0, 0.7, 0.8, 0.9 are 1, 3/4, 1/2, 1/4, so a target
    # of 0.72 is first met at 0.8; an inflation of 1/(n+2) would pick 0.7 and need the search
    c = ConformalRiskControl(0.72).fit([[0.1], [0.2], [0.3]], [[1.0], [1.0], [1.0]])
    assert c.lambda_ == pytest.approx(0.8) and not c.exact_fallback_


def test_inputs_are_converted_to_binary64_before_use():
    # 2**53 + 1 is not a binary64 number; as a key or a level it becomes 2**53 first
    big = 2**53
    assert lexicographic(np.array([big, big + 1]), np.zeros(2)).tolist() == [1, 1]
    assert lexicographic(np.zeros(2), np.array([big, big + 1])).tolist() == [1, 1]
    with pytest.raises(ValueError, match="strictly increasing"):
        lower_cvar(np.array([big, big + 1]), [[0.5, 0.5]], 0.5)


def test_no_floating_point_warnings_at_the_extremes():
    import warnings

    from tailsvm import lower_cvar_variational

    tiny = 5e-324
    big = np.finfo(float).max
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lower_cvar([0.0, 1.0], [[0.5, 0.5]], tiny).tolist() == [0.0]
        assert lower_cvar_variational([0.0, 1.0], [[0.5, 0.5]], tiny).tolist() == [0.0]
        assert lexicographic(np.array([big, -big]), np.zeros(2), tol=tiny).tolist() == [2, 1]
        with pytest.raises(ValueError):
            lower_cvar([-big, big], [[0.5, 0.5]], 0.5)  # the spread overflows to inf
