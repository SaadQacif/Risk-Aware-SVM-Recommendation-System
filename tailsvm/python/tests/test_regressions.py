"""One test for every defect found in review, each first reproduced on the code it fixes."""

import math
from fractions import Fraction

import numpy as np
import pytest
from _brute import brute, exact_cvar_of_row
from sklearn.exceptions import NotFittedError

from tailsvm import (
    ConformalRiskControl,
    cvar_order_gap,
    exposure,
    lower_cvar,
    lower_cvar_variational,
    mean,
    prob_at_most,
    rank,
    risk_floor,
    score,
    wasserstein1,
)
from tailsvm.rankers import lexicographic
from tailsvm.risk import cvar_rounding_bound


def test_a_tiny_strict_cvar_gap_is_not_reversed_by_the_mean():
    # B has the strictly larger CVaR at 0.5 (4e-13 against 0) but the smaller mean; rounding the
    # CVaRs to 12 decimals tied them and let the mean put A first.
    levels = [0.0, 1.0, 2.0]
    A, B = [0.5, 0.0, 0.5], [0.5 - 2e-13, 0.5 + 2e-13, 0.0]
    c = lower_cvar(levels, [A, B], 0.5)
    assert c[1] - c[0] > 2 * cvar_rounding_bound(levels, 0.5)  # the computed order is certain
    s = score(levels, np.array([A, B]), by="cvar", alpha=0.5)
    assert s[1] > s[0]
    assert rank(levels, np.array([A, B]), 1, by="cvar", alpha=0.5).tolist() == [1]


def test_approximate_ties_are_an_explicit_grid():
    p = np.array([0.0, 4e-13, 1.0])
    s = np.array([1.0, 0.5, 0.0])
    assert lexicographic(p, s).tolist() == [1, 2, 3]
    assert lexicographic(p, s, tol=1e-12).tolist() == [2, 1, 3]  # one cell, then the mean
    # values more than tol apart keep their order under any tie-break
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    r = lexicographic(x, rng.normal(size=500), tol=0.01)
    i, j = np.nonzero(x[:, None] - x[None, :] > 0.01)
    assert np.all(r[i] > r[j])


def test_both_cvar_forms_are_exact_at_the_smallest_scales():
    # The variational form multiplied before dividing: (1e-200 * 1e-200) / 1e-200 underflowed,
    # which returned 1e-200 instead of 0.
    levels, q, a = [0.0, 1e-200], [1e-200, 1.0], 1e-200
    assert lower_cvar(levels, q, a)[0] == 0.0
    assert lower_cvar_variational(levels, q, a)[0] == 0.0
    assert exact_cvar_of_row(levels, q, a) < Fraction(cvar_rounding_bound(levels, a))


def test_huge_levels_with_an_infinite_spread_are_rejected():
    with pytest.raises(ValueError, match="spread"):
        lower_cvar([-1e308, 1e308], [0.5, 0.5], 0.5)


def test_summaries_stay_in_their_range_for_rows_summing_above_one():
    P = [[0.0, 1.0 + 9e-10], [0.5 + 4e-10, 0.5 + 4e-10]]
    assert np.all(mean([0.0, 1.0], P) <= 1.0)
    assert np.all(prob_at_most([0.0, 1.0], P, 1.0) <= 1.0)
    assert np.all(lower_cvar([0.0, 1.0], P, 1.0) <= 1.0)
    assert np.all(wasserstein1([0.0, 1.0], P, [[1.0, 0.0]] * 2) <= 1.0)
    # a row with a small negative entry stands for its clipped, renormalised version
    assert mean([0.0, 1.0], [[-5e-10, 1.0 + 5e-10]])[0] == 1.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: prob_at_most([0, 1], [0.5, 0.5], float("nan")),
        lambda: cvar_order_gap(float("nan"), 0.5),
        lambda: cvar_order_gap(-1.0, 0.5),
        lambda: lower_cvar([0, 1], [0.5, 0.5], float("nan")),
        lambda: lexicographic([float("nan"), 1.0], [0.0, 0.0]),
        lambda: lexicographic([1.0, 2.0], [0.0]),
        lambda: lexicographic([1.0], [0.0], tol=-1.0),
        lambda: score([0, 1], [[0.5, 0.5]], by="penalty", cut=0, lam=float("nan")),
        lambda: exposure([[0.5]], [[1.0]], float("nan")),
        lambda: risk_floor(0.5, 0, 0.1),
        lambda: ConformalRiskControl(float("nan")),
    ],
)
def test_invalid_arguments_raise(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("k", [-1, 1.5, True, "2"])
def test_rank_needs_a_non_negative_integer_k(k):
    with pytest.raises(ValueError):
        rank([0, 1], np.array([[0.5, 0.5], [1, 0]]), k)


def test_rank_with_k_at_or_above_n_returns_every_row():
    P = np.array([[0.5, 0.5], [1, 0], [0, 1]])
    assert sorted(rank([0, 1], P, 10).tolist()) == [0, 1, 2]
    assert rank([0, 1], P, 0).tolist() == []


def test_empty_batches_give_empty_results():
    E = np.empty((0, 3))
    for f in (lambda: lower_cvar([0, 1, 2], E, 0.3), lambda: mean([0, 1, 2], E),
              lambda: lower_cvar_variational([0, 1, 2], E, 0.3)):  # fmt: skip
        assert f().shape == (0,)


def test_keep_checks_its_input_even_when_nothing_is_kept():
    # eps < 1/(n+1): lam = 1, and 1 - p > 1 held for p = -0.5, which was kept
    crc = ConformalRiskControl(0.01).fit(np.full((5, 3), 0.5), np.ones((5, 3)))
    assert not crc.feasible_ and crc.lambda_ == 1.0
    with pytest.raises(ValueError):
        crc.keep(np.array([[-0.5, 0.2, 0.3]]))
    with pytest.raises(ValueError):
        crc.keep([np.array([0.2, 1.5])])
    assert not crc.keep(np.array([[0.0, 0.2, 1.0]])).any()


def test_keep_before_fit_raises_not_fitted():
    with pytest.raises(NotFittedError):
        ConformalRiskControl(0.1).keep(np.array([[0.5]]))


def test_the_conformal_condition_is_decided_exactly_at_the_float_boundary():
    # 1 user, 3 disliked candidates, eps = fl(2/3) < 2/3: keeping one disliked candidate gives
    # 1/2 * 1/3 + 1/2 = 2/3 > eps, but the float pass said <= eps and kept it.
    P, Y = np.array([[0.1, 0.4, 0.7]]), np.ones((1, 3))
    eps = float(Fraction(2, 3))
    assert Fraction(eps) < Fraction(2, 3)
    crc = ConformalRiskControl(eps).fit(P, Y)
    assert crc.exact_fallback_
    assert (crc.lambda_, crc.feasible_) == brute(P, Y, eps)
    assert crc.keep(P).sum() == 0


def test_conformal_matches_brute_force_on_every_boundary_case():
    rng = np.random.default_rng(1)
    fallbacks = 0
    for n in range(1, 13):
        for m in range(1, 5):
            for c in range(n * m + 1):
                target = Fraction(n, n + 1) * Fraction(c, n * m) + Fraction(1, n + 1)
                if not target < 1:
                    continue
                eps = float(target)
                P = rng.permutation(n * m).reshape(n, m) / (n * m) + 1 / (4 * n * m)
                Y = np.ones((n, m))
                crc = ConformalRiskControl(eps).fit(P, Y)
                fallbacks += crc.exact_fallback_
                assert (crc.lambda_, crc.feasible_) == brute(P, Y, eps)
    assert fallbacks > 0  # the float pass alone would have been wrong in these cases


def test_rounding_bound_holds_on_adversarial_rows():
    rng = np.random.default_rng(2)
    cases = [
        ([0.0, 1e-200], [1e-200, 1.0], 1e-200),
        ([-1.0, 1.0], [1 - 2.0**-60, 2.0**-60], 2.0**-61),
        ([1e300, 1e300 * (1 + 2.0**-50)], [0.5, 0.5], 0.5),
        ([-1e150, 0.0, 1e150], [1e-300, 0.5, 0.5 - 1e-300], 1e-300),
        ([0.0, 1.0], [5e-324, 1.0], 5e-324),
        ([0.0, 1.0, 2.0], [1 / 3, 1 / 3, 1 / 3], 1 / 3),
    ]
    for _ in range(300):
        K = int(rng.integers(1, 12))
        levels = np.sort(rng.choice([-1, 1], K) * 10.0 ** rng.uniform(-300, 300, K))
        levels = np.unique(levels)
        if len(levels) > 1 and not np.isfinite(levels[-1] - levels[0]):
            continue
        q = rng.random(len(levels)) ** rng.uniform(1, 60)
        q = q / q.sum()
        a = float(10.0 ** -rng.uniform(0, 300)) if rng.random() < 0.5 else float(rng.random())
        cases.append((levels.tolist(), q.tolist(), a or 1.0))
    for levels, q, a in cases:
        exact = exact_cvar_of_row(levels, q, a)
        b = cvar_rounding_bound(levels, a)
        if not math.isfinite(b):  # (v_K - v_1) / alpha overflows: the bound says nothing
            continue
        bound = Fraction(b)
        assert abs(Fraction(float(lower_cvar(levels, q, a)[0])) - exact) <= bound
        assert abs(Fraction(float(lower_cvar_variational(levels, q, a)[0])) - exact) <= 2 * bound


def test_rounding_bound_is_finite_and_small_in_ordinary_use():
    b = cvar_rounding_bound([1, 2, 3, 4, 5], 0.2)
    assert 0 < b < 1e-14 and math.isfinite(b)


def test_equal_infinite_ranking_keys_tie():
    # found in an independent check of 0.2.0 before release: inf - inf is NaN, so a tie test
    # by differences never saw two equal infinite keys as equal
    inf = np.inf
    assert lexicographic([inf, inf, 0, -inf, -inf], [1, 1, 0, 2, 2]).tolist() == [3, 3, 2, 1, 1]
    assert lexicographic([0, 0, 1], [inf, inf, -inf]).tolist() == [1, 1, 2]
    # with a grid, x / tol overflows to inf for both keys, which then share a cell
    assert lexicographic([1e300, 1.0000001e300, 0.0], [0, 0, 0], tol=1e-10).tolist() == [2, 2, 1]


def test_certify_and_hinge_losses_refuse_labels_outside_the_classes():
    pytest.importorskip("cvxpy")
    from tailsvm import CVaRSVM

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = np.where(X[:, 0] > 0, "pos", "neg")
    m = CVaRSVM(alpha=0.5, C=1.0).fit(X, y)
    bad, missing = y.astype(object), y.astype(object)
    bad[3], missing[-1] = "other", np.nan
    for labels in (bad, missing, y[:-1], y.reshape(-1, 1)):
        with pytest.raises(ValueError):
            m.certify(X, labels)
        with pytest.raises(ValueError):
            m.hinge_losses(X, labels)
    assert m.certify(X, y).certifies(1e-5)
