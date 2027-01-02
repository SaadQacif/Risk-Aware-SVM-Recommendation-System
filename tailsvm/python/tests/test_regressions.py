# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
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
    lower_cvar_exact,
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
    # with a grid, x / tol overflows to inf for both keys, but their exact cells differ
    assert lexicographic([1e300, 1.0000001e300, 0.0], [0, 0, 0], tol=1e-10).tolist() == [2, 3, 1]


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


# Third review (Dec 28): each case below failed on 0.2.0.


def _exact_pair_rank(levels, P, alpha):
    """Dense ranks of the exact pairs (CVaR_alpha(p*), E[p*]), by sorting them."""
    lv = [Fraction(float(v)) for v in levels]
    pairs = []
    for row in np.atleast_2d(np.asarray(P, float)):
        q = [Fraction(float(x)) for x in np.maximum(row, 0.0)]
        p = [x / sum(q) for x in q]
        a = Fraction(alpha)
        terms = enumerate(zip(p, lv, strict=True))
        cvar = sum(min(x, max(a - sum(p[:j]), 0)) * v for j, (x, v) in terms) / a
        pairs.append((cvar, sum(x * v for x, v in zip(p, lv, strict=True))))
    distinct = sorted(set(pairs))
    return np.array([distinct.index(x) + 1 for x in pairs])


def test_cvar_ranking_survives_catastrophic_cancellation():
    # levels (0, 1, 1e18): A puts all mass on 1 (CVaR 1), B half on 0 (CVaR 0). Both computed
    # CVaRs round to 0, within the proven bound, and the mean then ranked B first.
    levels, P = [0.0, 1.0, 1e18], [[0, 1, 0], [0.5, 0, 0.5]]
    np.testing.assert_array_equal(lower_cvar(levels, P, 0.5), [0.0, 0.0])
    np.testing.assert_array_equal(score(levels, P, by="cvar", alpha=0.5), [2, 1])
    np.testing.assert_array_equal(score(levels, P, by="cvar", alpha=0.5),
                                  _exact_pair_rank(levels, P, 0.5))  # fmt: skip


def test_cvar_ranking_is_the_ranking_of_the_exact_pairs():
    rng = np.random.default_rng(31)
    for trial in range(200):
        K = int(rng.integers(2, 6))
        scale = 10.0 ** rng.integers(-3, 19)
        levels = np.sort(rng.choice(np.arange(-50, 50), K, replace=False)).astype(float) * scale
        if trial % 3 == 0:
            levels[-1] = levels[-2] + 1e18 * max(1.0, scale)  # cancellation in form (B)
        P = rng.dirichlet(np.ones(K), size=int(rng.integers(1, 12)))
        P[rng.random(len(P)) < 0.3] = P[0]  # exact duplicates
        if trial % 4 == 0:
            P = np.round(P, 1)
            P /= P.sum(axis=1, keepdims=True)
        alpha = float(rng.choice([0.05, 0.1, 0.3, 0.5, 1.0]))
        np.testing.assert_array_equal(score(levels, P, by="cvar", alpha=alpha),
                                      _exact_pair_rank(levels, P, alpha))  # fmt: skip


def test_certificate_radius_is_scale_safe():
    from tailsvm.cvar_svm import _sqrt_up, certify_exact

    cert = certify_exact([[0.0], [0.0]], [-1, 1], [1e155], 0.0, [0.0, 0.0], 0.5, 1.0)
    r = cert.weight_radius
    assert Fraction(r) ** 2 >= 2 * cert.gap > Fraction(math.nextafter(r, 0)) ** 2
    for x in (Fraction(10) ** 700, Fraction(1, 10**700), Fraction(3, 7 * 2**1074), Fraction(2),
              Fraction(1), Fraction(1, 4), Fraction(1, 3), Fraction(2) ** 2046):  # fmt: skip
        r = _sqrt_up(x)
        assert r == math.inf or Fraction(r) ** 2 >= x > Fraction(math.nextafter(r, 0)) ** 2
    assert _sqrt_up(Fraction(10) ** 700) == math.inf and _sqrt_up(Fraction(0)) == 0.0
    assert _sqrt_up(Fraction(1)) == 1.0 and _sqrt_up(Fraction(9, 16)) == 0.75


def test_infinite_keys_tie_with_an_infinite_tolerance():
    np.testing.assert_array_equal(
        lexicographic([np.inf, np.inf, 1.0, -np.inf], [0.0, 0.0, 0.0, 0.0], tol=np.inf),
        [3, 3, 2, 1],
    )


def test_alpha_that_rounds_to_zero_in_float64_is_refused():
    tiny = np.longdouble("1e-4000")
    if tiny == 0:
        pytest.skip("long double is float64 on this platform")
    with pytest.raises(ValueError, match="alpha"):
        lower_cvar([0.0, 1.0], [[0.5, 0.5]], tiny)
    with pytest.raises(ValueError, match="alpha"):
        cvar_rounding_bound([0.0, 1.0], tiny)


def test_conformal_takes_epsilon_of_any_float_type_exactly():
    p, y = np.array([[0.1, 0.9, 0.4]] * 9), np.array([[1, 0, 1]] * 9)
    for eps in (np.float32(0.2), np.float64(0.2), 0.2, Fraction(1, 5)):
        crc = ConformalRiskControl(eps).fit(p, y)
        assert crc.lambda_ == ConformalRiskControl(float(eps)).fit(p, y).lambda_ or isinstance(
            eps, np.float32)  # fmt: skip
    # float32(0.2) is slightly above 0.2 and is used exactly, not rounded to the float64 0.2
    assert ConformalRiskControl(np.float32(0.2)).fit(p, y).feasible_
    for bad in (np.nan, np.float32(np.inf), "0.1", True):
        with pytest.raises(ValueError):
            ConformalRiskControl(bad)


def test_upper_cvar_at_a_subnormal_alpha_is_the_largest_loss():
    from tailsvm.cvar_svm import upper_cvar

    assert upper_cvar([0.5], 5e-324) == 0.5
    assert upper_cvar([0.0, 0.25, 0.5], 5e-324) == 0.5
    assert upper_cvar([3.0, 1.0, 2.0], 0.5) == pytest.approx(8 / 3)
    for bad in ([], [np.nan], [[1.0]], [np.inf]):
        with pytest.raises(ValueError):
            upper_cvar(bad, 0.5)


def test_rounding_bound_has_no_intermediate_overflow():
    for K in (2, 5, 50):
        levels = np.linspace(-4e307, 4e307, K)
        b = cvar_rounding_bound(levels, 0.5)
        assert math.isfinite(b) and b < 1e-12 * 8e307
        # at a subnormal alpha the true bound, 3K (v_K - v_1), can exceed the largest float
        assert cvar_rounding_bound(levels, 5e-324) >= 3 * K * 8e307 or K * 8e307 > 1.7e308


def test_observed_minus_catalogue_refuses_invalid_probabilities():
    from tailsvm import observed_minus_catalogue

    with pytest.raises(ValueError, match="probability"):
        observed_minus_catalogue([2.0, -1.0], [True, False], 1)
    with pytest.raises(ValueError):
        observed_minus_catalogue([0.5, 0.5], [2, 0], 1)
    with pytest.raises(ValueError):
        observed_minus_catalogue([0.5, 0.5], [1, 0], 0)
    value = observed_minus_catalogue([0.9, 0.1], [1, 0], 1)
    assert value == pytest.approx(1 * (0.9 - 0.5))


def test_signed_zero_keys_tie_and_the_secondary_key_decides():
    np.testing.assert_array_equal(lexicographic([-0.0, 0.0], [2.0, 1.0]), [2, 1])
    np.testing.assert_array_equal(lexicographic([-0.1, 0.1], [2.0, 1.0], tol=1.0), [2, 1])


def test_cvar_rank_takes_a_single_row():
    from tailsvm import cvar_rank

    np.testing.assert_array_equal(cvar_rank([0.0, 1.0], [0.5, 0.5], 0.5), [1])
    np.testing.assert_array_equal(score([0.0, 1.0], [0.5, 0.5], by="cvar", alpha=0.5), [1])
    assert cvar_rank([0.0, 1.0], np.zeros((0, 2)), 0.5).shape == (0,)


def test_conformal_refuses_integer_and_boolean_targets():
    for bad in (np.int64(1), 0, True, np.float64(1.0)):
        with pytest.raises(ValueError):
            ConformalRiskControl(bad)


def test_observed_minus_catalogue_checks_m_and_the_shape():
    from tailsvm import observed_minus_catalogue

    for m in (1.5, True, np.float64(1.0)):
        with pytest.raises(ValueError, match="m must be"):
            observed_minus_catalogue([0.5, 0.5], [1, 0], m)
    with pytest.raises(ValueError):
        observed_minus_catalogue([[0.5, 0.5]], [[1, 0]], 1)
    with pytest.raises(ValueError, match="probability"):
        observed_minus_catalogue([1.5, 0.5], [1, 0], 2)
    # a zero inclusion probability is a valid one
    assert observed_minus_catalogue([1.0, 0.0], [1, 0], np.int64(1)) == pytest.approx(0.5)


# Roadmap review (Dec 28): each case below failed on the 0.2.1 candidate.


def test_grid_ranking_never_reverses_values_more_than_tol_apart():
    # b - a exceeds tol by about 9e-16, but the float cells floor(x / tol + 1/2) coincided and
    # the secondary key then put a first
    a, b, tol = -24.503174978190223, -21.620448510167844, 2.882726468022379
    assert Fraction(b) - Fraction(a) > Fraction(tol)
    np.testing.assert_array_equal(lexicographic([a, b], [1, 0], tol=tol), [1, 2])


def _exact_cells(p, tol):
    return [x if not math.isfinite(x) else math.floor(Fraction(x) / Fraction(tol) + Fraction(1, 2))
            for x in p]  # fmt: skip


def _rank_exact(keys):
    distinct = sorted(set(keys))
    return [distinct.index(k) + 1 for k in keys]


def test_grid_cells_are_exact_near_boundaries_and_at_every_size():
    rng = np.random.default_rng(11)
    for _ in range(400):
        tol = float(10.0 ** rng.uniform(-300, 300))
        n = int(rng.integers(2, 9))
        # values on cell boundaries, one ulp to either side, and at extreme magnitudes
        with np.errstate(over="ignore"):
            base = rng.integers(-(2**60), 2**60, size=n).astype(float) * tol + 0.5 * tol
        p = [float(np.nextafter(x, rng.choice([-np.inf, np.inf])) if rng.random() < 0.5 else x)
             for x in base]  # fmt: skip
        p = [x if math.isfinite(x) else 1e308 for x in p]
        s = rng.integers(0, 2, size=n).astype(float).tolist()
        keys = list(zip(_exact_cells(p, tol), [x + 0.0 for x in s], strict=True))
        assert lexicographic(p, s, tol=tol).tolist() == _rank_exact(keys)


def test_values_just_more_than_tol_apart_are_never_reversed():
    # a is the largest float in cell k - 1, so the float value of a / tol can round up to
    # k - 1/2 and give a the float cell k; b is the smallest float more than tol above a. Near a
    # power of two the spacing of floats changes between a / tol and b / tol, and then b / tol
    # can round down below k + 1/2, so the float cells merge although the exact ones differ.
    rng = np.random.default_rng(12)
    merged_by_float_cells = 0
    for _ in range(2000):
        tol = float(10.0 ** rng.uniform(-8, 8))
        k = int(rng.choice([-1, 1])) * 2 ** int(rng.integers(1, 30)) + int(rng.integers(-1, 2))
        half = Fraction(1, 2)
        a = (k - 0.5) * tol
        while Fraction(a) / Fraction(tol) + half >= k:
            a = float(np.nextafter(a, -np.inf))
        while Fraction(float(np.nextafter(a, np.inf))) / Fraction(tol) + half < k:
            a = float(np.nextafter(a, np.inf))
        b = a + tol
        while Fraction(b) - Fraction(a) <= Fraction(tol):
            b = float(np.nextafter(b, np.inf))
        merged_by_float_cells += math.floor(a / tol + 0.5) == math.floor(b / tol + 0.5)
        # the secondary key prefers a, so only the cells can put b first
        assert lexicographic([a, b], [1.0, 0.0], tol=tol).tolist() == [1, 2], (a, b, tol)
    assert merged_by_float_cells >= 10  # the float cells alone reverse these pairs


def test_rounding_bound_is_the_smallest_float_not_below_the_exact_expression():
    rng = np.random.default_rng(13)
    for _ in range(300):
        K = int(rng.integers(1, 12))
        scale = float(10.0 ** rng.uniform(-320, 300))
        levels = np.sort(rng.uniform(-1, 1, K)) * scale
        levels = np.unique(levels)
        alpha = float(rng.choice([1.0, 0.5, 1e-3, 1e-300, 5e-324]))
        if len(levels) == 0 or not levels[-1] - levels[0] <= np.finfo(float).max / 2:
            continue
        m, u, eta = 3 * len(levels), Fraction(1, 2**53), Fraction(1, 2**1074)
        lo, hi = Fraction(levels[0]), Fraction(levels[-1])
        exact = (m * u / (1 - m * u) * (hi - lo) + u * max(abs(lo), abs(hi))
                 + m * eta * (1 + (hi - lo) / Fraction(alpha)))  # fmt: skip
        b = cvar_rounding_bound(levels, alpha)
        if b == math.inf:
            assert exact > Fraction(np.finfo(float).max)
        else:
            assert Fraction(b) >= exact > Fraction(math.nextafter(b, -math.inf))


def test_upper_cvar_does_not_overflow_on_large_finite_losses():
    from tailsvm.cvar_svm import upper_cvar

    big = np.finfo(float).max
    assert upper_cvar([big, big, big / 2], 0.9) == pytest.approx(
        float((Fraction(big) * 2 + Fraction(big / 2) * Fraction(0.7)) / Fraction(2.7)), rel=1e-12
    )
    assert upper_cvar([big] * 10, 1.0) == big


def test_certificate_refuses_an_empty_dataset():
    from tailsvm.cvar_svm import certify_exact

    with pytest.raises(ValueError, match="at least one"):
        certify_exact(np.zeros((0, 1)), [], [1.0], 0.0, [], 0.5, 1.0)


def test_sample_counts_must_be_finite_integers():
    for n in (math.inf, math.nan, 2.5, True, "3"):
        with pytest.raises(ValueError, match="n must be"):
            risk_floor(0.1, n, 0.2)
    assert risk_floor(0.1, 4.0, 0.9) == risk_floor(0.1, np.int64(4), 0.9) == 0.1


def test_sample_counts_are_checked_before_any_rounding():
    # 2^53 + 1/2 is no integer, and its float64 value is the integer 2^53
    half = Fraction(2**54 + 1, 2)
    assert float(half).is_integer()
    with pytest.raises(ValueError, match="n must be a positive integer"):
        risk_floor(0.5, half, 0.1)
    for n in (Fraction(1, 2), Fraction(2**2000 + 1, 2), Fraction(-3), 0.0, -4.0):
        with pytest.raises(ValueError, match="n must be a positive integer"):
            risk_floor(0.5, n, 0.1)
    assert risk_floor(0.5, Fraction(8, 2), 0.1) == risk_floor(0.5, 4, 0.1)
    wide = np.longdouble(2) ** 60 + np.longdouble(0.5)
    if wide != np.longdouble(2) ** 60:  # long double is wider than float64 here
        with pytest.raises(ValueError, match="n must be a positive integer"):
            risk_floor(0.5, wide, 0.1)
    assert risk_floor(0.5, np.longdouble(4), 0.1) == risk_floor(0.5, 4, 0.1)


def test_the_lower_bound_uses_the_loss_at_strictness_zero():
    # a candidate that is certain to be disliked has score 0 and is not kept at strictness 0,
    # so the loss there is not that of recommending every candidate
    p, y = np.ones((100, 1)), np.ones((100, 1))
    crc = ConformalRiskControl(0.1).fit(p, y)
    assert crc.risk_at_zero_ == exposure(p, y, 0.0).mean() == 0.0
    assert crc.exposure(p, y).mean() == 0.0  # the realised loss
    assert risk_floor(crc.risk_at_zero_, 100, 0.1) == 0.0
    assert risk_floor(1.0, 100, 0.1) > 0.08  # the all-candidate loss gives no valid bound


def test_the_loss_at_strictness_zero_is_correctly_rounded():
    # summed in floating point, 50 times 1/50 is 1 + 2^-52, which risk_floor refuses
    crc = ConformalRiskControl(0.2).fit(np.full((50, 1), 0.5), np.ones((50, 1)))
    assert crc.risk_at_zero_ == 1.0
    assert risk_floor(crc.risk_at_zero_, 50, 0.2) == float(Fraction(0.2) - Fraction(2, 51))
    p, y = [[0.5, 0.5, 1.0], [0.5] * 7], [[1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    crc = ConformalRiskControl(0.9).fit(p, y)
    assert crc.risk_at_zero_ == float((Fraction(1, 3) + Fraction(3, 7)) / 2)


def test_distinct_probabilities_can_share_a_score_and_break_the_lower_bound():
    # one disliked candidate per user, with distinct probabilities below 2^-54: every score is
    # 1.0, so the mean loss has one jump of size 1 and the lower bound fails, as with ties
    n, eps = 50, 0.2
    p = np.array([[2.0**-60 * (i + 1) / n] for i in range(n)])
    y = np.ones((n, 1))
    assert len(np.unique(p)) == n and len(np.unique(1 - p)) == 1
    assert 1 - 0.0 == 1 - 2.0**-55
    crc = ConformalRiskControl(eps).fit(p, y)
    assert crc.lambda_ == 1.0 and crc.exposure(p, y).max() == 0.0
    assert risk_floor(crc.risk_at_zero_, n, eps) > 0.0


def test_parameters_of_wider_types_are_checked_after_conversion():
    tiny = np.longdouble("1e-4000")
    if tiny == 0:
        pytest.skip("long double is float64 on this platform")
    with pytest.raises(ValueError, match="eps"):
        risk_floor(0.1, 5, tiny)  # rounds to 0 in float64
    levels, P = [0.0, 1.0], [[0.5, 0.5], [0.4, 0.6]]
    # a tolerance that rounds to 0 is the exact ranker, as tie_tol = 0 is
    np.testing.assert_array_equal(score(levels, P, by="cvar", alpha=0.5, tie_tol=tiny),
                                  score(levels, P, by="cvar", alpha=0.5))  # fmt: skip


def test_exact_cvar_option_is_correctly_rounded():
    rng = np.random.default_rng(14)
    for _ in range(300):
        K = int(rng.integers(1, 7))
        scale = float(10.0 ** rng.uniform(-300, 300))
        levels = np.unique(np.sort(rng.uniform(-1, 1, K)) * scale)
        if not levels[-1] - levels[0] <= np.finfo(float).max / 2:
            continue
        P = rng.dirichlet(np.ones(len(levels)), size=3) * float(rng.choice([1.0, 1 + 1e-10]))
        P[1] = P[0]
        alpha = float(rng.choice([1.0, 0.37, 1e-3, 1e-200]))
        got = lower_cvar(levels, P, alpha, exact=True)
        for row, g in zip(P, got, strict=True):
            q = [Fraction(float(x)) for x in np.maximum(row, 0.0)]
            p = [x / sum(q) for x in q]
            want = lower_cvar_exact([Fraction(float(v)) for v in levels], p, Fraction(alpha))
            assert g == float(want)  # float(Fraction) is correctly rounded
    assert lower_cvar([0.0, 1.0, 1e18], [[0, 1, 0]], 0.5, exact=True)[0] == 1.0


def test_exact_ranking_of_thousands_of_tied_cvars_matches_the_rational_reference():
    rng = np.random.default_rng(15)
    P = rng.dirichlet(np.ones(5), size=3000)
    P[:, 0] = P[:, 0] * 0.5 + 0.1  # every CVaR at 0.05 is the lowest level, so all tie
    P /= P.sum(axis=1, keepdims=True)
    P[rng.random(3000) < 0.2] = P[0]  # and many rows repeat
    levels = [1.0, 2.0, 3.0, 4.0, 5.0]
    np.testing.assert_array_equal(score(levels, P, by="cvar", alpha=0.05),
                                  _exact_pair_rank(levels, P, 0.05))  # fmt: skip


def test_upper_cvar_is_correctly_rounded_at_the_largest_float_and_under_cancellation():
    # the fourth audit's counterexamples: a sum of divided terms overflowed for three copies of
    # the largest float, and 1e308 + 1 - 1e308 lost the 1 before the division
    import sys

    from tailsvm.cvar_svm import _upper_cvar_exact, upper_cvar

    big = sys.float_info.max
    assert upper_cvar([big, big, big], 1.0) == big
    assert upper_cvar([1e308, 1.0, -1e308], 1.0) == 1 / 3
    assert upper_cvar([-big, -big], 1.0) == -big
    assert upper_cvar([big, -big, 0.0], 1.0) == 0.0
    rng = np.random.default_rng(4)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        v = rng.choice([-1, 1], n) * np.exp(rng.uniform(-700, 709, n))
        a = float(rng.choice([1.0, rng.uniform(1e-3, 1.0), 2.0**-60]))
        exact = _upper_cvar_exact([Fraction(x) for x in v.tolist()], Fraction(a))
        assert upper_cvar(v, a) == float(exact)  # the float nearest the exact value


def test_parameters_are_checked_after_the_conversion_to_float64():
    # a long double C of 1e-400 is positive but is 0 in float64: the certificate would bound
    # the objective with C = 0, so it is refused, as by the estimators
    from tailsvm.cvar_svm import CVaRSVM, certify_exact
    from tailsvm.ordinal import OrdinalSVM, ThresholdSVM

    tiny = np.longdouble("1e-400")
    if float(tiny) != 0.0:
        pytest.skip("long double is float64 on this platform")
    X, s = np.array([[1.0], [-1.0]]), np.array([1.0, -1.0])
    with pytest.raises(ValueError, match="C > 0"):
        certify_exact(X, s, [0.0], 0.0, [0.0, 0.0], 0.5, tiny)
    with pytest.raises(ValueError, match="C must be"):
        CVaRSVM(C=tiny).fit(X, s)
    for model in (OrdinalSVM(C=tiny), ThresholdSVM(C=tiny)):
        with pytest.raises(ValueError, match="C must be"):
            model.fit(np.ones((4, 1)), [0, 1, 2, 1])


def test_risk_floor_is_exact_for_the_largest_integers():
    from tailsvm.conformal import risk_floor

    n = np.int64(np.iinfo(np.int64).max)  # n + 1 overflowed in int64
    assert risk_floor(0.5, n, 1e-20) == float(Fraction(1e-20) - Fraction(2, int(n) + 1))
    assert risk_floor(0.5, n, 1e-20) == -2.068404344971009e-19
    assert risk_floor(0.5, 2**64 - 1, 1e-20) == -9.842021724855045e-20
    assert risk_floor(0.5, 10**400, 0.25) == 0.25
    assert risk_floor(0.2, 10**400, 0.25) == 0.2


def test_the_rounding_bound_is_the_spread_once_3Ku_reaches_1():
    # binary64 needs more than 3e15 levels for 3Ku >= 1, so the expression is checked with the
    # unit roundoff of binary16, where 683 levels suffice (the same case as in Julia)
    from tailsvm.risk import _bound

    u, eta = Fraction(1, 2**11), Fraction(1, 2**24)
    lo, hi, a = Fraction(0), Fraction(699), Fraction(1)
    assert _bound(700, u, eta, lo, hi, a) == 699
    assert _bound(683, u, eta, lo, hi, a) == 699  # 3 * 683 = 2049 > 2^11
    below = _bound(682, u, eta, lo, hi, a)  # 3 * 682 = 2046 < 2^11
    gamma = 2046 * u / (1 - 2046 * u)
    assert below == gamma * 699 + u * 699 + 2046 * eta * 700
    m = 2**11 // 3 + 1  # the first K with 3Ku >= 1 for a u of exactly 1/(3K)
    assert _bound(m, Fraction(1, 3 * m), eta, lo, hi, a) == 699


def test_an_infinite_C_is_refused():
    from tailsvm.cvar_svm import CVaRSVM

    X, s = np.array([[1.0], [-1.0]]), np.array([1.0, -1.0])
    for C in (math.inf, np.float32("inf")):
        with pytest.raises(ValueError, match="C must be a positive finite number"):
            CVaRSVM(C=C).fit(X, s)
