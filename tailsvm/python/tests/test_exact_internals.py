# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Direct tests of the exact helpers behind the rankers: the grid cells, the filtered exact
sort and its comparison, checked against rational arithmetic on inputs built to sit at the
places where a float shortcut or an integer filter could go wrong."""

import math
from fractions import Fraction

import numpy as np
import pytest

from tailsvm import cvar_rank, lexicographic, rankers, score
from tailsvm.rankers import _compare_keys, _grid_cells, _sort_exact


def exact_cell(x, tol):
    if not math.isfinite(x):
        return x
    return math.floor(Fraction(x) / Fraction(tol) + Fraction(1, 2))


def boundary_values(rng, tol, n):
    """Values within a few ulps of the cell boundaries (k - 1/2) tol, on both sides."""
    k = rng.integers(-(10**6), 10**6, n).astype(float)
    base = (k - 0.5) * tol
    steps = rng.integers(-3, 4, n)
    out = base.copy()
    for i, s in enumerate(steps):
        for _ in range(abs(int(s))):
            out[i] = np.nextafter(out[i], math.copysign(math.inf, s))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_grid_cells_are_the_exact_cells(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        tol = float(10.0 ** rng.uniform(-300, 300)) * float(rng.uniform(1, 2))
        x = np.r_[boundary_values(rng, tol, 30), rng.normal(size=10) * tol * 1e3]
        cells = _grid_cells(x, tol)
        assert cells.dtype == float
        assert [int(c) for c in cells] == [exact_cell(v, tol) for v in x]


def test_one_doubtful_value_among_sure_ones_is_corrected():
    tol = 0.1
    x = np.array([0.31, -0.72, 0.05, 1.04])  # 0.05 = tol / 2 in float is below it: cell 0 or 1
    cells = _grid_cells(x, tol)
    assert [int(c) for c in cells] == [exact_cell(v, tol) for v in x]
    one = np.array([0.31, np.nextafter(0.05, 1.0)])
    assert [int(c) for c in _grid_cells(one, tol)] == [exact_cell(v, tol) for v in one]


def test_values_far_from_a_boundary_take_the_float_path(monkeypatch):
    def refuse(*_):
        raise AssertionError("evaluated in rational arithmetic")

    monkeypatch.setattr(rankers, "Fraction", refuse)
    rng = np.random.default_rng(0)
    tol = 0.37
    k = np.r_[rng.integers(-(10**12), 10**12, 200), rng.integers(-5, 5, 50)].astype(float)
    x = (k + rng.uniform(0.1, 0.9, len(k)) - 0.5) * tol
    cells = _grid_cells(np.r_[x, -math.inf, math.inf], tol)
    assert np.array_equal(cells[:-2], np.floor(x / tol + 0.5))
    assert cells[-2] == -math.inf and cells[-1] == math.inf
    np.testing.assert_array_equal(_grid_cells(np.array([-1e300, 0.0, 5e-324]), math.inf), 0.0)


def test_cells_beyond_2_to_the_53_are_python_ints():
    x = np.array([1e300, 3.0, -math.inf, np.nextafter(2.5, 0.0)])
    cells = _grid_cells(x, 1.0)
    assert cells.dtype == object
    assert [type(c) for c in cells] == [int, int, float, int]
    assert list(cells) == [exact_cell(v, 1.0) for v in x]


def near_keys(rng, n, S_bits):
    """Keys (N, M, S) whose CVaRs N / S and means M / S agree to far below 2^-256."""
    c0, m0 = int(rng.integers(1, 1000)), int(rng.integers(1, 1000))
    keys = []
    for _ in range(n):
        S = (1 << S_bits) + int(rng.integers(0, 1 << 20))
        N = c0 * S + int(rng.integers(-2, 3)) * int(rng.integers(0, 2))
        M = m0 * S + int(rng.integers(-2, 3))
        keys.append((N, M, S))
    # equal exact pairs on different S
    N, M, S = keys[0]
    keys.append((2 * N, 2 * M, 2 * S))
    return keys


def reference(keys):
    pairs = [(Fraction(N, S), Fraction(M, S)) for N, M, S in keys]
    order = sorted(range(len(keys)), key=lambda t: pairs[t])
    steps = [pairs[x] != pairs[y] for x, y in zip(order[1:], order[:-1], strict=True)]
    return [pairs[t] for t in order], steps, pairs


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("S_bits", [300, 600])
def test_the_filtered_sort_is_the_exact_sort(seed, S_bits):
    rng = np.random.default_rng(seed)
    keys = near_keys(rng, int(rng.integers(2, 12)), S_bits)
    rng.shuffle(keys)
    perm, steps = _sort_exact(keys)
    want, want_steps, pairs = reference(keys)
    assert sorted(perm) == list(range(len(keys)))
    assert [pairs[t] for t in perm] == want
    assert steps == want_steps


def test_the_filtered_sort_with_two_keys_in_either_order():
    S = 1 << 400
    lo, hi = (3 * S - 1, 5 * S, S), (3 * S, 5 * S - 7, S)  # CVaRs differ by 2^-400
    for keys in ([lo, hi], [hi, lo]):
        perm, steps = _sort_exact(keys)
        assert [keys[t] for t in perm] == [lo, hi] and steps == [True]
    a, b = (3 * S, 5 * S - 1, S), (3 * S, 5 * S, S)  # one CVaR, means differ by 2^-400
    for keys in ([a, b], [b, a]):
        perm, steps = _sort_exact(keys)
        assert [keys[t] for t in perm] == [a, b] and steps == [True]
    perm, steps = _sort_exact([a, (2 * a[0], 2 * a[1], 2 * S)])
    assert steps == [False]


def test_the_comparison_is_the_exact_order():
    rng = np.random.default_rng(3)
    keys = near_keys(rng, 30, 300)
    pairs = [(Fraction(N, S), Fraction(M, S)) for N, M, S in keys]
    for i in range(len(keys)):
        for j in range(len(keys)):
            want = (pairs[i] > pairs[j]) - (pairs[i] < pairs[j])
            assert _compare_keys(keys[i], keys[j]) == want


def exact_ranks(levels, P, alpha):
    pairs = []
    for row in np.asarray(P, float):
        q = [Fraction(float(x)) for x in np.maximum(row, 0.0)]
        p = [x / sum(q) for x in q]
        remaining, total = Fraction(alpha), Fraction(0)
        for v, x in zip(levels, p, strict=True):
            take = min(x, remaining)
            total += take * Fraction(float(v))
            remaining -= take
        pairs.append(
            (
                total / Fraction(alpha),
                sum(x * Fraction(float(v)) for x, v in zip(p, levels, strict=True)),
            )
        )
    distinct = sorted(set(pairs))
    return [distinct.index(x) + 1 for x in pairs]


@pytest.mark.parametrize("seed", range(10))
def test_rows_whose_exact_cvar_is_the_lowest_level_are_ranked_by_their_exact_means(seed):
    rng = np.random.default_rng(seed)
    levels = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    alpha = float(rng.choice([0.5, 0.25, 0.2, 0.1]))
    tiny = 2.0**-54
    rows = []
    for _ in range(60):
        kind = rng.integers(0, 4)
        if kind == 0:  # p_1 >= alpha, means a few ulps apart or equal
            rest = 1 - 0.5
            k = int(rng.integers(0, 4))
            rows.append([0.5, rest / 2 - k * tiny, rest / 2 + k * tiny, 0.0, 0.0])
        elif kind == 1:  # p_1 equal to alpha up to rounding: the exact test decides
            p1 = alpha * (1 + float(rng.integers(-2, 3)) * 2.0**-52)
            rows.append([p1, 1 - p1, 0.0, 0.0, 0.0])
        elif kind == 2:  # far above the lowest level
            rows.append(list(rng.dirichlet(np.ones(5))))
        else:  # p_1 well above alpha, ordinary means
            p1 = min(1.0, alpha + float(rng.uniform(0.01, 0.4)))
            w = rng.dirichlet(np.ones(4)) * (1 - p1)
            rows.append([p1, *w])
    P = np.array(rows)
    assert cvar_rank(levels, P, alpha).tolist() == exact_ranks(levels, P, alpha)


def test_the_fast_path_needs_every_row_of_a_group_above_alpha():
    levels = np.array([0.0, 1.0, 2.0])
    alpha = 0.5
    just_below = np.nextafter(0.5, 0.0)
    P = np.array([[0.5, 0.5, 0.0], [just_below, 1 - just_below, 0.0], [0.75, 0.0, 0.25]])
    assert cvar_rank(levels, P, alpha).tolist() == exact_ranks(levels, P, alpha)


def test_ranks_are_int64():
    levels = [0.0, 1.0, 2.0]
    P = [[0.2, 0.3, 0.5], [0.5, 0.0, 0.5], [0.2, 0.3, 0.5]]
    for ranks in (lexicographic([1.0, 2.0], [0.0, 0.0]), lexicographic([1.0, 2.0], [0.0, 0.0], 0.5),
                  lexicographic([1e300, 2.0], [0.0, 0.0], 1.0), cvar_rank(levels, P, 0.5),
                  score(levels, P, by="cvar", alpha=0.5)):  # fmt: skip
        assert ranks.dtype == np.int64


def test_tiny_keys_are_not_merged():
    assert lexicographic([1e-20, 2e-20, -0.0], [0.0, 0.0, 0.0]).tolist() == [2, 3, 1]


def test_tiny_secondary_keys_are_not_merged():
    assert lexicographic([1.0, 1.0, 1.0], [1e-20, 2e-20, -0.0]).tolist() == [2, 3, 1]
    assert lexicographic([1.0, 1.0], [0.0, -0.0]).tolist() == [1, 1]


def test_cells_just_above_2_to_the_53_stay_distinct():
    # neighbouring floats whose exact cells 9835104460239052 and 9835104460239053 are the same
    # float, so the cells must be kept as integers
    tol = 1.8142257405942803
    x = np.array([1.7843099673199304e16, 1.7843099673199306e16, 0.0])
    cells = _grid_cells(x, tol)
    assert cells.dtype == object
    assert list(cells) == [exact_cell(v, tol) for v in x] == [9835104460239052, 9835104460239053, 0]
    assert lexicographic(x, [0.0, 0.0, 0.0], tol).tolist() == [2, 3, 1]


def test_the_mean_comparison_sees_a_difference_of_one():
    assert rankers._compare_means((0, 1, 1), (0, 0, 1)) == 1
    assert rankers._compare_means((0, 0, 1), (0, 1, 1)) == -1
    assert rankers._compare_means((0, 2, 2), (0, 1, 1)) == 0


def test_the_comparison_sees_a_difference_of_one():
    assert _compare_keys((1, 0, 1), (0, 0, 1)) == 1
    assert _compare_keys((0, 0, 1), (1, 0, 1)) == -1
    assert _compare_keys((0, 1, 1), (0, 0, 1)) == 1
    assert _sort_exact([(1, 0, 1), (0, 0, 1)]) == ([1, 0], [True])


def test_runs_of_two_inside_one_integer_filter():
    S = 1 << 400
    # equal exact CVaRs and means 5 + 2^-400 and 5 + 2^-399, both in one 2^-256 bin
    a, b = (3 * S, 5 * S + 1, S), (3 * S, 5 * S + 2, S)
    assert _sort_exact([b, a]) == ([1, 0], [True])
    # CVaRs 3 + 2^-400 and 3 + 2^-399 in one bin, and means that sort the other way; the
    # mean of c equals the CVaR of d, so comparing means in place of CVaRs would see one CVaR
    c, d = (3 * S + 1, 3 * S + 2, S), (3 * S + 2, 2 * S, S)
    assert _sort_exact([d, c]) == ([1, 0], [True])
    assert _sort_exact([c, d]) == ([0, 1], [True])


BOTTOM = [([1.0, 2.0, 3.0, 4.0, 5.0], 0.2), ([-7.0, 0.0, 3.0], 0.5), ([0.0, 1.0], 1.0),
          ([1e-300, 1.0], 5e-324)]  # fmt: skip


@pytest.mark.parametrize("levels, alpha", BOTTOM)
def test_the_lowest_level_tests_are_the_rounded_up_exact_bounds(levels, alpha):
    K, u, eta = len(levels), Fraction(1, 2**53), Fraction(1, 2**1074)

    def gamma(m):
        return m * u / (1 - m * u)

    first = Fraction(alpha) * (1 + gamma(K)) + eta / 2
    V = max(abs(Fraction(levels[0])), abs(Fraction(levels[-1])))
    gap = 2 * (gamma(2 * K + 1) * V + K * eta * (V + 1))
    T, G = rankers._bottom_tests(np.array(levels), alpha)
    for value, exact in ((T, first), (G, gap)):
        assert Fraction(value) >= exact
        assert Fraction(math.nextafter(value, 0.0)) < exact
