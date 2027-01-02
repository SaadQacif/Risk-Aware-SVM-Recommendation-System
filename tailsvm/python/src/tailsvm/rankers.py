# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Ranking scores from predictive distributions; higher is better.

mean:     E[X]
cvar:     lower-tail CVaR_alpha, ranked lexicographically: CVaR first, then the mean among ties.
          By default the ranks are those of the exact pairs (CVaR_alpha(p*), E[p*]) of the rows:
          computed CVaRs further apart than twice the proven rounding bound are ordered as
          computed, and rows whose computed CVaRs are closer are compared in exact rational
          arithmetic. With `tie_tol` > 0, computed CVaRs in the same cell of the grid of spacing
          tie_tol tie instead (see `lexicographic`)
dislike:  -P(X <= cut); ranking by it minimises the expected number of disliked items in a
          top-k list, with no assumption on dependence between items (docs/theory.md,
          Proposition 10)
penalty:  E[X] - lam * P(X <= cut), a Lagrangian relaxation of maximising the mean subject to a
          bound on expected dislikes

If every distribution is a shift of one shape, F_i(v_j) = Psi((theta_j - m_i)/s) with the
thresholds theta and the scale s shared by all items, all of these preserve the stochastic order
of the items (Proposition 8): none reverses the ranking by the mean. `dislike` ties every item
when the cut is below the lowest level or not below the highest one.

A strict order of computed CVaRs is the order of the exact CVaRs of the rows when the computed
gap exceeds twice `tailsvm.risk.cvar_rounding_bound` (docs/theory.md, Theorem 19); the cvar
ranker decides every closer pair exactly (the corollary to Theorem 19).
"""

from __future__ import annotations

import math
import numbers
from fractions import Fraction
from functools import cmp_to_key

import numpy as np
from numpy.typing import ArrayLike

from .risk import (
    _NOT_REAL,
    _check,
    _check_alpha,
    _cvar_of_normalised,
    _dyadic,
    _exact_key,
    _float_array,
    _float_up,
    _mean_of_normalised,
    _real_scalar,
    _scale,
    cvar_rounding_bound,
    lower_cvar,
    mean,
    prob_at_most,
)

_U = 2.0**-53
_ETA = 2.0**-1074


def _grid_cells(p: np.ndarray, tol: float) -> np.ndarray:
    """The exact cells floor(x / tol + 1/2) of the finite values of p, and the infinite values
    themselves, as a float array when every cell is below 2^53 in size and as an object array
    of Python ints and infinities otherwise.

    The float value t = fl(fl(x / tol) + 1/2) is within E = 4u(|t| + 1) + eta of x / tol + 1/2
    (docs/theory.md, the corollary to Theorem 19). When t is further than E from every integer,
    floor(t) is the exact cell; every other finite value is evaluated in rational arithmetic.
    A value of t that is 2^52 or more in size is an integer, so it is never further than E from
    one, and a finite tol is the only kind that leaves any value to evaluate: with tol = inf,
    t = 1/2 for every finite x."""
    finite = np.isfinite(p)
    with np.errstate(over="ignore", invalid="ignore"):
        t = p / tol + 0.5
        f = np.floor(t)
        margin = 4 * _U * (np.abs(t) + 1) + _ETA
        sure = finite & (t - f > margin) & (f + 1 - t > margin)
    cells: np.ndarray = np.where(finite, f, p)
    doubtful = np.flatnonzero(finite & ~sure)
    if len(doubtful) == 0:
        return cells
    q = Fraction(tol)
    exact = {int(i): math.floor(Fraction(float(p[i])) / q + Fraction(1, 2)) for i in doubtful}
    if all(abs(c) < 2**53 for c in exact.values()):
        for i, c in exact.items():
            cells[i] = float(c)
        return cells
    out = np.empty(len(p), dtype=object)
    for i, x in enumerate(cells.tolist()):
        out[i] = exact.get(i, int(x) if math.isfinite(x) else x)
    return out


def lexicographic(primary: ArrayLike, secondary: ArrayLike, tol: float = 0.0) -> np.ndarray:
    """Dense rank (integers from 1, higher is better) of the pairs (primary, secondary) in
    lexicographic order.

    With tol = 0, primary values tie only when equal, so a strict order of the primary values
    is never reversed by the secondary key. With tol > 0, each finite primary value x is first
    mapped to its cell floor(x / tol + 1/2), computed exactly, and an infinite value is its own
    cell; values in one cell tie. Two values that differ by more than tol are then in different
    cells and are never reversed, whatever their size, and two values within tol of each other
    may tie or not. Values must not be NaN. tol is converted to a float64 before it is checked.
    """
    message = "primary and secondary must be 1-d arrays of the same length"
    p, s = _float_array(primary, message), _float_array(secondary, message)
    if p.ndim != 1 or p.shape != s.shape:
        raise ValueError("primary and secondary must be 1-d arrays of the same length")
    if np.isnan(p).any() or np.isnan(s).any():
        raise ValueError("ranking keys must not be NaN")
    tol = _real_scalar(tol, "tol must be non-negative")
    if np.isnan(tol) or tol < 0:
        raise ValueError("tol must be non-negative")
    s = s + 0.0  # -0.0 and 0.0 are the same key
    if tol > 0:
        cells = _grid_cells(p, tol)
        if cells.dtype == object:  # cells beyond 2^53: rank the exact integers in Python
            order_list = sorted(range(len(p)), key=lambda i: (cells[i], s[i]))
            out = np.empty(len(p), dtype=np.int64)
            current, prev = 0, None
            for i in order_list:
                key = (cells[i], s[i])
                if key != prev:
                    current, prev = current + 1, key
                out[i] = current
            return out
        p = cells
    else:
        p = p + 0.0
    order = np.lexsort((s, p))
    po, so = p[order], s[order]
    # compare neighbours directly: a difference would be NaN for two equal infinite keys
    new = np.r_[True, (po[1:] != po[:-1]) | (so[1:] != so[:-1])]
    out = np.empty(len(p), dtype=np.int64)
    out[order] = np.cumsum(new)
    return out


def _compare_keys(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    """Sign of (CVaR, mean) of a minus that of b, lexicographically, from their exact keys: the
    common positive factors alpha and 2^1074 cancel, and S > 0."""
    (Na, Ma, Sa), (Nb, Mb, Sb) = a, b
    c = Na * Sb - Nb * Sa
    if c == 0:
        c = Ma * Sb - Mb * Sa
    return (c > 0) - (c < 0)


def _sort_exact(keys: list[tuple[int, int, int]]) -> tuple[list[int], list[bool]]:
    """Indices that sort the keys by their exact (CVaR, mean), filtered: floor(N 2^256 / S) and
    floor(M 2^256 / S) are integers that are non-decreasing in the exact CVaR and mean, so a sort
    on them is exact except inside runs of equal integers, and only those runs are compared by
    cross-multiplication. Also returns, for each sorted neighbour, whether it differs exactly."""
    qc = [(N << 256) // S for N, _, S in keys]
    qm = [(M << 256) // S for _, M, S in keys]
    perm = sorted(range(len(keys)), key=lambda t: (qc[t], qm[t]))

    def by_index(x: int, y: int) -> int:
        return _compare_keys(keys[x], keys[y])

    full = cmp_to_key(by_index)
    out: list[int] = []
    i = 0
    while i < len(perm):
        j = i + 1
        while j < len(perm) and qc[perm[j]] == qc[perm[i]]:
            j += 1
        run = perm[i:j]
        if len(run) > 1:
            N0, _, S0 = keys[run[0]]
            if any(keys[t][0] * S0 != N0 * keys[t][2] for t in run[1:]):
                run = sorted(run, key=full)  # CVaRs that differ below 2^-256: compare exactly
            else:  # one exact CVaR: the means decide, again filtered by their integers
                fixed: list[int] = []
                a = 0
                while a < len(run):
                    b = a + 1
                    while b < len(run) and qm[run[b]] == qm[run[a]]:
                        b += 1
                    fixed += sorted(run[a:b], key=full) if b - a > 1 else run[a:b]
                    a = b
                run = fixed
        out += run
        i = j
    # neighbours with different integers differ exactly; equal integers are checked exactly
    steps = [(qc[x], qm[x]) != (qc[y], qm[y]) or _compare_keys(keys[x], keys[y]) != 0
             for x, y in zip(out[1:], out[:-1], strict=True)]  # fmt: skip
    return out, steps


def _bottom_tests(levels: np.ndarray, alpha: float) -> tuple[float, float]:
    """Two floats for the CVaR ranker: T such that a normalised row with p_1 >= T has
    p*_1 >= alpha, so that its exact CVaR is v_1, and twice the rounding bound of the mean
    (Proposition 22). Both are evaluated in rational arithmetic and rounded up.

    The normalised p_1 is p*_1 (1 + phi) + e with |phi| <= gamma_K and |e| <= eta / 2 (step (i)
    of Theorem 19), so p_1 >= alpha (1 + gamma_K) + eta / 2 implies p*_1 >= alpha."""
    K = len(levels)
    u, eta = Fraction(1, 2**53), Fraction(1, 2**1074)

    def gamma(m: int) -> Fraction:
        return m * u / (1 - m * u)

    V = max(abs(Fraction(float(levels[0]))), abs(Fraction(float(levels[-1]))))
    T = _float_up(Fraction(alpha) * (1 + gamma(K)) + eta / 2)
    gap = _float_up(2 * (gamma(2 * K + 1) * V + K * eta * (V + 1)))
    return T, gap


def _compare_means(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    """The sign of E[a] - E[b] for two exact keys, by cross-multiplication."""
    c = a[1] * b[2] - b[1] * a[2]
    return (c > 0) - (c < 0)


def _compare_items(x: tuple[tuple[int, int, int], int], y: tuple[tuple[int, int, int], int]) -> int:
    return _compare_means(x[0], y[0])


_by_mean = cmp_to_key(_compare_items)


def _sort_by_mean(idx, Pn, levels, gap, key_of):
    """Indices that sort rows of equal exact CVaR by their exact means, and for each sorted
    neighbour whether the exact means differ. Computed means more than `gap` apart are in the
    order of their exact means; runs closer than that are compared exactly."""
    m = _mean_of_normalised(levels, Pn[idx])  # the bits of `mean` on the same rows
    perm = np.argsort(m, kind="stable")
    close = np.diff(m[perm]) <= gap
    steps = ~close
    if close.any():
        # runs of neighbours within the gap: [a, b) with close[a : b - 1] all true
        edges = np.diff(np.r_[False, close, False].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) + 1, strict=True):
            items = sorted(((key_of(int(idx[t])), int(t)) for t in perm[a:b]), key=_by_mean)
            perm[a:b] = [t for _, t in items]
            steps[a : b - 1] = [_compare_means(x[0], y[0]) != 0
                                for x, y in zip(items[1:], items[:-1], strict=True)]  # fmt: skip
    return perm.tolist(), steps.tolist()


def cvar_rank(levels: ArrayLike, P: ArrayLike, alpha: float) -> np.ndarray:
    """Dense rank (from 1, higher is better) of the exact pairs (CVaR_alpha(p*), E[p*]) of the
    rows of P in lexicographic order (docs/theory.md, the corollary to Theorem 19).

    The CVaRs are computed in floating point and sorted. Neighbours whose computed values differ
    by more than twice `cvar_rounding_bound` are in the order of their exact CVaRs (Theorem 19),
    so the sorted values split into groups at those gaps; inside a group of two or more rows
    the pairs are computed exactly and compared. The result is exact for every accepted input;
    the cost beyond the float pass is that of the exact evaluations, which equal rows share.

    One common case needs no exact CVaR: when every row of a group provably has
    p*_1 >= alpha, every exact CVaR is v_1, and the group is ordered by its means, again in
    floating point wherever neighbouring computed means are more than twice their rounding
    bound apart (Proposition 22) and exactly elsewhere.
    """
    a = _check_alpha(alpha)
    lv, Pn = _check(levels, P)
    raw = np.asarray(P, float)
    raw = raw[None, :] if raw.ndim == 1 else raw
    c = _cvar_of_normalised(lv, Pn, a)  # the bits of lower_cvar(levels, P, alpha)
    n = len(c)
    out = np.empty(n, dtype=np.int64)
    if n == 0:
        return out
    order = np.argsort(c, kind="stable")
    cs = c[order]
    # fl(c_{i+1} - c_i) > 2B implies the exact difference exceeds 2B, since 2B is a float and
    # rounding is monotone; the CVaRs lie in [v_1, v_K], so the difference cannot overflow
    starts = np.flatnonzero(np.r_[True, np.diff(cs) > 2 * cvar_rounding_bound(lv, a)])
    sizes = np.diff(np.r_[starts, n])
    distinct = np.ones(len(starts), dtype=np.int64)  # distinct exact pairs in each group
    local = np.zeros(n, dtype=np.int64)  # rank inside the group, from 0, in sorted position
    groups = np.flatnonzero(sizes > 1)
    if len(groups):
        first_at_least_alpha, mean_gap = _bottom_tests(lv, a)
    cache: dict[bytes, tuple[int, int, int]] = {}
    scaling: list = []  # E, the scaled levels and the scaled alpha, made on first use

    def key_of(i: int) -> tuple[int, int, int]:
        if not scaling:  # one scale for every exact key of this ranking
            members = np.concatenate([order[starts[g] : starts[g] + sizes[g]] for g in groups])
            Q = np.maximum(raw[members], 0.0) + 0.0  # -0.0 and 0.0 are the same probability
            E = max(_scale(Q.ravel()), _scale(np.array([a])))
            Ev = _scale(lv)
            scaling.extend([E, [_dyadic(float(v), Ev) for v in lv], _dyadic(a, E)])
        E, levels_q, a_q = scaling
        row = np.maximum(raw[i], 0.0) + 0.0
        key = row.tobytes()
        if key not in cache:
            q = [_dyadic(x, E) for x in row.tolist()]
            cache[key] = _exact_key(levels_q, q, a_q, E)
        return cache[key]

    for g in groups:
        lo, hi = int(starts[g]), int(starts[g]) + int(sizes[g])
        idx = order[lo:hi]
        if np.all(Pn[idx, 0] >= first_at_least_alpha):  # every exact CVaR is v_1
            perm, steps = _sort_by_mean(idx, Pn, lv, mean_gap, key_of)
        else:
            perm, steps = _sort_exact([key_of(int(i)) for i in idx])
        order[lo:hi] = order[lo:hi][perm]
        bumps = np.r_[0, np.cumsum(steps)]
        local[lo:hi] = bumps
        distinct[g] = int(bumps[-1]) + 1
    base = np.r_[0, np.cumsum(distinct)[:-1]] + 1  # rank of each group's lowest pair
    out[order] = np.repeat(base, sizes) + local
    return out


def score(levels, P, by: str = "mean", alpha: float | None = None, cut: float | None = None,
          lam: float | None = None, tie_tol: float = 0.0) -> np.ndarray:  # fmt: skip
    """One score per row of P (higher is better), for the ranker `by`:

    "mean"     E[r];
    "cvar"     the dense rank of (CVaR_alpha, E[r]) in lexicographic order, so the mean breaks
               only ties of the CVaR: with tie_tol = 0 the ranks of the exact pairs
               (`cvar_rank`), and with tie_tol > 0 those of the computed CVaRs on a grid of
               spacing tie_tol (see `lexicographic`);
    "dislike"  -P(r <= cut), which minimises the expected number of dislikes in a top-k list;
    "penalty"  E[r] - lam * P(r <= cut), with lam finite and non-negative.

    Raises ValueError for an unknown ranker or a missing or invalid parameter."""
    if not isinstance(by, str):
        raise ValueError(f"unknown ranker {by!r}")
    if by == "mean":
        return mean(levels, P)
    if by == "cvar":
        if alpha is None:
            raise ValueError("cvar needs alpha")
        tie_tol = _real_scalar(tie_tol, "tie_tol must be non-negative")  # converted first
        if np.isnan(tie_tol) or tie_tol < 0:
            raise ValueError("tie_tol must be non-negative")
        if tie_tol == 0:
            return cvar_rank(levels, P, alpha)
        return lexicographic(lower_cvar(levels, P, alpha), mean(levels, P), tie_tol)
    if by == "dislike":
        if cut is None:
            raise ValueError("dislike needs cut")
        return -prob_at_most(levels, P, cut)
    if by == "penalty":
        if cut is None or lam is None:
            raise ValueError("penalty needs cut and lam")
        lam = _real_scalar(lam, "lam must be finite and non-negative")
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and non-negative")
        return mean(levels, P) - lam * prob_at_most(levels, P, cut)
    raise ValueError(f"unknown ranker {by!r}")


def rank(levels: ArrayLike, P: ArrayLike, k: int, **kwargs) -> np.ndarray:
    """Indices of the top min(k, n) rows by `score(levels, P, **kwargs)`; ties keep the input
    order. k must be a non-negative integer."""
    real = not isinstance(k, (bool, np.bool_, *_NOT_REAL))  # a duration is a NumPy integer
    if not real or not isinstance(k, numbers.Integral) or k < 0:
        raise ValueError("k must be a non-negative integer")
    s = score(levels, P, **kwargs)
    return np.argsort(-s, kind="stable")[: int(k)]
