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

If every distribution is a shift of one shape, F_i(v_j) = Psi((theta_j - m_i)/s), all of these
order items as the mean does (Proposition 8), so a model of that form cannot rank by risk.

A strict order of computed CVaRs is the order of the exact CVaRs of the rows when the computed
gap exceeds twice `tailsvm.risk.cvar_rounding_bound` (docs/theory.md, Theorem 19); the cvar
ranker decides every closer pair exactly (the corollary to Theorem 19).
"""

from __future__ import annotations

import numbers
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike

from .risk import (
    _check,
    _check_alpha,
    cvar_rounding_bound,
    lower_cvar,
    lower_cvar_exact,
    mean,
    prob_at_most,
)


def lexicographic(primary: ArrayLike, secondary: ArrayLike, tol: float = 0.0) -> np.ndarray:
    """Dense rank (integers from 1, higher is better) of the pairs (primary, secondary) in
    lexicographic order.

    With tol = 0, primary values tie only when equal, so a strict order of the primary values
    is never reversed by the secondary key. With tol > 0, the primary values are first mapped
    to floor(x / tol + 1/2), so values in one cell of a grid of spacing tol tie; then two values
    that differ by more than tol are never reversed, provided max |x| / tol < 2^51, and two
    values within tol of each other may be ordered either way. Values must not be NaN.
    """
    p = np.asarray(primary, float)
    s = np.asarray(secondary, float)
    if p.ndim != 1 or p.shape != s.shape:
        raise ValueError("primary and secondary must be 1-d arrays of the same length")
    if np.isnan(p).any() or np.isnan(s).any():
        raise ValueError("ranking keys must not be NaN")
    if np.isnan(tol) or tol < 0:
        raise ValueError("tol must be non-negative")
    if tol > 0:
        # a finite value goes to its cell; an infinite value is its own cell, so that equal
        # infinite keys tie for every tol, an infinite one included
        with np.errstate(over="ignore", invalid="ignore"):
            p = np.where(np.isfinite(p), np.floor(p / tol + 0.5), p)
    order = np.lexsort((s, p))
    po, so = p[order], s[order]
    # compare neighbours directly: a difference would be NaN for two equal infinite keys
    new = np.r_[True, (po[1:] != po[:-1]) | (so[1:] != so[:-1])]
    out = np.empty(len(p), dtype=np.int64)
    out[order] = np.cumsum(new)
    return out


def _exact_pair(levels: list[Fraction], row: np.ndarray, alpha: Fraction):
    """(CVaR_alpha(p*), E[p*]) in exact rational arithmetic, for p* = max(q, 0) / sum(max(q, 0))
    with q the row as given."""
    q = [Fraction(float(x)) for x in np.maximum(row, 0.0)]
    total = sum(q, Fraction(0))
    p = [x / total for x in q]
    return lower_cvar_exact(levels, p, alpha), sum((x * v for x, v in zip(p, levels, strict=True)),
                                                   Fraction(0))  # fmt: skip


def cvar_rank(levels: ArrayLike, P: ArrayLike, alpha: float) -> np.ndarray:
    """Dense rank (from 1, higher is better) of the exact pairs (CVaR_alpha(p*), E[p*]) of the
    rows of P in lexicographic order (docs/theory.md, the corollary to Theorem 19).

    The CVaRs are computed in floating point and sorted. Neighbours whose computed values differ
    by more than twice `cvar_rounding_bound` are in the order of their exact CVaRs (Theorem 19),
    so the sorted values split into groups at those gaps; inside a group of two or more rows
    the pairs are computed exactly and compared. The result is exact for every accepted input;
    the cost beyond the float pass is that of the exact evaluations, which equal rows share.
    """
    a = _check_alpha(alpha)
    lv, _ = _check(levels, P)
    raw = np.asarray(P, float)
    raw = raw[None, :] if raw.ndim == 1 else raw
    c = lower_cvar(lv, raw, a)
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
    levels_q = [Fraction(float(v)) for v in lv]
    a_q = Fraction(a)
    cache: dict[bytes, tuple[Fraction, Fraction]] = {}
    for g in np.flatnonzero(sizes > 1):
        lo, hi = int(starts[g]), int(starts[g]) + int(sizes[g])
        keys = []
        for i in order[lo:hi]:
            row = raw[i] + 0.0  # -0.0 and 0.0 are the same probability
            key = row.tobytes()
            if key not in cache:
                cache[key] = _exact_pair(levels_q, row, a_q)
            keys.append(cache[key])
        perm = sorted(range(hi - lo), key=keys.__getitem__)
        order[lo:hi] = order[lo:hi][perm]
        sorted_keys = [keys[t] for t in perm]
        bumps = np.r_[0, np.cumsum([x != y for x, y in zip(sorted_keys[1:], sorted_keys[:-1],
                                                            strict=True)])]  # fmt: skip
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
    if by == "mean":
        return mean(levels, P)
    if by == "cvar":
        if alpha is None:
            raise ValueError("cvar needs alpha")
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
        if not np.isfinite(lam) or lam < 0:
            raise ValueError("lam must be finite and non-negative")
        return mean(levels, P) - lam * prob_at_most(levels, P, cut)
    raise ValueError(f"unknown ranker {by!r}")


def rank(levels: ArrayLike, P: ArrayLike, k: int, **kwargs) -> np.ndarray:
    """Indices of the top min(k, n) rows by `score(levels, P, **kwargs)`; ties keep the input
    order. k must be a non-negative integer."""
    if isinstance(k, bool) or not isinstance(k, numbers.Integral) or k < 0:
        raise ValueError("k must be a non-negative integer")
    s = score(levels, P, **kwargs)
    return np.argsort(-s, kind="stable")[: int(k)]
