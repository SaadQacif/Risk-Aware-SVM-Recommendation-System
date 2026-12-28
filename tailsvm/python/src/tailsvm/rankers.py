"""Ranking scores from predictive distributions; higher is better.

mean:     E[X]
cvar:     lower-tail CVaR_alpha, ranked lexicographically: CVaR first, then the mean among ties.
          By default two computed CVaRs tie only when they are equal, so the mean never
          reverses a strict order of the computed CVaRs. With `tie_tol` > 0, CVaRs in the same
          cell of the grid of spacing tie_tol tie (see `lexicographic`)
dislike:  -P(X <= cut); ranking by it minimises the expected number of disliked items in a
          top-k list, with no assumption on dependence between items (docs/theory.md,
          Proposition 10)
penalty:  E[X] - lam * P(X <= cut), a Lagrangian relaxation of maximising the mean subject to a
          bound on expected dislikes

If every distribution is a shift of one shape, F_i(v_j) = Psi((theta_j - m_i)/s), all of these
order items as the mean does (Proposition 8), so a model of that form cannot rank by risk.

A strict order of computed CVaRs is the order of the exact CVaRs of the rows when the computed
gap exceeds twice `tailsvm.risk.cvar_rounding_bound` (docs/theory.md, Theorem 19).
"""

from __future__ import annotations

import numbers

import numpy as np
from numpy.typing import ArrayLike

from .risk import lower_cvar, mean, prob_at_most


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
        with np.errstate(over="ignore"):
            p = np.floor(p / tol + 0.5)
    order = np.lexsort((s, p))
    po, so = p[order], s[order]
    # compare neighbours directly: a difference would be NaN for two equal infinite keys
    new = np.r_[True, (po[1:] != po[:-1]) | (so[1:] != so[:-1])]
    out = np.empty(len(p), dtype=np.int64)
    out[order] = np.cumsum(new)
    return out


def score(levels, P, by: str = "mean", alpha: float | None = None, cut: float | None = None,
          lam: float | None = None, tie_tol: float = 0.0) -> np.ndarray:  # fmt: skip
    """One score per row of P (higher is better), for the ranker `by`:

    "mean"     E[r];
    "cvar"     the dense rank of (CVaR_alpha, E[r]) in lexicographic order, so the mean breaks
               only ties of the CVaR (exact ties, or cells of width tie_tol when tie_tol > 0;
               see `lexicographic`);
    "dislike"  -P(r <= cut), which minimises the expected number of dislikes in a top-k list;
    "penalty"  E[r] - lam * P(r <= cut), with lam finite and non-negative.

    Raises ValueError for an unknown ranker or a missing or invalid parameter."""
    if by == "mean":
        return mean(levels, P)
    if by == "cvar":
        if alpha is None:
            raise ValueError("cvar needs alpha")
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
