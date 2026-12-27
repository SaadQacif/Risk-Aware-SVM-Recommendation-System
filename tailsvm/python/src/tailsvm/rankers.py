"""Ranking scores from predictive distributions; higher is better.

mean:     E[X]
cvar:     lower-tail CVaR_alpha, ranked lexicographically (CVaR first, then the mean among exact
          ties), so a strict CVaR order is never reversed by a tie-break
dislike:  -P(X <= cut); ranking by it minimises the expected number of disliked items in a
          top-k list, with no assumption on dependence between items (docs/theory.md,
          Proposition 10)
penalty:  E[X] - lam * P(X <= cut), a Lagrangian relaxation of maximising the mean subject to a
          bound on expected dislikes

If every distribution is a shift of one shape, F_i(v_j) = Psi((theta_j - m_i)/s), all of these
order items as the mean does (Proposition 8), so a model of that form cannot rank by risk.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .risk import lower_cvar, mean, prob_at_most

_DECIMALS = 12


def lexicographic(primary: ArrayLike, secondary: ArrayLike) -> np.ndarray:
    """Dense rank, higher is better, of the pairs (primary, secondary) in lexicographic order.
    Primary values equal to 12 decimals count as tied."""
    p = np.round(np.asarray(primary, float), _DECIMALS)
    s = np.asarray(secondary, float)
    order = np.lexsort((s, p))
    new = np.r_[True, (np.diff(p[order]) != 0) | (np.diff(s[order]) != 0)]
    out = np.empty(len(p))
    out[order] = np.cumsum(new)
    return out


def score(levels, P, by: str = "mean", alpha: float | None = None, cut: float | None = None,
          lam: float | None = None) -> np.ndarray:  # fmt: skip
    if by == "mean":
        return mean(levels, P)
    if by == "cvar":
        if alpha is None:
            raise ValueError("cvar needs alpha")
        return lexicographic(lower_cvar(levels, P, alpha), mean(levels, P))
    if by == "dislike":
        if cut is None:
            raise ValueError("dislike needs cut")
        return -prob_at_most(levels, P, cut)
    if by == "penalty":
        if cut is None or lam is None:
            raise ValueError("penalty needs cut and lam")
        return mean(levels, P) - lam * prob_at_most(levels, P, cut)
    raise ValueError(f"unknown ranker {by!r}")


def rank(levels: ArrayLike, P: ArrayLike, k: int, **kwargs) -> np.ndarray:
    """Indices of the top k rows by `score(levels, P, **kwargs)`; ties keep the input order."""
    s = score(levels, P, **kwargs)
    return np.argsort(-s, kind="stable")[:k]
