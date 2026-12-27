"""Ranking scores computed from predictive rating distributions.

Every ranker maps (levels, P) to one score per row; higher is better. Ties are handled by the
metrics (exact expectation over tie orders), so a ranker need not break them.

* mean:        E[r]
* cvar(a):     lower-tail CVaR_a of r (docs/theory.md, section 1); cvar(1) is the mean
* penalty(l):  E[r] - l * P(r <= cut), the mean with a cost for a likely dislike
* cvar is ranked lexicographically: by CVaR_a first and, among exact ties, by E[r] (for small
  a many items share CVaR = 1). The score returned is the dense rank of the pair (CVaR, mean),
  so it never reverses a strict CVaR order, as an additive tie-break such as CVaR + 1e-6 E[r]
  can (audit of Dec 26, 2026).
* dislike(t):  -P(r <= t). Ranking by it minimises the expected number of dislikes in a top-k
  list (docs/theory.md, Proposition 10).
"""

from __future__ import annotations

import numpy as np

from .risk import lower_cvar, mean, prob_at_most

ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)
LAMBDAS = (0.5, 1.0, 2.0, 4.0)
_DECIMALS = 12  # CVaR values equal to 12 decimals count as tied


def lexicographic(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Dense rank (higher is better) of the pairs (primary, secondary) in lexicographic order."""
    p = np.round(np.asarray(primary, float), _DECIMALS)
    s = np.asarray(secondary, float)
    order = np.lexsort((s, p))
    new = np.r_[True, (np.diff(p[order]) != 0) | (np.diff(s[order]) != 0)]
    rank = np.empty(len(p))
    rank[order] = np.cumsum(new)
    return rank


def score(name: str, levels, P, param: float | None = None, cut: float = 2.0) -> np.ndarray:
    if name == "mean":
        return mean(levels, P)
    if name == "cvar":
        return lexicographic(lower_cvar(levels, P, param), mean(levels, P))
    if name == "penalty":
        return mean(levels, P) - param * prob_at_most(levels, P, cut)
    if name == "dislike":
        return -prob_at_most(levels, P, cut)
    raise ValueError(f"unknown ranker {name!r}")


def all_rankers():
    """The fixed list of (name, param) evaluated in the study."""
    return (
        [("mean", None)]
        + [("cvar", a) for a in ALPHAS]
        + [("penalty", lam) for lam in LAMBDAS]
        + [("dislike", None)]
    )
