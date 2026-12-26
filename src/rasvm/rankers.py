"""Ranking scores computed from predictive rating distributions.

Every ranker maps (levels, P) to one score per row; higher is better. Ties are handled by the
metrics (exact expectation over tie orders), so a ranker need not break them.

* mean:        E[r]
* cvar(a):     lower-tail CVaR_a of r (docs/theory.md, section 1); cvar(1) is the mean
* penalty(l):  E[r] - l * P(r <= cut), the mean with a cost for a likely dislike
* tie-broken cvar: CVaR_a + 1e-6 * E[r], which keeps CVaR's order and breaks its ties by the
  mean (for small a many items share CVaR = 1).
"""

from __future__ import annotations

import numpy as np

from .risk import lower_cvar, mean, prob_at_most

ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)
LAMBDAS = (0.5, 1.0, 2.0, 4.0)
_TIE = 1e-6


def score(name: str, levels, P, param: float | None = None, cut: float = 2.0) -> np.ndarray:
    if name == "mean":
        return mean(levels, P)
    if name == "cvar":
        return lower_cvar(levels, P, param) + _TIE * mean(levels, P)
    if name == "penalty":
        return mean(levels, P) - param * prob_at_most(levels, P, cut)
    raise ValueError(f"unknown ranker {name!r}")


def all_rankers():
    """The fixed list of (name, param) evaluated in the study."""
    return [("mean", None)] + [("cvar", a) for a in ALPHAS] + [("penalty", lam) for lam in LAMBDAS]
