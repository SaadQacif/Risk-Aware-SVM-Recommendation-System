"""Risk summaries of discrete rating distributions.

A predictive distribution over ratings is a probability vector over sorted rating levels
v_1 < ... < v_K. Arrays of distributions have shape (n, K), one row per (user, item) pair.

Lower-tail CVaR at level a in (0, 1] is the mean of the worst a-fraction of probability mass:

    CVaR_a = (1/a) * sum_j v_j * min(p_j, max(0, a - F_{j-1})),    F_j = p_1 + ... + p_j.

Equivalently (Rockafellar and Uryasev 2000), CVaR_a = max_c { c - E[(c - X)^+] / a }, attained at
the lower a-quantile. CVaR_1 is the mean; as a -> 0 it tends to the smallest level with positive
probability. Higher is better here, because X is a rating.

References:
    Rockafellar and Uryasev 2000, https://doi.org/10.21314/JOR.2000.038
"""

from __future__ import annotations

from fractions import Fraction
from numbers import Rational

import numpy as np


def _check(levels, P, atol: float = 1e-9):
    """Validate shapes and probabilities; entries above -atol are clipped at 0 (rounding)."""
    levels = np.asarray(levels, dtype=float)
    P = np.atleast_2d(np.asarray(P, dtype=float))
    if levels.ndim != 1 or np.any(np.diff(levels) <= 0):
        raise ValueError("levels must be strictly increasing")
    if P.shape[1] != len(levels):
        raise ValueError(f"distributions have {P.shape[1]} columns, expected {len(levels)}")
    if not np.all(np.isfinite(P)):
        raise ValueError("probabilities must be finite")
    if np.any(P < -atol) or np.any(np.abs(P.sum(axis=1) - 1.0) > atol):
        raise ValueError("each row must be a probability vector")
    return levels, np.clip(P, 0.0, None)


def mean(levels, P) -> np.ndarray:
    levels, P = _check(levels, P)
    return P @ levels


def variance(levels, P) -> np.ndarray:
    levels, P = _check(levels, P)
    m = P @ levels
    return P @ levels**2 - m**2


def prob_at_most(levels, P, t: float) -> np.ndarray:
    """P(X <= t) for each row."""
    levels, P = _check(levels, P)
    return P[:, levels <= t].sum(axis=1)


def lower_cvar(levels, P, alpha: float) -> np.ndarray:
    """Lower-tail CVaR_alpha of each row (vectorised, floating point)."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    levels, P = _check(levels, P)
    # F_{j-1} as an exclusive prefix sum; cumsum(P) - P would lose a tiny p_1 next to p_2 = 1.
    # The weights min(p_j, (alpha - F_{j-1})^+) / alpha are formed after dividing by alpha, so a
    # level alpha far below the probabilities neither underflows nor cancels.
    before = np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(P, axis=1)[:, :-1]], axis=1)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        weights = np.minimum(P / alpha, np.clip(1.0 - before / alpha, 0.0, None))
    return weights @ levels


def lower_cvar_exact(levels, probs, alpha) -> Fraction:
    """Reference implementation in exact rational arithmetic, for one distribution."""
    if not all(isinstance(x, Rational) for x in (*levels, *probs, alpha)):
        raise TypeError("exact CVaR needs int or Fraction inputs, not floats")
    if len(levels) != len(probs):
        raise ValueError(f"{len(levels)} levels but {len(probs)} probabilities")
    levels = [Fraction(v) for v in levels]
    probs = [Fraction(p) for p in probs]
    alpha = Fraction(alpha)
    if sum(probs) != 1 or any(p < 0 for p in probs):
        raise ValueError("probs must be a probability vector")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    order = sorted(range(len(levels)), key=lambda j: levels[j])
    remaining, total = alpha, Fraction(0)
    for j in order:
        take = min(probs[j], remaining)
        total += take * levels[j]
        remaining -= take
        if remaining == 0:
            break
    return total / alpha


def wasserstein1(levels, P, Q) -> np.ndarray:
    """W_1 distance between rows of P and Q on the same levels: sum_j |F_P - F_Q| * gap_j."""
    levels, P = _check(levels, P)
    _, Q = _check(levels, Q)
    gaps = np.diff(levels)
    diff = np.abs(np.cumsum(P, axis=1) - np.cumsum(Q, axis=1))[:, :-1]
    return diff @ gaps
