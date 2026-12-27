"""Risk summaries of discrete distributions over ordered levels.

A predictive distribution is a probability vector over strictly increasing levels
v_1 < ... < v_K; an array of distributions has shape (n, K). Higher levels are better, so risk
sits in the lower tail. With F_j = p_1 + ... + p_j and F_0 = 0, the lower-tail conditional value
at risk at level a in (0, 1] is

    CVaR_a = (1/a) * sum_j v_j * min(p_j, (a - F_{j-1})^+)                         (A)
           = v_K - (1/a) * integral_{v_1}^{v_K} min(F(x), a) dx                    (B)
           = max_c { c - E[(c - X)^+] / a },  attained at the lower a-quantile.    (C)

CVaR_1 is the mean. CVaR_a is 1/a-Lipschitz in the Wasserstein-1 distance, and the constant is
attained, so for a common distribution error e the gap between two items that guarantees their
CVaR order is 2e/a, against 2e for the mean (`cvar_order_gap`). Proofs: docs/theory.md,
Theorems 1 and 2 and Corollary 3.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from numbers import Rational

import numpy as np
from numpy.typing import ArrayLike

ATOL = 1e-9


def _check(levels, P, atol: float = ATOL):
    levels = np.asarray(levels, dtype=float)
    P = np.atleast_2d(np.asarray(P, dtype=float))
    if levels.ndim != 1 or len(levels) < 1 or not np.all(np.isfinite(levels)):
        raise ValueError("levels must be a non-empty 1-d array of finite values")
    if np.any(np.diff(levels) <= 0):
        raise ValueError("levels must be strictly increasing")
    if P.ndim != 2 or P.shape[1] != len(levels):
        raise ValueError(f"distributions must have shape (n, {len(levels)}), got {P.shape}")
    if not np.all(np.isfinite(P)):
        raise ValueError("probabilities must be finite")
    if np.any(P < -atol) or np.any(np.abs(P.sum(axis=1) - 1.0) > atol):
        raise ValueError("each row must be a probability vector")
    return levels, np.clip(P, 0.0, None)


def _check_alpha(alpha) -> None:
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")


def mean(levels: ArrayLike, P: ArrayLike) -> np.ndarray:
    """E[X] for each row."""
    levels, P = _check(levels, P)
    return P @ levels


def prob_at_most(levels: ArrayLike, P: ArrayLike, t: float) -> np.ndarray:
    """P(X <= t) for each row."""
    levels, P = _check(levels, P)
    return P[:, levels <= t].sum(axis=1)


def lower_cvar(levels: ArrayLike, P: ArrayLike, alpha: float) -> np.ndarray:
    """Lower-tail CVaR_alpha of each row, by form (A)."""
    _check_alpha(alpha)
    levels, P = _check(levels, P)
    # F_{j-1} as an exclusive prefix sum; cumsum(P) - P would lose a tiny p_1 next to p_2 = 1.
    # The weights min(p_j, (alpha - F_{j-1})^+) / alpha are formed after dividing by alpha, so a
    # level alpha far below the probabilities neither underflows nor cancels.
    before = np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(P, axis=1)[:, :-1]], axis=1)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        weights = np.minimum(P / alpha, np.clip(1.0 - before / alpha, 0.0, None))
    return weights @ levels


def lower_cvar_variational(levels: ArrayLike, P: ArrayLike, alpha: float) -> np.ndarray:
    """Lower-tail CVaR_alpha of each row, by the variational form (C).

    The objective c - E[(c - X)^+]/alpha is concave and piecewise linear in c with kinks at the
    levels, so its maximum is attained at a level; the maximum over the levels is returned.
    """
    _check_alpha(alpha)
    levels, P = _check(levels, P)
    shortfall = np.maximum(levels[:, None] - levels[None, :], 0.0)  # [c, j] = (c_c - v_j)^+
    with np.errstate(over="ignore"):  # a tiny alpha sends far levels to -inf, never the maximum
        values = levels[None, :] - (P @ shortfall.T) / alpha  # [i, c]
    return values.max(axis=1)


def lower_cvar_exact(
    levels: Sequence[Rational], probs: Sequence[Rational], alpha: Rational
) -> Fraction:
    """Form (A) in exact rational arithmetic for one distribution (a reference implementation)."""
    if not all(isinstance(x, Rational) for x in (*levels, *probs, alpha)):
        raise TypeError("exact CVaR needs int or Fraction inputs, not floats")
    if len(levels) != len(probs):
        raise ValueError(f"{len(levels)} levels but {len(probs)} probabilities")
    vs = [Fraction(int(x.numerator), int(x.denominator)) for x in levels]
    ps = [Fraction(int(x.numerator), int(x.denominator)) for x in probs]
    a = Fraction(int(alpha.numerator), int(alpha.denominator))
    if any(hi <= lo for lo, hi in zip(vs, vs[1:], strict=False)):
        raise ValueError("levels must be strictly increasing")
    if sum(ps) != 1 or any(q < 0 for q in ps):
        raise ValueError("probs must be a probability vector")
    _check_alpha(a)
    remaining, total = a, Fraction(0)
    for v, q in zip(vs, ps, strict=True):
        take = min(q, remaining)
        total += take * v
        remaining -= take
        if remaining == 0:
            break
    return total / a


def wasserstein1(levels: ArrayLike, P: ArrayLike, Q: ArrayLike) -> np.ndarray:
    """W_1 between matching rows of P and Q on the same levels:
    sum_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|."""
    levels, P = _check(levels, P)
    _, Q = _check(levels, Q)
    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape")
    gaps = np.diff(levels)
    return np.abs(np.cumsum(P, axis=1)[:, :-1] - np.cumsum(Q, axis=1)[:, :-1]) @ gaps


def cvar_order_gap(error: float, alpha: float) -> float:
    """Gap in true CVaR_alpha above which predictions within W_1 distance `error` of the truth
    are guaranteed to order two items correctly: 2 * error / alpha (sufficient, not necessary)."""
    _check_alpha(alpha)
    if error < 0:
        raise ValueError("error must be non-negative")
    return 2.0 * error / alpha
