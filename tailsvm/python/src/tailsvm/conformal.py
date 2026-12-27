"""Conformal risk control for recommendation sets (Angelopoulos et al. 2024).

For user i with candidates j = 1..m_i, predicted dislike probabilities p_ij and dislike
indicators y_ij, the set at strictness lam in [0, 1] keeps {j : 1 - p_ij > lam} and its loss is

    L_i(lam) = (1 / m_i) * sum_j 1[1 - p_ij > lam] * y_ij,

disliked recommended items per candidate, a harmful exposure. It is not the share of disliked
items among those kept. L_i is non-increasing and right-continuous, lies in [0, 1] and is 0 at
lam = 1. Given n exchangeable calibration users,

    lam_hat = inf { lam in [0, 1] : n/(n+1) * mean_i L_i(lam) + 1/(n+1) <= eps }

gives E[L_new(lam_hat)] <= eps. The mean risk is a step function that jumps only at the values
1 - p_ij of disliked candidates, so the infimum is attained at 0 or at one of those values, and
`ConformalRiskControl` computes it exactly in O(N log N) for N candidates.

If the losses are exchangeable and every jump of the mean loss over all n + 1 users is at most
1/(n+1) (true when the dislike probabilities of disliked candidates are distinct), then
E[L_new(lam_hat)] >= E[min(R(0), eps - 2/(n+1))], with R(0) the mean loss of recommending every
candidate (docs/theory.md, Proposition 9(d); `risk_floor`). The guarantee is about the observed
loss: when the candidates are items users chose to rate, it says nothing about the catalogue
(Proposition 9(b); `observed_minus_catalogue`).

When eps < 1/(n+1) no strictness meets the condition; then lam_hat = 1, nothing is recommended,
and `feasible_` is False. A candidate with 1 - p_ij equal to lam_hat is not kept. Ties among the
probabilities of disliked candidates leave the upper bound intact but can break the lower bound
(docs/theory.md, Proposition 12).

References:
    Angelopoulos et al. 2024, https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike


def _as_users(p_bad, y_bad):
    """Lists of per-user float arrays from a matrix or from ragged lists."""
    if isinstance(p_bad, np.ndarray) and p_bad.ndim == 2:
        p_bad, y_bad = list(p_bad), list(np.asarray(y_bad))
    P = [np.asarray(p, float) for p in p_bad]
    Y = [np.asarray(y, float) for y in y_bad]
    pairs = zip(P, Y, strict=True) if len(P) == len(Y) else ()
    if len(P) != len(Y) or any(p.shape != y.shape or p.ndim != 1 for p, y in pairs):
        raise ValueError("p_bad and y_bad must match user by user")
    if len(P) == 0:
        raise ValueError("need at least one user")
    if any(len(p) == 0 for p in P):
        raise ValueError("every user needs at least one candidate")
    for p, y in zip(P, Y, strict=True):
        if not np.all((p >= 0) & (p <= 1)) or not np.all(np.isin(y, (0.0, 1.0))):
            raise ValueError("p_bad must lie in [0, 1] and y_bad in {0, 1}")
    return P, Y


def exposure(p_bad: ArrayLike, y_bad: ArrayLike, lam: float) -> np.ndarray:
    """L_i(lam) for every user."""
    P, Y = _as_users(p_bad, y_bad)
    return np.array([np.sum((1 - p > lam) * y) / len(p) for p, y in zip(P, Y, strict=True)])


def risk_floor(R0: float, n: int, eps: float) -> float:
    """min(R0, eps - 2/(n+1)): the lower bound of Proposition 9(d) for a given mean loss R0 of
    recommending every candidate, before taking the expectation over users."""
    return float(min(R0, eps - 2.0 / (n + 1)))


def observed_minus_catalogue(pi: ArrayLike, recommended_disliked: ArrayLike, m: int) -> float:
    """E[L_i(lam)] - T_i(lam) given each catalogue item's chance pi_j of being a candidate
    (summing to m) and the indicator a_j of a recommended disliked item:
    (|A| / m) * (mean of pi over A - m / |C|), Proposition 9(b)."""
    pi = np.asarray(pi, float)
    a = np.asarray(recommended_disliked, bool)
    if pi.shape != a.shape or not np.isclose(pi.sum(), m):
        raise ValueError("pi must match the catalogue and sum to m")
    if not a.any():
        return 0.0
    return float(a.sum() / m * (pi[a].mean() - m / len(pi)))


def _breakpoints(p_bad, y_bad):
    """Values 1 - p_ij of disliked candidates and their weights 1/(n m_i) in the mean risk."""
    if isinstance(p_bad, np.ndarray) and p_bad.ndim == 2 and np.ndim(y_bad) == 2:
        P, Y = np.asarray(p_bad, float), np.asarray(y_bad, float)
        if P.shape != Y.shape or P.shape[0] == 0 or P.shape[1] == 0:
            raise ValueError("p_bad and y_bad must be non-empty and of the same shape")
        if not np.all((P >= 0) & (P <= 1)) or not np.all((Y == 0) | (Y == 1)):
            raise ValueError("p_bad must lie in [0, 1] and y_bad in {0, 1}")
        n, m = P.shape
        hit = Y > 0
        return 1 - P[hit], np.full(int(hit.sum()), 1.0 / (n * m)), n
    P_list, Y_list = _as_users(p_bad, y_bad)
    n = len(P_list)
    pairs = list(zip(P_list, Y_list, strict=True))
    b = np.concatenate([1 - p[y > 0] for p, y in pairs])
    w = np.concatenate([np.full(int(y.sum()), 1.0 / (n * len(p))) for p, y in pairs])
    return b, w, n


class ConformalRiskControl:
    """Exact conformal risk control on the loss above, with bound B = 1."""

    def __init__(self, epsilon: float):
        if not 0 < epsilon < 1:
            raise ValueError("epsilon must be in (0, 1)")
        self.epsilon = epsilon

    def fit(self, p_bad: ArrayLike, y_bad: ArrayLike) -> ConformalRiskControl:
        b, w, n = _breakpoints(p_bad, y_bad)
        order = np.argsort(b)
        b, w = b[order], w[order]
        above = np.r_[np.cumsum(w[::-1])[::-1], 0.0]  # above[k] = sum of w over b[k:]
        candidates = np.unique(np.r_[0.0, b, 1.0])
        # mean risk at lam counts the breakpoints strictly above lam
        risk = above[np.searchsorted(b, candidates, side="right")]
        ok = n / (n + 1) * risk + 1 / (n + 1) <= self.epsilon
        # feasible iff eps >= 1/(n+1) (Proposition 12(a)); otherwise lam = 1 keeps nothing
        self.feasible_ = bool(ok.any())
        self.lambda_ = float(candidates[np.argmax(ok)]) if ok.any() else 1.0
        self.n_ = n
        self.risk_at_zero_ = float(risk[0])
        return self

    def keep(self, p_bad: np.ndarray | Sequence[ArrayLike]) -> list[np.ndarray] | np.ndarray:
        """Boolean masks of the candidates kept at the fitted strictness."""
        if isinstance(p_bad, np.ndarray) and p_bad.ndim == 2:
            return (1 - p_bad) > self.lambda_
        return [(1 - np.asarray(p, float)) > self.lambda_ for p in p_bad]

    def exposure(self, p_bad: ArrayLike, y_bad: ArrayLike) -> np.ndarray:
        return exposure(p_bad, y_bad, self.lambda_)
