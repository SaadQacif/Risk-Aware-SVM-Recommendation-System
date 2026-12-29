# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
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
`ConformalRiskControl` finds it in O(N log N) for N candidates.

Exactness in floating point (docs/theory.md, Proposition 20). Each candidate's score is the
float s_ij = 1 - p_ij, computed once in IEEE double arithmetic, and `keep` uses the same score,
so the procedure is conformal risk control for the score function p -> fl(1 - p) and the
guarantee holds as stated, with no rounding term. The condition n/(n+1) * mean loss + 1/(n+1)
<= eps is decided in exact rational arithmetic: the mean loss times n is sum_m C_m / m, with C_m
the number of disliked candidates above the strictness among users with m candidates, and eps
is the rational value of the float given. A float pass finds the threshold and the exact test
confirms it, or a binary search with the exact test replaces it.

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

import math
import numbers
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike
from sklearn.exceptions import NotFittedError

from .risk import _NOT_REAL, _float_array, _real_scalar


def _exact(x: Any) -> Fraction:
    """The exact rational value of a real number of any binary float type, or of an int or
    Fraction. Raises ValueError for anything else, NaN and infinities included."""
    if isinstance(x, (bool, np.bool_, *_NOT_REAL)):  # a duration is a NumPy integer
        raise ValueError("expected a real number")
    if not isinstance(x, numbers.Real | np.floating | np.integer):
        raise ValueError("expected a real number")
    if isinstance(x, numbers.Rational):  # int, Fraction and the numpy integers
        return Fraction(int(x.numerator), int(x.denominator))
    try:
        num, den = cast(Any, x).as_integer_ratio()  # exact for float, float32, long double
    except (OverflowError, ValueError):
        raise ValueError("expected a finite number") from None
    return Fraction(int(num), int(den))


def _as_users(p_bad, y_bad):
    """Lists of per-user float arrays from a matrix or from ragged lists."""
    message = "p_bad and y_bad must match user by user"
    if isinstance(p_bad, np.ndarray) and p_bad.ndim == 2:
        try:  # a y_bad that is not a sequence of users, or is ragged, cannot be split by row
            y_users = list(np.asarray(y_bad))
        except (TypeError, ValueError):
            raise ValueError(message) from None
        p_bad, y_bad = list(p_bad), y_users
    try:
        P = [_float_array(p, "p_bad must lie in [0, 1] and y_bad in {0, 1}") for p in p_bad]
        Y = [_float_array(y, "p_bad must lie in [0, 1] and y_bad in {0, 1}") for y in y_bad]
    except TypeError:  # p_bad or y_bad is not a sequence of users
        raise ValueError(message) from None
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
    """L_i(lam) for every user, for a strictness lam in [0, 1], converted to float64 first."""
    lam = _real_scalar(lam, "lam must be in [0, 1]")
    if not 0 <= lam <= 1:  # also rejects NaN
        raise ValueError("lam must be in [0, 1]")
    P, Y = _as_users(p_bad, y_bad)
    return np.array([np.sum((1 - p > lam) * y) / len(p) for p, y in zip(P, Y, strict=True)])


def risk_floor(R0: float, n: int, eps: float) -> float:
    """min(R0, eps - 2/(n+1)): the lower bound of Proposition 9(d) for a given mean loss R0 of
    recommending every candidate, before taking the expectation over users, correctly rounded
    for any positive integer n."""
    integral = isinstance(n, numbers.Integral | np.integer) or (
        isinstance(n, numbers.Real | np.floating) and math.isfinite(n) and float(n).is_integer()
    )
    if isinstance(n, (bool, np.bool_, *_NOT_REAL)) or not integral or n < 1:
        raise ValueError("n must be a positive integer")
    message = "eps must be in (0, 1) and R0 in [0, 1]"
    eps, R0 = _real_scalar(eps, message), _real_scalar(R0, message)
    if not 0 < eps < 1 or not 0 <= R0 <= 1:
        raise ValueError(message)
    # in exact arithmetic on a Python integer, so n + 1 cannot overflow and the one rounding
    # is the last: the float nearest eps - 2/(n+1), or R0 when that is smaller
    floor = Fraction(eps) - Fraction(2, int(n) + 1)
    return R0 if Fraction(R0) <= floor else float(floor)


def observed_minus_catalogue(pi: ArrayLike, recommended_disliked: ArrayLike, m: int) -> float:
    """E[L_i(lam)] - T_i(lam) given each catalogue item's chance pi_j of being a candidate
    (summing to m) and the indicator a_j of a recommended disliked item:
    (|A| / m) * (mean of pi over A - m / |C|), Proposition 9(b)."""
    real = not isinstance(m, (bool, np.bool_, *_NOT_REAL))  # a duration is a NumPy integer
    if not real or not isinstance(m, numbers.Integral | np.integer) or m < 1:
        raise ValueError("m must be a positive integer")
    indicators = "recommended_disliked must hold indicators in {0, 1}"
    a = _float_array(recommended_disliked, indicators)
    if m > len(np.atleast_1d(a)):  # pi sums to m over the catalogue
        raise ValueError("pi must match the catalogue and sum to m")
    pi = _float_array(pi, "pi must match the catalogue and sum to m")
    if pi.ndim != 1 or pi.shape != a.shape or not np.isclose(pi.sum(), m):
        raise ValueError("pi must match the catalogue and sum to m")
    if not np.all(np.isin(a, (0, 1))):
        raise ValueError(indicators)
    a = a.astype(bool)
    if not np.all((pi >= 0) & (pi <= 1)):  # also rejects NaN
        raise ValueError("each pi must be a probability in [0, 1]")
    if not a.any():
        return 0.0
    return float(a.sum() / m * (pi[a].mean() - m / len(pi)))


def _breakpoints(p_bad, y_bad):
    """Scores s = fl(1 - p) of the disliked candidates, the number of candidates of the user each
    belongs to, and the number of users."""
    if isinstance(p_bad, np.ndarray) and p_bad.ndim == 2 and np.ndim(y_bad) == 2:
        message = "p_bad must lie in [0, 1] and y_bad in {0, 1}"
        P, Y = _float_array(p_bad, message), _float_array(y_bad, message)
        if P.shape != Y.shape or P.shape[0] == 0 or P.shape[1] == 0:
            raise ValueError("p_bad and y_bad must be non-empty and of the same shape")
        if not np.all((P >= 0) & (P <= 1)) or not np.all((Y == 0) | (Y == 1)):
            raise ValueError("p_bad must lie in [0, 1] and y_bad in {0, 1}")
        n, m = P.shape
        hit = Y > 0
        return 1 - P[hit], np.full(int(hit.sum()), m, dtype=np.int64), n
    P_list, Y_list = _as_users(p_bad, y_bad)
    n = len(P_list)
    pairs = list(zip(P_list, Y_list, strict=True))
    b = np.concatenate([1 - p[y > 0] for p, y in pairs])
    sizes = np.concatenate([np.full(int(y.sum()), len(p), dtype=np.int64) for p, y in pairs])
    return b, sizes, n


def _meets_target(b, sizes, n, eps: Fraction, lam: float) -> bool:
    """Exact test of n/(n+1) * R(lam) + 1/(n+1) <= eps, as n R(lam) + 1 <= eps (n + 1)."""
    above = b > lam
    counts = np.bincount(sizes[above], minlength=0) if above.any() else np.zeros(0, np.int64)
    nR = sum((Fraction(int(c), int(m)) for m, c in enumerate(counts) if c), Fraction(0))
    return nR + 1 <= eps * (n + 1)


def _first_true(pred, n: int) -> int:
    """The smallest i in [0, n) with pred(i), for a predicate that is False and then True; n if
    there is none. Binary search: O(log n) calls."""
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


class ConformalRiskControl:
    """Exact conformal risk control on the loss above, with bound B = 1.

    After `fit`: `lambda_` is the strictness, `feasible_` whether some strictness in [0, 1]
    meets the target (it does exactly when eps >= 1/(n+1)), `n_` the number of calibration
    users, `risk_at_zero_` the mean loss of recommending every candidate, and `exact_fallback_`
    whether the float pass missed the exact threshold and the exact search replaced it.
    """

    def __init__(self, epsilon: float):
        try:
            exact = _exact(epsilon)
        except ValueError:
            raise ValueError("epsilon must be a real number in (0, 1)") from None
        if not 0 < exact < 1:
            raise ValueError("epsilon must be in (0, 1)")
        self.epsilon = epsilon

    def fit(self, p_bad: ArrayLike, y_bad: ArrayLike) -> ConformalRiskControl:
        b, sizes, n = _breakpoints(p_bad, y_bad)
        order = np.argsort(b, kind="stable")
        b, sizes = b[order], sizes[order]
        w = 1.0 / (n * sizes)
        above = np.r_[np.cumsum(w[::-1])[::-1], 0.0]  # above[k] = sum of w over b[k:]
        candidates = np.unique(np.r_[0.0, b, 1.0])
        # mean risk at lam counts the breakpoints strictly above lam
        risk = above[np.searchsorted(b, candidates, side="right")]
        eps = _exact(self.epsilon)  # the value given, in any float type, exactly
        # a float pass to find the threshold; the exact test below decides it
        ok = n / (n + 1) * risk + 1 / (n + 1) <= float(self.epsilon)
        meets = lambda i: _meets_target(b, sizes, n, eps, float(candidates[i]))  # noqa: E731
        i = int(np.argmax(ok)) if ok.any() else len(candidates)
        confirmed = (i == len(candidates) or meets(i)) and (i == 0 or not meets(i - 1))
        if not confirmed:  # the float pass erred at the boundary; search with the exact test
            i = _first_true(meets, len(candidates))
        # feasible iff eps >= 1/(n+1) (Proposition 12(a)); otherwise lam = 1 keeps nothing
        self.feasible_ = i < len(candidates)
        self.lambda_ = float(candidates[i]) if self.feasible_ else 1.0
        self.n_ = n
        self.risk_at_zero_ = float(risk[0])
        self.exact_fallback_ = not confirmed
        return self

    def keep(self, p_bad: np.ndarray | Sequence[ArrayLike]) -> list[np.ndarray] | np.ndarray:
        """Boolean masks of the candidates kept at the fitted strictness. The probabilities are
        checked as in `fit`: each must lie in [0, 1]."""
        if not hasattr(self, "lambda_"):
            raise NotFittedError("ConformalRiskControl is not fitted; call fit first")
        if isinstance(p_bad, np.ndarray) and p_bad.ndim == 2:
            P = _float_array(p_bad, "p_bad must lie in [0, 1]")
            if not np.all((P >= 0) & (P <= 1)):
                raise ValueError("p_bad must lie in [0, 1]")
            return (1 - P) > self.lambda_
        message = "every user's p_bad must be a 1-d array in [0, 1]"
        zero_d = isinstance(p_bad, np.ndarray) and p_bad.ndim == 0  # has __iter__ but no items
        if isinstance(p_bad, str | bytes) or not hasattr(p_bad, "__iter__") or zero_d:
            raise ValueError(message)
        out = []
        for p in p_bad:
            p = _float_array(p, message)
            if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
                raise ValueError("every user's p_bad must be a 1-d array in [0, 1]")
            out.append((1 - p) > self.lambda_)
        return out

    def exposure(self, p_bad: ArrayLike, y_bad: ArrayLike) -> np.ndarray:
        if not hasattr(self, "lambda_"):
            raise NotFittedError("ConformalRiskControl is not fitted; call fit first")
        return exposure(p_bad, y_bad, self.lambda_)
