# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Risk summaries of discrete distributions over ordered levels.

A predictive distribution is a probability vector over strictly increasing levels
v_1 < ... < v_K; an array of distributions has shape (n, K). Higher levels are better, so risk
sits in the lower tail. With F_j = p_1 + ... + p_j, F_0 = 0 and gaps d_j = v_{j+1} - v_j, the
lower-tail conditional value at risk at level a in (0, 1] is

    CVaR_a = (1/a) * sum_j v_j * min(p_j, (a - F_{j-1})^+)                         (A)
           = v_K - sum_{j<K} d_j * min(F_j / a, 1)                                  (B)
           = max_k { v_k - sum_{j<k} d_j * F_j / a },  attained at the lower a-quantile.  (C)

CVaR_1 is the mean. CVaR_a is 1/a-Lipschitz in the Wasserstein-1 distance, and the constant is
attained, so for a common distribution error e the gap between two items that guarantees their
CVaR order is 2e/a, against 2e for the mean (`cvar_order_gap`). Proofs: docs/theory.md,
Theorems 1 and 2 and Corollary 3.

Input contract (tailsvm/SPEC.md, Section 2). Levels must be finite, strictly increasing and
non-empty, with a spread v_K - v_1 of at most half the largest float. A row is accepted when
every entry is finite and at least -1e-9 and the row sums to 1 within 1e-9; it then stands for
the distribution p* = max(q, 0) / sum(max(q, 0)), and every function here evaluates p*.
Results are returned in their exact range: means and CVaRs in [v_1, v_K], probabilities in
[0, 1], Wasserstein distances in [0, v_K - v_1]. Projecting onto a set that contains the exact
value never moves a computed value away from it.

Floating point (docs/theory.md, Theorem 19). `lower_cvar` computes form (B), whose terms are all
non-negative, and its result differs from the exact CVaR of p* by at most
`cvar_rounding_bound(levels, alpha)`, about 3K * 2^-53 * (v_K - v_1). Outside the subnormal
range the bound has no factor 1/alpha. `lower_cvar_variational` computes form (C) as an
independent check, and `lower_cvar_exact` evaluates form (A) in exact rational arithmetic.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from fractions import Fraction
from numbers import Rational

import numpy as np
from numpy.typing import ArrayLike

ATOL = 1e-9
_HALF_MAX = np.finfo(float).max / 2  # sums of gaps stay finite below this spread


# array kinds that hold real numbers: booleans, integers and floats; complex values, strings,
# bytes, dates and durations are not real numbers, although NumPy converts most of them to float
_REAL_KINDS = frozenset("biuf")
_NOT_REAL = (str, bytes, complex, np.complexfloating, np.datetime64, np.timedelta64, np.void)


def _float_array(x, message: str) -> np.ndarray:
    """x as a float64 array. Anything that is not an array of real numbers, such as None, a
    string, a complex number (also a NumPy one, whose imaginary part NumPy would drop with only
    a warning), a date, a duration or an integer beyond the float range, raises
    ValueError(message), the error that the specification documents for invalid input."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            a = np.asarray(x)
            if a.dtype.kind == "O":
                if any(isinstance(v, _NOT_REAL) for v in a.flat):
                    raise ValueError(message)
            elif a.dtype.kind not in _REAL_KINDS:
                raise ValueError(message)
            return np.asarray(a, dtype=float)
    except (TypeError, ValueError, OverflowError, np.exceptions.ComplexWarning):
        raise ValueError(message) from None


def _real_scalar(x, message: str) -> float:
    """x as a float64 scalar, converted before any check, so that a value of a wider type
    that rounds to the edge of a range is checked as the value used. A bool, or anything that
    is not a real number (a complex number, a string, a date or a duration among them), raises
    ValueError(message)."""
    if isinstance(x, (bool, np.bool_, *_NOT_REAL)):
        raise ValueError(message)
    if isinstance(x, np.ndarray) and x.dtype.kind not in "iuf":
        raise ValueError(message)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            return float(x)
    except (TypeError, ValueError, OverflowError, np.exceptions.ComplexWarning):
        raise ValueError(message) from None


def _check_levels(levels) -> np.ndarray:
    levels = _float_array(levels, "levels must be a non-empty 1-d array of finite values")
    if levels.ndim != 1 or len(levels) < 1 or not np.all(np.isfinite(levels)):
        raise ValueError("levels must be a non-empty 1-d array of finite values")
    with np.errstate(over="ignore"):
        if np.any(np.diff(levels) <= 0):
            raise ValueError("levels must be strictly increasing")
        if not levels[-1] - levels[0] <= _HALF_MAX:
            raise ValueError("the spread of the levels, v_K - v_1, must be at most half the "
                             "largest float")  # fmt: skip
    return levels


def _check(levels, P, atol: float = ATOL):
    """Validated levels and the normalised distributions p* of the rows of P."""
    levels = _check_levels(levels)
    P = _float_array(P, "each row must be a probability vector")
    if P.ndim == 1:
        P = P[None, :]
    if P.ndim != 2 or P.shape[1] != len(levels):
        raise ValueError(f"distributions must have shape (n, {len(levels)}), got {P.shape}")
    if not np.all(np.isfinite(P)):
        raise ValueError("probabilities must be finite")
    if np.any(P < -atol) or np.any(np.abs(_seqsum(P) - 1.0) > atol):
        raise ValueError("each row must be a probability vector")
    Q = np.maximum(P, 0.0)
    return levels, Q / _seqsum(Q)[:, None]


def _seqsum(A):
    """Row sums added left to right, the order of the Rust and Julia loops, so that the three
    implementations perform the same IEEE operations and agree bit for bit."""
    return np.cumsum(A, axis=1)[:, -1] if A.shape[1] else np.zeros(A.shape[0])


def _check_alpha(alpha) -> float:
    """alpha as a float64 in (0, 1]. The conversion comes first, so an alpha of a wider type
    that rounds to 0 in float64 is refused rather than divided by."""
    a = _real_scalar(alpha, "alpha must be in (0, 1]")
    if not 0 < a <= 1:  # also rejects NaN
        raise ValueError("alpha must be in (0, 1]")
    return a


def _check_positive(x, name: str) -> float:
    """x as a float64 that is positive and finite. The conversion comes first, so a value of a
    wider type that rounds to 0 or to infinity in float64 is refused, and the value checked is
    the one used."""
    message = f"{name} must be a positive finite number"
    f = _real_scalar(x, message)
    if not 0 < f < math.inf:  # also rejects NaN
        raise ValueError(message)
    return f


def mean(levels: ArrayLike, P: ArrayLike) -> np.ndarray:
    """E[X] for each row, in [v_1, v_K]."""
    levels, P = _check(levels, P)
    return _mean_of_normalised(levels, P)


def prob_at_most(levels: ArrayLike, P: ArrayLike, t: float) -> np.ndarray:
    """P(X <= t) for each row, in [0, 1]. The threshold t may be infinite but not NaN."""
    levels, P = _check(levels, P)
    t = _real_scalar(t, "t must be a real number, not NaN")
    if np.isnan(t):
        raise ValueError("t must not be NaN")
    return np.clip(_seqsum(P[:, levels <= t]), 0.0, 1.0)


def lower_cvar(levels: ArrayLike, P: ArrayLike, alpha: float, exact: bool = False) -> np.ndarray:
    """Lower-tail CVaR_alpha of each row, by form (B), within `cvar_rounding_bound` of exact.

    With exact=True, the CVaR of each row's p* is computed in exact integer arithmetic and
    rounded once to the nearest float64, so the result is correctly rounded whatever the levels:
    on levels (0, 1, 1e18) at alpha = 0.5 the row (0, 1, 0) gives 1, where form (B) cancels to
    0. Equal rows share one evaluation; the cost grows with the number of distinct rows."""
    if exact:
        return _lower_cvar_correctly_rounded(levels, P, alpha)
    alpha = _check_alpha(alpha)
    levels, P = _check(levels, P)
    return _cvar_of_normalised(levels, P, alpha)


def _cvar_of_normalised(levels: np.ndarray, P: np.ndarray, alpha: float) -> np.ndarray:
    """Form (B) on validated levels and rows already normalised by `_check`."""
    F = np.cumsum(P, axis=1)[:, :-1]
    with np.errstate(over="ignore"):  # F / alpha may overflow to inf, and min(inf, 1) = 1
        r = np.minimum(F / alpha, 1.0)
    S = _seqsum(np.diff(levels) * r)
    return np.clip(levels[-1] - S, levels[0], levels[-1])


def _mean_of_normalised(levels: np.ndarray, P: np.ndarray) -> np.ndarray:
    """`mean` on validated levels and rows already normalised by `_check`."""
    return np.clip(_seqsum(P * levels), levels[0], levels[-1])


def _lower_cvar_correctly_rounded(levels, P, alpha) -> np.ndarray:
    a = _check_alpha(alpha)
    lv, _ = _check(levels, P)
    raw = np.asarray(P, float)
    raw = raw[None, :] if raw.ndim == 1 else raw
    Q = np.maximum(raw, 0.0) + 0.0
    E = max(_scale(Q.ravel()), _scale(np.array([a])))
    Ev = _scale(lv)
    levels_q = [_dyadic(float(v), Ev) for v in lv]
    a_q = _dyadic(a, E)
    out = np.empty(len(Q))
    cache: dict[bytes, float] = {}
    for i, row in enumerate(Q):
        key = row.tobytes()
        if key not in cache:
            N, _, S = _exact_key(levels_q, [_dyadic(x, E) for x in row.tolist()], a_q, E)
            cache[key] = float(Fraction(N, (a_q * S) << Ev))  # one correct rounding
        out[i] = cache[key]
    return out


def lower_cvar_variational(levels: ArrayLike, P: ArrayLike, alpha: float) -> np.ndarray:
    """Lower-tail CVaR_alpha of each row, by form (C).

    The objective c - E[(c - X)^+]/alpha is concave and piecewise linear in c with kinks at the
    levels, so its maximum is attained at a level v_k, where it equals
    v_k - sum_{j<k} d_j F_j / alpha. Every term of that sum is non-negative, so nothing
    cancels, and F_j / alpha is formed before the product with d_j, so nothing that the exact
    value needs underflows. Values at levels above the quantile may be -inf; they are never the
    maximum.
    """
    alpha = _check_alpha(alpha)
    levels, P = _check(levels, P)
    F = np.cumsum(P, axis=1)[:, :-1]
    with np.errstate(over="ignore", invalid="ignore"):
        G = np.cumsum((F / alpha) * np.diff(levels), axis=1)
        first = np.full((len(P), 1), levels[0])
        values = np.concatenate([first, levels[1:] - G], axis=1)
    return np.clip(values.max(axis=1), levels[0], levels[-1])


def _scale(values: np.ndarray) -> int:
    """An exponent E such that every value is an integer multiple of 2^-E: a finite float
    m 2^e with m in [1/2, 1) is a multiple of 2^(e - 53)."""
    nz = values[values != 0]
    return max(0, int((53 - np.frexp(nz)[1]).max())) if len(nz) else 0


def _dyadic(x: float, E: int) -> int:
    """The integer x * 2^E, exact when x is a multiple of 2^-E."""
    num, den = x.as_integer_ratio()
    return num * ((1 << E) // den)


def _exact_key(levels: list[int], q: list[int], alpha: int, E: int) -> tuple[int, int, int]:
    """Integers (N, M, S) with CVaR_alpha(p*) = N / (alpha S 2^(Ev + E)) and
    E[p*] = M / (S 2^Ev), for p* = q / sum(q); q and alpha are scaled by 2^E and the levels by
    2^Ev, the same for every row.

    With every quantity an integer, form (A) of the CVaR becomes
    sum_j v_j min(q_j, (alpha s - Q_{j-1})^+) / (alpha s), whose numerator is an integer sum, so
    two rows compare by cross-multiplication with no division and no rational normalisation.
    """
    S = sum(q)
    remaining = alpha * S  # alpha s, scaled by 2^(2E)
    N = 0
    for v, x in zip(levels, q, strict=True):
        if remaining <= 0:
            break
        take = min(x << E, remaining)  # q_j, scaled by 2^(2E)
        N += v * take
        remaining -= take
    M = sum(v * x for v, x in zip(levels, q, strict=True))
    return N, M, S


def _float_up(x: Fraction) -> float:
    """The smallest float64 not below the rational x, or inf when x exceeds the largest float."""
    try:
        f = float(x)  # correctly rounded, so f is one of the two floats around x
    except OverflowError:
        return math.inf
    if Fraction(f) < x:
        f = math.nextafter(f, math.inf)
    return f


def cvar_rounding_bound(levels: ArrayLike, alpha: float) -> float:
    """Upper bound on |lower_cvar(levels, p, alpha) - CVaR_alpha(p*)| for every accepted row p,
    in float64 with round-to-nearest (docs/theory.md, Theorem 19):

        gamma_{3K} * (v_K - v_1) + u * max(|v_1|, |v_K|) + 3 K eta (1 + (v_K - v_1) / alpha),

    with u = 2^-53, gamma_m = m u / (1 - m u) and eta = 2^-1074. The expression is evaluated in
    exact rational arithmetic, with the levels and alpha read at their exact values, and the
    smallest float not below it is returned (inf if it exceeds the largest float), so the value
    is itself a valid bound, with no rounding argument needed. Two computed CVaRs on the same
    levels that differ by more than twice this bound are in the same order as the exact CVaRs
    of their rows.
    """
    a = Fraction(_check_alpha(alpha))
    levels = _check_levels(levels)
    lo, hi = Fraction(float(levels[0])), Fraction(float(levels[-1]))
    return _float_up(_bound(len(levels), Fraction(1, 2**53), Fraction(1, 2**1074), lo, hi, a))


def _bound(K: int, u: Fraction, eta: Fraction, lo: Fraction, hi: Fraction, a: Fraction) -> Fraction:
    """The bound of Theorem 19 in exact arithmetic for a format with unit roundoff u and
    smallest positive number eta. When 3Ku >= 1, gamma_3K is undefined and the bound is the
    spread: the computed and the exact CVaR both lie in [v_1, v_K]."""
    m, spread = 3 * K, hi - lo
    if m * u >= 1:
        return spread
    gamma = m * u / (1 - m * u)
    return gamma * spread + u * max(abs(lo), abs(hi)) + m * eta * (1 + spread / a)


def lower_cvar_exact(
    levels: Sequence[Rational], probs: Sequence[Rational], alpha: Rational
) -> Fraction:
    """Form (A) in exact rational arithmetic for one distribution (a reference implementation).
    Floats are refused; pass Fraction(x) to evaluate a float exactly."""
    if not all(isinstance(x, Rational) for x in (*levels, *probs, alpha)):
        raise TypeError("exact CVaR needs int or Fraction inputs, not floats")
    if len(levels) != len(probs) or len(levels) == 0:
        raise ValueError(f"{len(levels)} levels but {len(probs)} probabilities")
    vs = [Fraction(int(x.numerator), int(x.denominator)) for x in levels]
    ps = [Fraction(int(x.numerator), int(x.denominator)) for x in probs]
    a = Fraction(int(alpha.numerator), int(alpha.denominator))
    if any(hi <= lo for lo, hi in zip(vs, vs[1:], strict=False)):
        raise ValueError("levels must be strictly increasing")
    if sum(ps) != 1 or any(q < 0 for q in ps):
        raise ValueError("probs must be a probability vector")
    if not 0 < a <= 1:
        raise ValueError("alpha must be in (0, 1]")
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
    sum_j (v_{j+1} - v_j) |F_P(v_j) - F_Q(v_j)|, in [0, v_K - v_1]."""
    levels, P = _check(levels, P)
    _, Q = _check(levels, Q)
    if P.shape != Q.shape:
        raise ValueError("P and Q must have the same shape")
    gaps = np.diff(levels)
    w = _seqsum(gaps * np.abs(np.cumsum(P, axis=1)[:, :-1] - np.cumsum(Q, axis=1)[:, :-1]))
    return np.clip(w, 0.0, levels[-1] - levels[0])


def cvar_order_gap(error: float, alpha: float) -> float:
    """Gap in true CVaR_alpha above which predictions within W_1 distance `error` of the truth
    are guaranteed to order two items correctly: 2 * error / alpha (sufficient, not necessary).
    `error` must be non-negative and not NaN; an infinite error gives an infinite gap."""
    alpha = _check_alpha(alpha)
    error = _real_scalar(error, "error must be non-negative")
    if np.isnan(error) or error < 0:
        raise ValueError("error must be non-negative")
    return 2.0 * error / alpha
