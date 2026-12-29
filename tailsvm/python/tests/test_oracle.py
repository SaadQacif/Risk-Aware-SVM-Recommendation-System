# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""An independent numerical oracle: every float result is checked against the exact rational
value of the same quantity, computed here from the definitions and not from the library, over
magnitudes spread logarithmically from the subnormal range to near the largest float. Each
check uses the proven bound of docs/theory.md (Theorem 19 and Proposition 22)."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

from tailsvm import (
    cvar_rank,
    lower_cvar,
    lower_cvar_variational,
    mean,
    prob_at_most,
    wasserstein1,
)
from tailsvm.risk import cvar_rounding_bound

U, ETA = F(1, 2**53), F(1, 2**1074)


def gamma(m):
    return m * U / (1 - m * U)


def cases(seed, n=400):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        K = int(rng.integers(1, 10))
        scale = float(10.0 ** rng.uniform(-323, 300))
        levels = np.unique(np.sort(rng.uniform(-1, 1, K)) * scale)
        if len(levels) == 0 or not levels[-1] - levels[0] <= np.finfo(float).max / 2:
            continue
        concentration = float(rng.choice([0.05, 1.0]))
        P = rng.dirichlet(np.ones(len(levels)) * concentration, size=3)
        P = P * (1 + float(rng.uniform(-1e-10, 1e-10)))  # accepted rows need not sum to 1
        P[2] = P[0]
        yield levels, P, float(rng.choice([1.0, 0.5, 0.1, 1e-5, 1e-300, 5e-324]))


def exact_rows(P):
    out = []
    for row in P:
        q = [F(float(x)) for x in np.maximum(row, 0.0)]
        out.append([x / sum(q) for x in q])
    return out


def exact_cvar(levels, p, alpha):
    remaining, total = F(alpha), F(0)
    for v, x in zip(levels, p, strict=True):
        take = min(x, remaining)
        total += take * F(float(v))
        remaining -= take
    return total / F(alpha)


@pytest.mark.parametrize("seed", range(3))
def test_cvar_forms_are_within_their_proven_bounds(seed):
    for levels, P, alpha in cases(seed):
        B = F(cvar_rounding_bound(levels, alpha))
        direct, variational = lower_cvar(levels, P, alpha), lower_cvar_variational(levels, P, alpha)
        exact = lower_cvar(levels, P, alpha, exact=True)
        for p, d, v, x in zip(exact_rows(P), direct, variational, exact, strict=True):
            c = exact_cvar(levels, p, alpha)
            assert abs(F(d) - c) <= B
            assert abs(F(v) - c) <= 2 * B
            assert x == float(c)


@pytest.mark.parametrize("seed", range(3))
def test_mean_probability_and_wasserstein_are_within_their_proven_bounds(seed):
    for levels, P, _ in cases(seed):
        K = len(levels)
        lo, hi = F(float(levels[0])), F(float(levels[-1]))
        V, D = max(abs(lo), abs(hi)), hi - lo
        ps = exact_rows(P)
        for p, m in zip(ps, mean(levels, P), strict=True):
            assert abs(F(m) - sum(x * F(float(v)) for x, v in zip(p, levels, strict=True))) <= (
                gamma(2 * K + 1) * V + K * ETA * (V + 1)
            )
        t = float(levels[K // 2])
        for p, pr in zip(ps, prob_at_most(levels, P, t), strict=True):
            exact = sum(x for x, v in zip(p, levels, strict=True) if v <= t)
            assert abs(F(pr) - exact) <= gamma(2 * K) + K * ETA
        w = wasserstein1(levels, P[0], P[1])[0]
        cum = [[sum(p[: j + 1]) for j in range(K - 1)] for p in ps[:2]]
        W = sum((F(float(levels[j + 1])) - F(float(levels[j]))) * abs(cum[0][j] - cum[1][j])
                for j in range(K - 1))  # fmt: skip
        assert abs(F(w) - W) <= 3 * gamma(4 * K) * D + 3 * K * ETA * D + K * ETA


@pytest.mark.parametrize("seed", range(3))
def test_cvar_ranks_are_the_ranks_of_exact_pairs_at_every_magnitude(seed):
    for levels, P, alpha in cases(seed, n=200):
        pairs = [(exact_cvar(levels, p, alpha),
                  sum(x * F(float(v)) for x, v in zip(p, levels, strict=True)))
                 for p in exact_rows(P)]  # fmt: skip
        distinct = sorted(set(pairs))
        assert cvar_rank(levels, P, alpha).tolist() == [distinct.index(x) + 1 for x in pairs]


def test_the_oracle_reaches_the_extremes():
    seen = [lv for lv, _, _ in cases(0)]
    assert min(abs(float(lv[-1])) for lv in seen) < 1e-300
    assert max(abs(float(lv[-1])) for lv in seen) > 1e290
    assert math.isfinite(sum(len(lv) for lv in seen))
