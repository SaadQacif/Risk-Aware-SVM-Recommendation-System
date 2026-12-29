# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Independent brute-force references, in exact rational arithmetic, for the tests."""

from fractions import Fraction


def brute(P, Y, eps):
    """Conformal threshold by enumeration: the smallest candidate strictness, among 0, 1 and the
    scores fl(1 - p) of disliked candidates, whose exact inflated mean loss is at most eps."""
    pairs = zip(P, Y, strict=True)
    users = [([1.0 - float(q) for q in p], [float(v) for v in y]) for p, y in pairs]
    n = len(users)
    cands = sorted({0.0, 1.0, *[s for sc, y in users for s, v in zip(sc, y, strict=True) if v]})
    for lam in cands:
        R = (
            sum(
                Fraction(sum(1 for s, v in zip(sc, y, strict=True) if v and s > lam), len(sc))
                for sc, y in users
            )
            / n
        )
        if Fraction(n, n + 1) * R + Fraction(1, n + 1) <= Fraction(eps):
            return lam, True
    return 1.0, False


def exact_cvar_of_row(levels, q, alpha):
    """Exact CVaR_alpha of p* = max(q, 0) / sum(max(q, 0)) for float inputs, by form (A)."""
    v = [Fraction(x) for x in levels]
    qp = [max(Fraction(x), Fraction(0)) for x in q]
    s = sum(qp)
    p = [x / s for x in qp]
    a = Fraction(alpha)
    remaining, total = a, Fraction(0)
    for vj, pj in zip(v, p, strict=True):
        take = min(pj, remaining)
        total += take * vj
        remaining -= take
        if remaining == 0:
            break
    return total / a
