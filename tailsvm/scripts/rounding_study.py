# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the floating-point figures quoted in docs/theory.md, Section 11.

1. The CVaR kernel against its proven rounding bound (Theorem 19): random adversarial rows with
   levels from 1e-300 to 1e300, masses raised to powers up to 60 and alpha down to 1e-300, each
   compared with the exact CVaR of its normalised row in rational arithmetic.
2. The conformal condition at the float boundary (Proposition 20): targets eps equal to the
   float nearest an exact value of the inflated loss, solved by a float test of the condition and
   by enumeration with an exact test.

Usage: python tailsvm/scripts/rounding_study.py
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from tailsvm import lower_cvar, lower_cvar_variational
from tailsvm.risk import cvar_rounding_bound


def exact_cvar(levels, q, alpha) -> Fraction:
    qp = [max(Fraction(x), Fraction(0)) for x in q]
    s = sum(qp)
    remaining, total = Fraction(alpha), Fraction(0)
    for v, p in zip(levels, (x / s for x in qp), strict=True):
        take = min(p, remaining)
        total += take * Fraction(v)
        remaining -= take
        if remaining == 0:
            break
    return total / Fraction(alpha)


def bound_study(draws: int = 3000, seed: int = 2) -> None:
    rng = np.random.default_rng(seed)
    checked = rejected = 0
    worst_b = worst_c = 0.0
    for _ in range(draws):
        K = int(rng.integers(1, 12))
        levels = np.unique(np.sort(rng.choice([-1, 1], K) * 10.0 ** rng.uniform(-300, 300, K)))
        q = rng.random(len(levels)) ** rng.uniform(1, 60)
        q = q / q.sum()
        a = float(10.0 ** -rng.uniform(0, 300)) if rng.random() < 0.5 else float(rng.random())
        a = a or 1.0
        try:
            b = cvar_rounding_bound(levels, a)
        except ValueError:  # a spread above half the largest float
            rejected += 1
            continue
        exact = exact_cvar(levels.tolist(), q.tolist(), a)
        for f, name in ((lower_cvar, "B"), (lower_cvar_variational, "C")):
            err = abs(Fraction(float(f(levels, q, a)[0])) - exact) / Fraction(b)
            if name == "B":
                worst_b = max(worst_b, float(err))
            else:
                worst_c = max(worst_c, float(err))
        checked += 1
    print(f"rounding bound: {checked} rows checked, {rejected} rejected by the spread limit")
    print(f"  largest error / bound: form (B) {worst_b:.3f}, form (C) {worst_c:.3f}")


def conformal_study(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    cases = smaller = larger = 0
    for n in range(1, 25):
        for m in range(1, 7):
            for c in range(0, n * m + 1, max(1, (n * m) // 5)):
                target = Fraction(n, n + 1) * Fraction(c, n * m) + Fraction(1, n + 1)
                if not target < 1:
                    continue
                eps = float(target)
                P = rng.permutation(n * m).reshape(n, m) / (n * m) + 1 / (4 * n * m)
                scores = sorted({0.0, 1.0, *(1.0 - P.ravel()).tolist()})
                w = 1.0 / (n * m)

                def count(lam, P=P):
                    return int(((1.0 - P) > lam).sum())

                def float_ok(lam, n=n, eps=eps, w=w, count=count):
                    risk = sum([w] * count(lam))  # the suffix sum of equal weights
                    return n / (n + 1) * risk + 1 / (n + 1) <= eps

                def exact_ok(lam, n=n, m=m, eps=eps, count=count):
                    return Fraction(count(lam), m) + 1 <= Fraction(eps) * (n + 1)

                lam_float = next((x for x in scores if float_ok(x)), 1.0)
                lam_exact = next((x for x in scores if exact_ok(x)), 1.0)
                cases += 1
                smaller += lam_float < lam_exact
                larger += lam_float > lam_exact
    print(
        f"conformal boundary: {cases} targets; the float test chose a smaller threshold in "
        f"{smaller} and a larger one in {larger}"
    )


if __name__ == "__main__":
    bound_study()
    conformal_study()
