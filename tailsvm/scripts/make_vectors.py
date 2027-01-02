# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Write the shared test vectors for the Python, Rust and Julia implementations.

Every expected value is computed here in exact rational arithmetic, independently of the
implementations under test. CVaR cases come in two kinds: rational distributions, whose float
copies the implementations must match within 1e-9, and float inputs chosen to stress rounding
(tiny and huge levels, masses and levels), whose exact value is the CVaR of the normalised row p*
and which every implementation must match within the proven rounding bound (tailsvm/SPEC.md).
Conformal cases are solved by enumerating every candidate strictness with an exact test, on the
scores fl(1 - p); they include targets at the float boundary, where a float test of the
condition decides wrongly. Lexicographic ranks come from sorting the pairs. The same cases are
written as JSON (testdata/vectors.json) and as source files for the Rust and Julia tests, so
neither needs a parser. All inputs are synthetic.

Usage: python tailsvm/scripts/make_vectors.py
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from tailsvm import lower_cvar, lower_cvar_exact, lower_cvar_variational
from tailsvm.risk import cvar_rounding_bound

ROOT = Path(__file__).resolve().parents[1]


def w1_exact(levels, p, q):
    Fp = Fq = Fraction(0)
    total = Fraction(0)
    for j in range(len(levels) - 1):
        Fp += p[j]
        Fq += q[j]
        total += (levels[j + 1] - levels[j]) * abs(Fp - Fq)
    return total


def _cvar_case(levels, p, alpha, value, kind="rational") -> dict:
    return {"levels": [float(v) for v in levels], "probs": [float(x) for x in p],
            "alpha": float(alpha), "value": float(value), "exact": str(value),
            "probs_exact": [str(Fraction(x)) for x in p],
            "alpha_exact": str(Fraction(alpha)), "kind": kind,
            "bound": cvar_rounding_bound([float(v) for v in levels], float(alpha))}  # fmt: skip


def _float_case(levels, q, alpha) -> dict:
    """A float case: the exact CVaR of p* = max(q, 0) / sum(max(q, 0)), by form (A)."""
    qp = [max(Fraction(x), Fraction(0)) for x in q]
    s = sum(qp)
    p = [x / s for x in qp]
    value = lower_cvar_exact([Fraction(v) for v in levels], p, Fraction(alpha))
    case = _cvar_case(levels, q, alpha, value, kind="float")
    case["probs_exact"] = [str(x) for x in p]
    case["levels_exact"] = [str(Fraction(v)) for v in levels]
    return case


def conformal_exact(P, Y, eps):
    """Smallest candidate strictness whose exact inflated mean loss is at most eps, among 0, 1
    and the scores fl(1 - p) of disliked candidates, by enumeration."""
    pairs = zip(P, Y, strict=True)
    users = [([1.0 - float(q) for q in p], [float(v) for v in y]) for p, y in pairs]
    n = len(users)
    cands = sorted({0.0, 1.0, *[s for sc, y in users for s, v in zip(sc, y, strict=True) if v]})
    for lam in cands:
        R = sum(Fraction(sum(1 for s, v in zip(sc, y, strict=True) if v and s > lam), len(sc))
                for sc, y in users) / n  # fmt: skip
        if Fraction(n, n + 1) * R + Fraction(1, n + 1) <= Fraction(eps):
            return lam, True
    return 1.0, False


def float_test(P, Y, eps, lam):
    """The float test of the condition at lam, as a float implementation would write it."""
    n = len(P)
    risk = sum(sum(1.0 / (n * len(p)) for q, v in zip(p, y, strict=True) if v and 1.0 - q > lam)
               for p, y in zip(P, Y, strict=True))  # fmt: skip
    return n / (n + 1) * risk + 1 / (n + 1) <= eps


def cvar_rank_exact(levels, rows, alpha):
    """Dense ranks, from 1, of the exact pairs (CVaR_alpha(p*), E[p*]), by sorting them."""
    lv = [Fraction(float(v)) for v in levels]
    pairs = []
    for row in rows:
        q = [Fraction(max(float(x), 0.0)) for x in row]
        p = [x / sum(q) for x in q]
        pairs.append((lower_cvar_exact(lv, p, Fraction(alpha)),
                      sum(x * v for x, v in zip(p, lv, strict=True))))  # fmt: skip
    distinct = sorted(set(pairs))
    return [distinct.index(x) + 1 for x in pairs]


def lex_exact(primary, secondary):
    """Dense ranks, from 1, of the pairs in lexicographic order, by sorting them."""
    keys = sorted(set(zip(primary, secondary, strict=True)))
    index = {k: i + 1 for i, k in enumerate(keys)}
    return [index[k] for k in zip(primary, secondary, strict=True)]


def _big(x) -> str:
    """A Julia Rational{BigInt} literal for an exact rational."""
    f = Fraction(x)
    return f"big({f.numerator})//{f.denominator}"


def _exact(c) -> str:
    probs = ", ".join(_big(x) for x in c["probs_exact"])
    return f"(probs = [{probs}], alpha = {_big(c['alpha_exact'])}, value = {_big(c['exact'])})"


def random_probs(rng, k, denom=60):
    cuts = sorted(rng.integers(0, denom + 1, k - 1).tolist())
    edges = [0, *cuts, denom]
    return [Fraction(edges[i + 1] - edges[i], denom) for i in range(k)]


def main() -> None:
    rng = np.random.default_rng(20261227)
    cvar, w1, crc, lex = [], [], [], []
    for _ in range(40):
        k = int(rng.integers(2, 7))
        levels = sorted(rng.choice(np.arange(-10, 11), k, replace=False).tolist())
        p, q = random_probs(rng, k), random_probs(rng, k)
        alpha = Fraction(int(rng.integers(1, 21)), 20)
        value = lower_cvar_exact(levels, p, alpha)
        cvar.append(_cvar_case(levels, p, alpha, value))
        d = w1_exact(levels, p, q)
        w1.append({"levels": levels, "p": [float(x) for x in p], "q": [float(x) for x in q],
                   "value": float(d), "exact": str(d)})  # fmt: skip
    for _ in range(12):
        n, m = int(rng.integers(3, 15)), int(rng.integers(1, 6))
        p = np.round(rng.random((n, m)), 3)
        y = (rng.random((n, m)) < 0.4).astype(float)
        eps = float(np.round(rng.uniform(0.1, 0.6), 2))
        lam, feasible = conformal_exact(p, y, eps)
        crc.append({"p_bad": p.tolist(), "y_bad": y.tolist(), "epsilon": eps, "lambda": lam,
                    "feasible": feasible})  # fmt: skip
    for _ in range(10):
        n = int(rng.integers(2, 9))
        primary = np.round(rng.integers(0, 4, n) / 2.0, 1).tolist()
        secondary = np.round(rng.random(n), 3).tolist()
        lex.append({"primary": primary, "secondary": secondary,
                    "rank": lex_exact(primary, secondary)})  # fmt: skip
    # Edge cases, kept after the random draws so that those stay as they were: a tiny first mass
    # next to a mass of almost 1 (lost by cumsum(P) - P), a point mass, alpha = 1 and alpha at a
    # jump of F, equal distributions, and a conformal target below 1/(n+1).
    tiny, subnormal = Fraction(1, 10**200), Fraction(1, 10**320)
    edges = [([0, 1], [tiny, 1 - tiny], tiny / 2), ([-3, 2, 7], [0, 1, 0], Fraction(1, 20)),
             ([1, 2, 3, 4, 5], [Fraction(k, 10) for k in (1, 2, 3, 2, 2)], Fraction(1)),
             ([1, 2, 3], [Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)], Fraction(1, 2)),
             ([-1, 1], [1 - subnormal, subnormal], subnormal / 2)]  # fmt: skip
    for levels, p, alpha in edges:
        cvar.append(_cvar_case(levels, p, alpha, lower_cvar_exact(levels, p, alpha)))
    same = [Fraction(1, 3)] * 3
    w1.append({"levels": [0, 1, 2], "p": [float(x) for x in same], "q": [float(x) for x in same],
               "value": 0.0, "exact": "0"})  # fmt: skip
    p = np.full((9, 2), 0.5)
    y = np.ones((9, 2))
    lam, feasible = conformal_exact(p, y, 0.09)
    crc.append({"p_bad": p.tolist(), "y_bad": y.tolist(), "epsilon": 0.09, "lambda": lam,
                "feasible": feasible})  # fmt: skip
    # Rounding stress cases, each with its exact value and the proven bound.
    stress = [([0.0, 1e-200], [1e-200, 1.0], 1e-200),
              ([-1.0, 1.0], [1 - 2.0**-60, 2.0**-60], 2.0**-61),
              ([1e300, 1e300 * (1 + 2.0**-50)], [0.5, 0.5], 0.5),
              ([-1e100, 0.0, 1e100], [1e-250, 0.5, 0.5 - 1e-250], 1e-200),
              ([0.0, 1.0], [5e-324, 1.0], 5e-324),
              ([0.0, 1.0, 2.0], [1 / 3, 1 / 3, 1 / 3], 1 / 3),
              ([0.0, 1.0, 2.0], [0.5, 0.0, 0.5], 0.5),
              ([0.0, 1.0, 2.0], [0.5 - 2e-13, 0.5 + 2e-13, 0.0], 0.5),
              ([-3.0, 2.0, 7.0], [-4e-10, 0.25, 0.75 + 4e-10], 0.3)]  # fmt: skip
    for _ in range(30):
        k = int(rng.integers(2, 8))
        levels = np.unique(np.sort(rng.choice([-1, 1], k) * 10.0 ** rng.uniform(-150, 150, k)))
        q = rng.random(len(levels)) ** rng.uniform(1, 40)
        stress.append((levels.tolist(), (q / q.sum()).tolist(), float(10.0 ** -rng.uniform(0, 30))))
    for levels, q, alpha in stress:
        cvar.append(_float_case(levels, q, alpha))
    # Conformal targets at the float boundary: eps is the float nearest to an exact value of the
    # inflated loss, and the float test of the condition decides wrongly at the true threshold.
    boundary = 0
    for n in range(1, 30):
        for m in range(1, 6):
            for c in range(n * m + 1):
                target = Fraction(n, n + 1) * Fraction(c, n * m) + Fraction(1, n + 1)
                if not target < 1 or boundary >= 12:
                    continue
                eps = float(target)
                P = (rng.permutation(n * m).reshape(n, m) + 0.25) / (n * m)
                Y = np.ones((n, m))
                lam, feasible = conformal_exact(P, Y, eps)
                cands = sorted({0.0, 1.0, *(1.0 - P.ravel()).tolist()})
                first_float = next((x for x in cands if float_test(P, Y, eps, x)), 1.0)
                if first_float != lam:
                    boundary += 1
                    case = {"p_bad": P.tolist(), "y_bad": Y.tolist(), "epsilon": eps,
                            "lambda": lam, "feasible": feasible}  # fmt: skip
                    crc.append({**case, "float_boundary": True})
    # Lexicographic edge cases: a strict gap of 4e-13 that the mean must not reverse, and signed
    # zeros, which are equal.
    # Infinite keys are allowed (tailsvm/SPEC.md), and equal infinite keys tie.
    inf = float("inf")
    for primary, secondary in [([0.0, 4.00013356e-13], [1.0, 0.5]),
                               ([0.0, -0.0, 1.0], [0.5, 0.5, 0.0]),
                               ([inf, inf, 0.0, -inf, -inf], [1.0, 1.0, 0.0, 2.0, 2.0]),
                               ([0.0, 0.0, 1.0, 1.0], [inf, inf, -inf, -inf]),
                               ([inf, -inf, inf], [-inf, inf, -inf])]:  # fmt: skip
        lex.append({"primary": primary, "secondary": secondary,
                    "rank": lex_exact([x + 0.0 for x in primary], secondary)})  # fmt: skip
    # CVaR rankings, ranked here by sorting the exact pairs (CVaR_alpha(p*), E[p*]); a ranker
    # that orders the computed CVaRs and breaks their ties by the computed means fails the
    # cases with cancellation (levels far apart) and those with CVaRs tied only after rounding.
    cvar_rank = []
    rng = np.random.default_rng(20261228)
    for levels, rows, alpha in [
        ([0.0, 1.0, 1e18], [[0.0, 1.0, 0.0], [0.5, 0.0, 0.5]], 0.5),
        ([1.0, 2.0, 3.0, 4.0, 5.0], [[0.2, 0.0, 0.3, 0.0, 0.5], [0.2, 0.1, 0.1, 0.1, 0.5],
                                     [0.3, 0.0, 0.0, 0.0, 0.7], [0.2, 0.0, 0.3, 0.0, 0.5]], 0.2),
        ([-1e17, 0.0, 3.0, 1e17], [[0.0, 0.25, 0.75, 0.0], [0.0, 0.75, 0.0, 0.25],
                                   [0.0, 0.5, 0.5, 0.0], [0.0, 1.0, 0.0, 0.0]], 0.5),
        ([1.0, 2.0], [[0.5, 0.5], [0.5, 0.5], [-0.0, 1.0], [0.0, 1.0]], 1.0),
        # a strict computed order that is the reverse of the exact one: computed 0 and 128,
        # exact 111.6 and 56.3
        ([0.0, 1.0, 1e18], [[0.1912280804600412, 0.3087719195399587, 0.5],
                            [0.09395053668330172, 0.4060494633166982, 0.5]], 0.5),
        # equal exact means 1.25 with CVaRs 1/3 and 1/3 - 2^-50 / 0.375, computed within the
        # bound, so the exact CVaRs decide
        ([0.0, 1.0, 2.0], [[0.25, 0.25, 0.5],
                           [0.25 + 2**-50, 0.25 - 2**-49, 0.5 + 2**-50]], 0.375),
        # equal exact CVaRs (1) with different means: the exact means decide
        ([1.0, 2.0, 3.0, 4.0, 5.0], [[0.2, 0.0, 0.0, 0.0, 0.8], [0.2, 0.0, 0.0, 0.8, 0.0],
                                     [0.2, 0.8, 0.0, 0.0, 0.0]], 0.2),
        # every p_1 at least alpha, so every exact CVaR is 1: means a few ulps apart or equal,
        # decided in float where they are far apart and exactly where they are not
        ([1.0, 2.0, 3.0, 4.0, 5.0], [[0.5, 0.25 - 2**-54, 0.25 + 2**-54, 0.0, 0.0],
                                     [0.5, 0.25, 0.25, 0.0, 0.0],
                                     [0.5, 0.25 + 2**-54, 0.25 - 2**-54, 0.0, 0.0],
                                     [0.6, 0.0, 0.0, 0.0, 0.4], [0.5, 0.25, 0.25, 0.0, 0.0],
                                     [0.9, 0.1, 0.0, 0.0, 0.0]], 0.25),
        # a row that sums to 1 + 2^-50 puts p*_1 = 1/2 - 2^-52 below alpha although its raw
        # first entry passes the shortcut's threshold: its exact CVaR is above 0, so it ranks
        # above the second row, whose CVaR is 0 and which passes the threshold, although its
        # mean is lower
        ([0.0, 1.0, 100.0], [[0.5 + 2**-52, 0.5 + 3 * 2**-52, 0.0], [0.75, 0.0, 0.25]], 0.5),
        # p_1 within an ulp of alpha on either side: no shortcut, the exact pairs decide
        ([0.0, 1.0, 2.0], [[0.5, 0.5, 0.0], [0.5 - 2**-54, 0.5 + 2**-54, 0.0],
                           [0.5 + 2**-53, 0.5 - 2**-53, 0.0], [0.75, 0.0, 0.25]], 0.5),
    ] + [(sorted(set(np.round(rng.uniform(-1, 1, 4) * 10.0 ** rng.integers(0, 19), 0)
                     .tolist()) | {1e18}),
          None, float(rng.choice([0.1, 0.25, 0.5]))) for _ in range(6)]:  # fmt: skip
        if rows is None:
            K = len(levels)
            rows = np.round(rng.dirichlet(np.ones(K), size=6), 2)
            rows[:, -1] = 1 - rows[:, :-1].sum(axis=1)
            rows = np.maximum(rows, 0.0)
            rows[3] = rows[0]
            rows = rows.tolist()
        cvar_rank.append({"levels": [float(v) for v in levels], "rows": rows, "alpha": alpha,
                          "rank": cvar_rank_exact(levels, rows, alpha)})  # fmt: skip
    # Grid rankings, ranked here by the exact cells floor(x / tol + 1/2). The first case is the
    # counterexample of the Dec 28 review: b - a exceeds tol by 9e-16, but the float cells of
    # a and b coincide; the others are found the same way, next to powers of two.
    lex_tol = [{"primary": [-24.503174978190223, -21.620448510167844], "secondary": [1.0, 0.0],
                "tol": 2.882726468022379}]  # fmt: skip
    rng_t = np.random.default_rng(20261228)
    while len(lex_tol) < 9:
        tol = float(10.0 ** rng_t.uniform(-8, 8))
        sign, power = int(rng_t.choice([-1, 1])), int(rng_t.integers(1, 30))
        k = sign * 2**power + int(rng_t.integers(-1, 2))
        a = (k - 0.5) * tol
        while Fraction(a) / Fraction(tol) + Fraction(1, 2) >= k:
            a = float(np.nextafter(a, -np.inf))
        while Fraction(float(np.nextafter(a, np.inf))) / Fraction(tol) + Fraction(1, 2) < k:
            a = float(np.nextafter(a, np.inf))
        b = a + tol
        while Fraction(b) - Fraction(a) <= Fraction(tol):
            b = float(np.nextafter(b, np.inf))
        if math.floor(a / tol + 0.5) == math.floor(b / tol + 0.5):
            lex_tol.append({"primary": [a, b], "secondary": [1.0, 0.0], "tol": tol})
    lex_tol += [{"primary": [1e300, 1.0000001e300, 0.0], "secondary": [0.0, 0.0, 0.0],
                 "tol": 1e-10},
                {"primary": [inf, inf, 1.0, -inf], "secondary": [0.0, 0.0, 0.0, 0.0],
                 "tol": inf},
                {"primary": [-0.1, 0.1, 0.6, 0.4], "secondary": [2.0, 1.0, 0.0, 3.0],
                 "tol": 1.0},
                # the counterexample with equal secondary keys: the cells alone decide
                {"primary": [-24.503174978190223, -21.620448510167844], "secondary": [0.0, 0.0],
                 "tol": 2.882726468022379},
                # float cells -8 and -8, exact cells -9 and -8: a ranker on the float cells
                # ties them, and the secondary key would then put the first above the second
                {"primary": [-24.503174978190223, -24.50317497819022], "secondary": [1.0, 0.0],
                 "tol": 2.882726468022379},
                # one exact cell, -8, for a value that needs the exact test and one that does not
                {"primary": [-24.50317497819022, -22.0, -24.0], "secondary": [0.0, 0.0, 0.0],
                 "tol": 2.882726468022379},
                # the same on the positive side: float cells 1 and 1, exact cells 0 and 1, with
                # the second value sure in floating point and then also at an integer
                {"primary": [0.000932683853754969, 0.0013990257806324536],
                 "secondary": [1.0, 0.0], "tol": 0.0018653677075099382},
                {"primary": [0.000932683853754969, 0.0009326838537549691],
                 "secondary": [1.0, 0.0], "tol": 0.0018653677075099382},
                # one exact cell on the exact path, with different secondary keys
                {"primary": [-24.50317497819022, -22.0, -24.0], "secondary": [0.0, 1.0, 2.0],
                 "tol": 2.882726468022379},
                # neighbouring floats whose exact cells, just above 2^53, are one float
                {"primary": [1.7843099673199304e16, 1.7843099673199306e16, 0.0],
                 "secondary": [0.0, 0.0, 0.0], "tol": 1.8142257405942803}]  # fmt: skip
    for c in lex_tol:
        cells = [x if not math.isfinite(x) else
                 (0 if math.isinf(c["tol"]) else
                  math.floor(Fraction(x) / Fraction(c["tol"]) + Fraction(1, 2)))
                 for x in c["primary"]]  # fmt: skip
        keys = list(zip(cells, [x + 0.0 for x in c["secondary"]], strict=True))
        distinct = sorted(set(keys))
        c["rank"] = [distinct.index(x) + 1 for x in keys]
    # risk_floor at counts where n + 1 overflows a 64-bit integer or is not a float, with the
    # expected value from exact arithmetic: R0, or the float nearest eps - 2/(n+1), and the
    # certified value, the largest float not above the exact one
    risk_floor = []
    for r0, n, eps in [(0.3, 9, 0.5), (0.9, 9, 0.5), (1.0, 1, 0.75), (0.0, 1, 0.5),
                       (0.5, 2**31 - 1, 0.1), (0.5, 2**53 + 1, 1e-16), (0.5, 2**63 - 1, 1e-20),
                       (0.5, 2**64 - 1, 1e-20), (0.2, 2**64 - 1, 0.25), (1.0, 3, 0.5),
                       (0.5, 2**53, 2.0**-52), (1.0, 6, 1 / 3), (1.0, 99, 0.2), (1.0, 100, 0.2),
                       (1.0, 1, 0.3), (0.08, 100, 0.1), (1.0, 2**64 - 1, 2.0**-63),
                       (1.0, 2**64 - 1, 5e-324)]:  # fmt: skip
        floor = Fraction(eps) - Fraction(2, n + 1)
        value = r0 if Fraction(r0) <= floor else float(floor)
        exact = min(Fraction(r0), floor)
        certified = float(exact)
        while Fraction(certified) > exact:
            certified = math.nextafter(certified, -math.inf)
        risk_floor.append({"r0": r0, "n": n, "epsilon": eps, "value": value,
                           "certified": certified})  # fmt: skip
    assert all(np.isfinite(c["bound"]) for c in cvar), "every case needs a finite bound"
    # The float results of the Python implementation, which the Rust and Julia implementations
    # must reproduce bit for bit: all three perform the same IEEE operations (tailsvm/SPEC.md).
    for c in cvar:
        c["python"] = float(lower_cvar(c["levels"], c["probs"], c["alpha"])[0])
        # the correctly rounded CVaR of p*, from an independent rational evaluation of form (A)
        q = [Fraction(max(float(x), 0.0)) for x in c["probs"]]
        levels_q = [Fraction(float(v)) for v in c["levels"]]
        exact = lower_cvar_exact(levels_q, [x / sum(q) for x in q], Fraction(c["alpha"]))
        c["rounded"] = float(exact)
        c["python_variational"] = float(
            lower_cvar_variational(c["levels"], c["probs"], c["alpha"])[0]
        )
    data = {"cvar": cvar, "wasserstein1": w1, "conformal": crc, "lexicographic": lex,
            "lexicographic_tol": lex_tol, "cvar_rank": cvar_rank,
            "risk_floor": risk_floor}  # fmt: skip
    # JSON has no infinity: an infinite ranking key is written as the string "inf" or "-inf"
    for c in lex + lex_tol:
        for key in ("primary", "secondary"):
            c[key] = [x if math.isfinite(x) else ("inf" if x > 0 else "-inf") for x in c[key]]
    for c in lex_tol:
        c["tol"] = c["tol"] if math.isfinite(c["tol"]) else "inf"
    text = json.dumps(data, indent=1, allow_nan=False) + "\n"
    (ROOT / "testdata" / "vectors.json").write_text(text)
    # The Python tests read their own copy, so the source archive is self-contained.
    (ROOT / "python" / "tests" / "vectors.json").write_text(text)
    write_rust(data)
    write_julia(data)


def _rs_num(x) -> str:
    x = float(x)
    if math.isinf(x):
        return "f64::INFINITY" if x > 0 else "f64::NEG_INFINITY"
    return repr(x)


def _rs(xs):
    return "&[" + ", ".join(_rs_num(x) for x in xs) + "]"


def _rs2(rows):
    return "&[" + ", ".join(_rs(r) for r in rows) + "]"


def _header(comment: str) -> list[str]:
    """The licence header and the first line of a generated source file."""
    return [f"{comment} Copyright 2026 Saad Qacif",
            f"{comment} SPDX-License-Identifier: Apache-2.0", "",
            f"{comment} Generated by tailsvm/scripts/make_vectors.py; do not edit."]  # fmt: skip


def write_rust(d) -> None:
    L = [*_header("//"),
         "#![allow(dead_code, clippy::approx_constant)]",
         "pub struct Cvar { pub levels: &'static [f64], pub probs: &'static [f64], "
         "pub alpha: f64, pub value: f64, pub bound: f64, pub float_case: bool, "
         "pub python: f64, pub python_variational: f64, pub rounded: f64 }",
         "pub struct W1 { pub levels: &'static [f64], pub p: &'static [f64], "
         "pub q: &'static [f64], pub value: f64 }",
         "pub struct Crc { pub p_bad: &'static [&'static [f64]], "
         "pub y_bad: &'static [&'static [f64]], pub epsilon: f64, pub lambda: f64, "
         "pub feasible: bool, pub float_boundary: bool }",
         "pub struct Lex { pub primary: &'static [f64], pub secondary: &'static [f64], "
         "pub rank: &'static [usize] }",
         "pub struct LexTol { pub primary: &'static [f64], pub secondary: &'static [f64], "
         "pub tol: f64, pub rank: &'static [usize] }",
         "pub struct CvarRank { pub levels: &'static [f64], "
         "pub rows: &'static [&'static [f64]], pub alpha: f64, pub rank: &'static [usize] }",
         "pub struct RiskFloor { pub r0: f64, pub n: u64, pub epsilon: f64, pub value: f64, "
         "pub certified: f64 }",
         "pub const CVAR: &[Cvar] = &["]  # fmt: skip
    L += [f"    Cvar {{ levels: {_rs(c['levels'])}, probs: {_rs(c['probs'])}, "
          f"alpha: {c['alpha']!r}, value: {c['value']!r}, bound: {c['bound']!r}, "
          f"float_case: {str(c['kind'] == 'float').lower()}, python: {c['python']!r}, "
          f"python_variational: {c['python_variational']!r}, rounded: {c['rounded']!r} }},"
          for c in d["cvar"]]  # fmt: skip
    L += ["];", "pub const W1S: &[W1] = &["]
    L += [f"    W1 {{ levels: {_rs(c['levels'])}, p: {_rs(c['p'])}, q: {_rs(c['q'])}, "
          f"value: {c['value']!r} }}," for c in d["wasserstein1"]]  # fmt: skip
    L += ["];", "pub const CRC: &[Crc] = &["]
    L += [f"    Crc {{ p_bad: {_rs2(c['p_bad'])}, y_bad: {_rs2(c['y_bad'])}, "
          f"epsilon: {c['epsilon']!r}, lambda: {c['lambda']!r}, "
          f"feasible: {str(c['feasible']).lower()}, "
          f"float_boundary: {str(c.get('float_boundary', False)).lower()} }},"
          for c in d["conformal"]]  # fmt: skip
    L += ["];", "pub const LEX: &[Lex] = &["]
    L += [f"    Lex {{ primary: {_rs(c['primary'])}, secondary: {_rs(c['secondary'])}, "
          f"rank: &{c['rank']} }}," for c in d["lexicographic"]]  # fmt: skip
    L += ["];", "pub const LEX_TOL: &[LexTol] = &["]
    L += [f"    LexTol {{ primary: {_rs(c['primary'])}, secondary: {_rs(c['secondary'])}, "
          f"tol: {_rs_num(c['tol'])}, rank: &{c['rank']} }},"
          for c in d["lexicographic_tol"]]  # fmt: skip
    L += ["];", "pub const CVAR_RANK: &[CvarRank] = &["]
    L += [f"    CvarRank {{ levels: {_rs(c['levels'])}, rows: {_rs2(c['rows'])}, "
          f"alpha: {c['alpha']!r}, rank: &{c['rank']} }}," for c in d["cvar_rank"]]  # fmt: skip
    L += ["];", "pub const RISK_FLOOR: &[RiskFloor] = &["]
    L += [f"    RiskFloor {{ r0: {c['r0']!r}, n: {c['n']}, epsilon: {c['epsilon']!r}, "
          f"value: {c['value']!r}, certified: {c['certified']!r} }},"
          for c in d["risk_floor"]]  # fmt: skip
    L += ["];"]
    (ROOT / "rust" / "tests" / "vectors" / "mod.rs").write_text("\n".join(L) + "\n")


def _jl_num(x) -> str:
    x = float(x)
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return repr(x)


def _jl(xs):
    return "[" + ", ".join(_jl_num(x) for x in xs) + "]"


def _jl2(rows):
    return "[" + ", ".join(_jl(r) for r in rows) + "]"


def write_julia(d) -> None:
    L = [*_header("#"), "const CVAR = ["]
    L += [f"    (levels = {_jl(c['levels'])}, probs = {_jl(c['probs'])}, alpha = {c['alpha']!r}, "
          f"value = {c['value']!r}, bound = {c['bound']!r}, python = {c['python']!r}, "
          f"python_variational = {c['python_variational']!r}, "
          f"float_case = {str(c['kind'] == 'float').lower()}, exact = {_exact(c)}),"
          for c in d["cvar"]]  # fmt: skip
    L += ["]", "const W1S = ["]
    L += [f"    (levels = {_jl(c['levels'])}, p = {_jl(c['p'])}, q = {_jl(c['q'])}, "
          f"value = {c['value']!r})," for c in d["wasserstein1"]]  # fmt: skip
    L += ["]", "const CRC = ["]
    L += [f"    (p_bad = {_jl2(c['p_bad'])}, y_bad = {_jl2(c['y_bad'])}, "
          f"epsilon = {c['epsilon']!r}, lambda = {c['lambda']!r}, "
          f"feasible = {str(c['feasible']).lower()}),"
          for c in d["conformal"]]  # fmt: skip
    L += ["]", "const LEX = ["]
    L += [f"    (primary = {_jl(c['primary'])}, secondary = {_jl(c['secondary'])}, "
          f"rank = {c['rank']})," for c in d["lexicographic"]]  # fmt: skip
    L += ["]", "const LEX_TOL = ["]
    L += [f"    (primary = {_jl(c['primary'])}, secondary = {_jl(c['secondary'])}, "
          f"tol = {_jl_num(c['tol'])}, rank = {c['rank']}),"
          for c in d["lexicographic_tol"]]  # fmt: skip
    L += ["]", "const RISK_FLOOR = ["]
    L += [f"    (r0 = {c['r0']!r}, n = {c['n']}, epsilon = {c['epsilon']!r}, "
          f"value = {c['value']!r}, certified = {c['certified']!r}),"
          for c in d["risk_floor"]]  # fmt: skip
    L += ["]"]
    (ROOT / "julia" / "test" / "vectors.jl").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
