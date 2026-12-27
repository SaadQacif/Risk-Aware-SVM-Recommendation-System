"""Write the shared test vectors for the Python, Rust and Julia implementations.

CVaR and Wasserstein-1 cases are computed in exact rational arithmetic; conformal cases use the
exact infimum of the Python implementation on inputs with few decimals. The same cases are
written as JSON (testdata/vectors.json) and as source files for the Rust and Julia tests, so
neither needs a parser. All inputs are synthetic.

Usage: python tailsvm/scripts/make_vectors.py
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from tailsvm import ConformalRiskControl, lower_cvar_exact
from tailsvm.rankers import lexicographic

ROOT = Path(__file__).resolve().parents[1]


def w1_exact(levels, p, q):
    Fp = Fq = Fraction(0)
    total = Fraction(0)
    for j in range(len(levels) - 1):
        Fp += p[j]
        Fq += q[j]
        total += (levels[j + 1] - levels[j]) * abs(Fp - Fq)
    return total


def _cvar_case(levels, p, alpha, value) -> dict:
    return {"levels": levels, "probs": [float(x) for x in p], "alpha": float(alpha),
            "value": float(value), "exact": str(value),
            "probs_exact": [str(Fraction(x)) for x in p],
            "alpha_exact": str(Fraction(alpha))}  # fmt: skip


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
        lam = ConformalRiskControl(eps).fit(p, y).lambda_
        crc.append({"p_bad": p.tolist(), "y_bad": y.tolist(), "epsilon": eps, "lambda": lam})
    for _ in range(10):
        n = int(rng.integers(2, 9))
        primary = np.round(rng.integers(0, 4, n) / 2.0, 1).tolist()
        secondary = np.round(rng.random(n), 3).tolist()
        lex.append({"primary": primary, "secondary": secondary,
                    "rank": lexicographic(primary, secondary).tolist()})  # fmt: skip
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
    crc.append({"p_bad": p.tolist(), "y_bad": y.tolist(), "epsilon": 0.09,
                "lambda": ConformalRiskControl(0.09).fit(p, y).lambda_})  # fmt: skip
    data = {"cvar": cvar, "wasserstein1": w1, "conformal": crc, "lexicographic": lex}
    text = json.dumps(data, indent=1) + "\n"
    (ROOT / "testdata" / "vectors.json").write_text(text)
    # The Python tests read their own copy, so the source archive is self-contained.
    (ROOT / "python" / "tests" / "vectors.json").write_text(text)
    write_rust(data)
    write_julia(data)


def _rs(xs):
    return "&[" + ", ".join(repr(float(x)) for x in xs) + "]"


def _rs2(rows):
    return "&[" + ", ".join(_rs(r) for r in rows) + "]"


def write_rust(d) -> None:
    L = ["// Generated by tailsvm/scripts/make_vectors.py; do not edit.",
         "#![allow(dead_code, clippy::approx_constant)]",
         "pub struct Cvar { pub levels: &'static [f64], pub probs: &'static [f64], "
         "pub alpha: f64, pub value: f64 }",
         "pub struct W1 { pub levels: &'static [f64], pub p: &'static [f64], "
         "pub q: &'static [f64], pub value: f64 }",
         "pub struct Crc { pub p_bad: &'static [&'static [f64]], "
         "pub y_bad: &'static [&'static [f64]], pub epsilon: f64, pub lambda: f64 }",
         "pub struct Lex { pub primary: &'static [f64], pub secondary: &'static [f64], "
         "pub rank: &'static [f64] }",
         "pub const CVAR: &[Cvar] = &["]  # fmt: skip
    L += [f"    Cvar {{ levels: {_rs(c['levels'])}, probs: {_rs(c['probs'])}, "
          f"alpha: {c['alpha']!r}, value: {c['value']!r} }}," for c in d["cvar"]]  # fmt: skip
    L += ["];", "pub const W1S: &[W1] = &["]
    L += [f"    W1 {{ levels: {_rs(c['levels'])}, p: {_rs(c['p'])}, q: {_rs(c['q'])}, "
          f"value: {c['value']!r} }}," for c in d["wasserstein1"]]  # fmt: skip
    L += ["];", "pub const CRC: &[Crc] = &["]
    L += [f"    Crc {{ p_bad: {_rs2(c['p_bad'])}, y_bad: {_rs2(c['y_bad'])}, "
          f"epsilon: {c['epsilon']!r}, lambda: {c['lambda']!r} }},"
          for c in d["conformal"]]  # fmt: skip
    L += ["];", "pub const LEX: &[Lex] = &["]
    L += [f"    Lex {{ primary: {_rs(c['primary'])}, secondary: {_rs(c['secondary'])}, "
          f"rank: {_rs(c['rank'])} }}," for c in d["lexicographic"]]  # fmt: skip
    L += ["];"]
    (ROOT / "rust" / "tests" / "vectors" / "mod.rs").write_text("\n".join(L) + "\n")


def _jl(xs):
    return "[" + ", ".join(repr(float(x)) for x in xs) + "]"


def _jl2(rows):
    return "[" + ", ".join(_jl(r) for r in rows) + "]"


def write_julia(d) -> None:
    L = ["# Generated by tailsvm/scripts/make_vectors.py; do not edit.", "const CVAR = ["]
    L += [f"    (levels = {_jl(c['levels'])}, probs = {_jl(c['probs'])}, alpha = {c['alpha']!r}, "
          f"value = {c['value']!r}, exact = {_exact(c)})," for c in d["cvar"]]  # fmt: skip
    L += ["]", "const W1S = ["]
    L += [f"    (levels = {_jl(c['levels'])}, p = {_jl(c['p'])}, q = {_jl(c['q'])}, "
          f"value = {c['value']!r})," for c in d["wasserstein1"]]  # fmt: skip
    L += ["]", "const CRC = ["]
    L += [f"    (p_bad = {_jl2(c['p_bad'])}, y_bad = {_jl2(c['y_bad'])}, "
          f"epsilon = {c['epsilon']!r}, lambda = {c['lambda']!r}),"
          for c in d["conformal"]]  # fmt: skip
    L += ["]", "const LEX = ["]
    L += [f"    (primary = {_jl(c['primary'])}, secondary = {_jl(c['secondary'])}, "
          f"rank = {_jl(c['rank'])})," for c in d["lexicographic"]]  # fmt: skip
    L += ["]"]
    (ROOT / "julia" / "test" / "vectors.jl").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
