"""Numerical audit of the study code against the exact decisions of tailsvm 0.2.1.

The study package src/rasvm, which produced every table in results/, makes two decisions in
floating point that tailsvm now makes exactly:

1. the CVaR ranker treats two CVaR values as tied when they agree to 12 decimals
   (rasvm.rankers.lexicographic), where tailsvm 0.2.1 ranks the exact pairs of CVaR and mean of
   every distribution (tailsvm.cvar_rank, the corollary to Theorem 19);
2. conformal risk control compares the inflated calibration risk with the target in floating
   point (rasvm.conformal.risk_control), where tailsvm decides the inequality in rationals.

This script reruns one study step with both functions wrapped. The wrappers return exactly what
the study functions return, so the step writes the same files, and they record, for every call,
whether the exact decision would differ: whether rounding merged CVaR values that are not equal
(and so changed the tie classes the metrics average over), and whether the exact smallest grid
point meeting the target differs from the one chosen. The losses passed to risk_control are
counts over m candidates; their exact values c/m are recovered from the floats as the unique
fractions with denominator at most 10^4 within 10^-12 (m is at most 1,682 in every study step).

With --exact before the step name, the wrappers return the exact decisions instead, so that the
step writes the tables the study would have produced with exact ties and an exact conformal
test, to be compared with results/.

Usage: python experiments/numerics_audit.py [--exact] <step> [step arguments], for instance
       cp -r results /tmp/audit && python experiments/numerics_audit.py main --root data \
           --out /tmp/audit
(a step reads earlier outputs such as dev_choices.json from its --out directory). The counts are
printed as one JSON line at the end.
"""

from __future__ import annotations

import json
import runpy
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

import rasvm.conformal as conformal
import rasvm.rankers as rankers

COUNTS = {
    "cvar_rankings": 0,
    "cvar_rankings_changed": 0,
    "cvar_pairs_merged": 0,
    "exact_rankings": 0,
    "exact_rankings_changed": 0,
    "exact_items_moved": 0,
    "risk_control_calls": 0,
    "risk_control_near_boundary": 0,
    "risk_control_changed": 0,
    "risk_control_max_grid_shift": 0,
}
EXACT = False
_study_lexicographic = rankers.lexicographic
_study_risk_control = conformal.risk_control
_study_score = rankers.score


def _dense(p: np.ndarray, s: np.ndarray) -> np.ndarray:
    order = np.lexsort((s, p))
    new = np.r_[True, (np.diff(p[order]) != 0) | (np.diff(s[order]) != 0)]
    out = np.empty(len(p))
    out[order] = np.cumsum(new)
    return out


def lexicographic(primary, secondary):
    out = _study_lexicographic(primary, secondary)
    p = np.asarray(primary, float) + 0.0
    exact = _dense(p, np.asarray(secondary, float))
    COUNTS["cvar_rankings"] += 1
    if not np.array_equal(out, exact):
        COUNTS["cvar_rankings_changed"] += 1
        u = np.unique(p)
        r = np.unique(np.round(u, 12))
        COUNTS["cvar_pairs_merged"] += len(u) - len(r)
    return exact if EXACT else out


def score(name, levels, P, param=None, cut=2.0):
    """The study's score, and for the CVaR ranker the dense ranks of the exact pairs of CVaR and
    mean from tailsvm.cvar_rank, which no rounding can reverse."""
    out = _study_score(name, levels, P, param, cut)
    if name != "cvar":
        return out
    from tailsvm import cvar_rank

    # the study's own ranks, from its 12-decimal ties, whichever mode the wrappers are in
    out = _study_lexicographic(rankers.lower_cvar(levels, P, param), rankers.mean(levels, P))
    exact = cvar_rank(levels, P, param).astype(float)
    COUNTS["exact_rankings"] += 1
    if not np.array_equal(np.asarray(out, float), exact):
        COUNTS["exact_rankings_changed"] += 1
        COUNTS["exact_items_moved"] += int(np.sum(np.asarray(out, float) != exact))
    return exact if EXACT else out


def _exact(x: float) -> Fraction:
    f = Fraction(x).limit_denominator(10_000)
    if abs(float(f) - x) > 1e-12:
        raise AssertionError(f"loss {x!r} is not a count over at most 10^4 candidates")
    return f


def _meets(L: np.ndarray, g: int, target: Fraction) -> bool:
    return sum((_exact(x) for x in L[:, g]), Fraction(0)) <= target


def risk_control(cal_losses, eps, grid=conformal.GRID, B=1.0):
    lam = _study_risk_control(cal_losses, eps, grid, B)
    L = np.asarray(cal_losses, float)
    n = L.shape[0]
    target = Fraction(float(eps)) * (n + 1) - Fraction(B)
    # The float sum of n losses in [0, 1] is within n * 2^-52 * n of the exact one, far below
    # 1e-6 for every study step, so the exact test is needed only where the float margin is
    # smaller than that; elsewhere the float comparison is the exact decision.
    margin = L.sum(axis=0) - (float(eps) * (n + 1) - B)
    slack = 1e-6
    exact_lam = 1.0
    for g in range(L.shape[1]):
        if margin[g] < -slack or (abs(margin[g]) <= slack and _meets(L, g, target)):
            exact_lam = float(grid[g])
            break
    COUNTS["risk_control_calls"] += 1
    COUNTS["risk_control_near_boundary"] += int(np.sum(np.abs(margin) <= slack))
    if exact_lam != lam:
        COUNTS["risk_control_changed"] += 1
        shift = abs(int(np.searchsorted(grid, exact_lam)) - int(np.searchsorted(grid, lam)))
        COUNTS["risk_control_max_grid_shift"] = max(COUNTS["risk_control_max_grid_shift"], shift)
    return exact_lam if EXACT else lam


def main() -> None:
    global EXACT
    args = sys.argv[1:]
    if args and args[0] == "--exact":
        EXACT, args = True, args[1:]
    step = args[0]
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    rankers.lexicographic = lexicographic
    rankers.score = score
    conformal.risk_control = risk_control
    sys.argv = [str(here / f"{step}.py"), *args[1:]]
    runpy.run_path(sys.argv[0], run_name="__main__")
    print(json.dumps({"step": step, "exact": EXACT, **COUNTS}))


if __name__ == "__main__":
    main()
