"""Step 9: conformal risk control on the Jester dense block (hypothesis H3).

Stage "dev" reads training users only: an 80/20 split of them chooses C by validation log loss and
shows the calibration curves. Stage "test" fits on all training users with the dev choice and
applies the preregistered analysis to the test users; it refuses to run without
PREREGISTRATION.md.

For each user the candidates are the 10 dense-block jokes. A joke is recommended when its
predicted dislike probability is below 1 - l; the loss is the number of recommended disliked
jokes / 10, a harmful exposure per candidate joke. It is the quantity that conformal risk
control guarantees; it is not the share of recommended jokes that are disliked, which is
reported next to it (added after the audit of Dec 26, 2026, a reporting change only). Three
rules pick l on calibration users and are scored on the other users:

* crc: conformal risk control at level eps (src/rasvm/conformal.py);
* plug-in: smallest l whose model-predicted risk, mean_i sum_j p_ij 1[p_ij < 1 - l] / 10, is <= eps;
* fixed: l = 0.5 (recommend a joke when P(dislike) < 0.5).

Calibration and evaluation users are split 50/50 at random, N_SPLITS times.

Usage: python experiments/jester_crc.py --root data --stage dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rasvm.conformal import GRID, in_set, recommended_dislike_share, risk_control, set_losses
from rasvm.data.jester import Jester1, dense_block_split, split_users
from rasvm.metrics import brier, ece
from rasvm.models.jester_svm import DENSE, DenseBlockSVM

CUT = -5.0
EPS = (0.05, 0.10, 0.15)
C_GRID = (0.001, 0.01, 0.1, 1.0)
N_SPLITS = 500
ROOT = Path(__file__).resolve().parents[1]


def rules(p, y, eps, rng_seed):
    """One row per split and rule with the realised evaluation risk and mean set size."""
    L = set_losses(p, y)  # users x grid
    pred = set_losses(p, p)  # model-predicted loss curves
    n = len(p)
    out = []
    for s in range(N_SPLITS):
        perm = np.random.default_rng([rng_seed, s]).permutation(n)
        cal, ev = perm[: n // 2], perm[n // 2 :]
        ok = np.flatnonzero(pred[cal].mean(axis=0) <= eps)
        lams = {"crc": risk_control(L[cal], eps), "plug-in": float(GRID[ok[0]]), "fixed": 0.5}
        for rule, lam in lams.items():
            g = np.searchsorted(GRID, lam)
            sizes = in_set(p[ev], GRID[g]).sum(axis=1)
            out.append({"eps": eps, "split": s, "rule": rule, "lam": lam,
                        "risk": L[ev, g].mean(), "set_size": sizes.mean(),
                        "rec_dislike": recommended_dislike_share(p[ev], y[ev], GRID[g]),
                        "empty_share": (sizes == 0).mean()})  # fmt: skip
    return out


def summarise(df: pd.DataFrame) -> list[str]:
    L = ["Realised risk is disliked recommended jokes per candidate joke (the guaranteed "
         "quantity). Dislike share is disliked recommended jokes over recommended jokes, pooled "
         "over the evaluation users of a split; it is not controlled.", "",
         "| eps | rule | mean l | mean realised risk | 95% range over splits "
         "| share of splits with risk > eps | mean set size | dislike share among recommended "
         "| users with an empty set |",
         "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (eps, rule), h in df.groupby(["eps", "rule"], sort=False):
        lo, hi = np.quantile(h.risk, [0.025, 0.975])
        L.append(f"| {eps} | {rule} | {h.lam.mean():.3f} | {h.risk.mean():.4f} | "
                 f"[{lo:.4f}, {hi:.4f}] | {(h.risk > eps).mean():.3f} | "
                 f"{h.set_size.mean():.2f} | {h.rec_dislike.mean():.4f} | "
                 f"{h.empty_share.mean():.3f} |")  # fmt: skip
    return L


def complete(R):
    return ~np.isnan(R[:, DENSE]).any(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--stage", choices=["dev", "test"], required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    R = Jester1(args.root).matrix()
    split = dense_block_split(R, test_frac=0.2, seed=0)
    if args.stage == "dev":
        tr = split.train
        a, b = split_users(len(tr), 0.2, seed=1)
        fit_rows, val = tr[a], tr[b][complete(tr[b])]
        hist = val.copy()
        hist[:, DENSE] = np.nan
        y = val[:, DENSE] <= CUT
        lines, best = [], None
        for C in C_GRID:
            p = DenseBlockSVM(cut=CUT, C=C).fit(fit_rows).predict_proba(hist)
            ll = -np.mean(np.where(y, np.log(p), np.log1p(-p)))
            lines.append(f"| {C} | {ll:.4f} | {brier(p.ravel(), y.ravel()):.4f} | "
                         f"{ece(p.ravel(), y.ravel()):.4f} |")  # fmt: skip
            if best is None or ll < best[0]:
                best = (ll, C, p)
            print(C, ll, flush=True)
        _, C, p = best
        df = pd.DataFrame([r for eps in EPS for r in rules(p, y.astype(float), eps, 1)])
        (out / "jester_choice.json").write_text(json.dumps({"C": C, "cut": CUT}) + "\n")
        md = ["# Jester dense block, development (training users only)", "",
              "Generated by `experiments/jester_crc.py --stage dev`. 80/20 split of the training "
              f"users; {len(val)} validation users with all 10 jokes rated. Dislike = rating <= "
              f"{CUT}.", "", "| C | log loss | Brier | ECE |", "|---|---|---|---|", *lines, "",
              f"Chosen C = {C}. Rules on the validation users, {N_SPLITS} random splits:", "",
              *summarise(df)]  # fmt: skip
        (out / "jester_dev.md").write_text("\n".join(md) + "\n")
        return
    if not (ROOT / "PREREGISTRATION.md").exists():
        raise SystemExit("PREREGISTRATION.md is missing: the test stage is preregistered")
    choice = json.loads((out / "jester_choice.json").read_text())
    keep = complete(R[split.test_users])
    hist, y = split.history[keep], split.targets[keep] <= choice["cut"]
    p = DenseBlockSVM(cut=choice["cut"], C=choice["C"]).fit(split.train).predict_proba(hist)
    df = pd.DataFrame([r for eps in EPS for r in rules(p, y.astype(float), eps, 2)])
    df.to_csv(out / "jester_test.csv", index=False, float_format="%.6f")
    md = ["# Jester dense block, test users (preregistered H3)", "",
          f"Generated by `experiments/jester_crc.py --stage test`. {int(keep.sum())} test users "
          f"with all 10 jokes rated ({int((~keep).sum())} dropped). C = {choice['C']}, dislike = "
          f"rating <= {choice['cut']}. Base rate of dislike {y.mean():.4f}; Brier "
          f"{brier(p.ravel(), y.ravel()):.4f}, ECE {ece(p.ravel(), y.ravel()):.4f}.", "",
          *summarise(df)]  # fmt: skip
    (out / "jester_test.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
