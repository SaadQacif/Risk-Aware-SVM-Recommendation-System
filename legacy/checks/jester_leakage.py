"""Reproduces errata A2, B3 and C6 for the Jester part of the original notebook.

Usage: python legacy/checks/jester_leakage.py --root data
"""

import argparse

import numpy as np
import pandas as pd

from rasvm.data import ensure

DENSE = [5, 7, 8, 13, 15, 16, 17, 18, 19, 20]


def main(root: str) -> None:
    d = ensure(root, "jester-1")
    frames = [pd.read_excel(d / f"jester-data-{k}.xls", header=None) for k in (1, 2, 3)]
    R = pd.concat(frames, ignore_index=True).iloc[:, 1:101].replace(99, np.nan).to_numpy(float)
    print(f"users {R.shape[0]}, ratings {int(np.isfinite(R).sum())}")

    joke_mean = np.nanmean(R, axis=0)
    rng = np.random.default_rng(0)
    uu, jj = np.where(np.isfinite(R))
    pick = rng.choice(len(uu), 200_000, replace=False)
    u, j = uu[pick], jj[pick]
    rating = R[u, j]
    label = rating > 0
    deviation = rating - joke_mean[j]  # notebook feature 'rating_deviation'
    rule = (deviation + joke_mean[j]) > 0  # 'joke_mean_rating' is also a feature
    print(
        f"accuracy of rating_deviation + joke_mean > 0 (no learning): {(rule == label).mean():.4f}"
    )

    perm = rng.permutation(len(u))
    test, train = perm[:40_000], perm[40_000:]
    share = np.isin(u[test], np.unique(u[train])).mean()
    print(f"test rows whose user is also in train (row-level split): {share:.4f}")

    cover = np.isfinite(R).mean(axis=0)
    print(f"coverage of the 10 dense jokes: min {cover[np.array(DENSE) - 1].min():.4f}")
    print(
        f"users who rated all 10: {np.isfinite(R[:, np.array(DENSE) - 1]).all(axis=1).mean():.4f}"
    )

    # CVaR as coded in cell 59: mean(err[err >= VaR]). With a tie at VaR = 0 it averages all rows.
    err = np.r_[np.zeros(9700), rng.uniform(0, 1, 300)]
    a = 0.90
    var = np.quantile(err, a, method="inverted_cdf")  # lower a-quantile, a minimiser below
    coded = err[err >= var].mean()
    ru = var + np.maximum(err - var, 0).mean() / (1 - a)  # Rockafellar-Uryasev
    worst = np.sort(err)[::-1][: round((1 - a) * len(err))].mean()  # mean of the worst 10%
    assert abs(ru - worst) < 1e-12
    print(f"toy losses: VaR90 {var:.3f}, coded CVaR90 {coded:.4f}, correct CVaR90 {ru:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    main(ap.parse_args().root)
