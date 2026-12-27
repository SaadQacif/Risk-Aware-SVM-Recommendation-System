"""Conformal risk control when the calibration data are missing at random or not.

In the synthetic world with item-specific scales (fitted to u1.base), a practitioner calibrates
on what they can see: each user's held-out observed ratings. For user i with m_i held-out items,
the calibration loss is

    L_i(l) = #{held-out j : p_bad_ij < 1 - l, r_ij <= 2} / m_i.

The quantity they care about is the disliked share of the same rule on the user's catalogue C_i
(items not in the user's training ratings). Two versions are reported, since under self-selection
they differ (audit of Dec 26, 2026):

    realised  T_i(l) = sum_{j in C_i, p_bad_ij < 1 - l} 1[r_ij <= 2] / |C_i|, with r_ij the rating
              already drawn in the simulated world (observed or not);
    fresh     F_i(l) = sum_{j in C_i, p_bad_ij < 1 - l} P_true(r_ij <= 2) / |C_i|, the risk for a
              newly drawn rating.

Under "mar" the held-out items are a uniform sample of C_i, so E[L_i(l) | l] = E[T_i(l) | l]
(docs/theory.md, Proposition 9) and the CRC guarantee carries over to the realised risk. Under
self-selection the unobserved ratings lean low, so the realised risk can exceed the fresh one.
Self-selection is run at three strengths, rho_gamma = rho ** gamma with gamma in {0.5, 1, 2}
(gamma = 1 is the setting of the preregistered report). Calibration and evaluation users are split
at random, 200 times per world draw.

Usage: python experiments/crc_synthetic.py --root data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import BAD, genres_frame, make

from rasvm.conformal import GRID, risk_control
from rasvm.data.movielens import MovieLens100K
from rasvm.risk import prob_at_most
from rasvm.synthetic import LEVELS, RHO, fit_world

EPS = (0.02, 0.05, 0.1)
N_SPLITS = 200
MIN_HELD = 5
N_USERS = 400
GAMMAS = (0.5, 1.0, 2.0)


def user_curves(p_bad, weight, total):
    """sum over items with p_bad < 1 - l of weight, divided by total, at every l in GRID."""
    order = np.argsort(p_bad)
    p, w = p_bad[order], weight[order]
    cum = np.r_[0.0, np.cumsum(w)]
    n_in = np.searchsorted(p, 1.0 - GRID, side="left")  # items with p < 1 - l
    return cum[n_in] / total


def run(world, genres, params, n_per_user, pop, mode, seed, gamma=1.0):
    rng = np.random.default_rng([seed, 7, 0 if mode == "mar" else 1])
    R = world.sample_ratings(rng)
    rho = tuple(np.asarray(RHO) ** gamma)
    obs = world.observe(R, n_per_user, mode, rng, pop=pop, rho=rho)
    hold = rng.random(len(obs)) < 0.10
    train, held = obs[~hold].reset_index(drop=True), obs[hold].reset_index(drop=True)
    model = make("frank_hall_svm", params, genres).fit(train)
    items_seen = np.unique(train.item)
    b_seen = pd.Index(world.items).get_indexer(items_seen)
    counts = held.groupby("user").size()
    users = counts.index[counts >= MIN_HELD].to_numpy()
    users = rng.choice(users, size=min(N_USERS, len(users)), replace=False)
    trained = set(zip(train.user, train.item, strict=True))
    L, T, F = [], [], []
    for u in users:
        h = held[held.user == u]
        h = h[h.item.isin(items_seen)]
        lv, P = model.predict_dist(h.user.to_numpy(), h.item.to_numpy())
        L.append(user_curves(prob_at_most(lv, P, BAD), (h.rating <= BAD).to_numpy(float), len(h)))
        keep = np.array([(u, it) not in trained for it in items_seen])
        its, b = items_seen[keep], b_seen[keep]
        a = int(np.searchsorted(world.users, u))
        lv, P = model.predict_dist(np.full(len(its), u), its)
        pb = prob_at_most(lv, P, BAD)
        tb = prob_at_most(LEVELS, world.dist(np.full(len(b), a), b), BAD)
        F.append(user_curves(pb, tb, len(its)))
        T.append(user_curves(pb, (R[a, b] <= BAD).astype(float), len(its)))
    L, T, F = np.array(L), np.array(T), np.array(F)
    rows = []
    n = len(users)
    for eps in EPS:
        for s in range(N_SPLITS):
            perm = np.random.default_rng([seed, s]).permutation(n)
            cal, ev = perm[: n // 2], perm[n // 2 :]
            lam = risk_control(L[cal], eps)
            g = np.searchsorted(GRID, lam)
            rows.append({"mode": mode, "gamma": gamma if mode == "mnar" else 0.0, "seed": seed,
                         "eps": eps, "split": s, "lam": lam, "observed_risk": L[ev, g].mean(),
                         "realised_risk": T[ev, g].mean(),
                         "fresh_risk": F[ev, g].mean()})  # fmt: skip
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    ml = MovieLens100K(args.root)
    genres = genres_frame(ml)
    out = Path(args.out)
    params = json.loads((out / "dev_choices.json").read_text())["u1"]["params"]["frank_hall_svm"]
    train = ml.fold("u1").train
    world = fit_world(train, item_scale=True)
    n_per_user = train.groupby("user").size().reindex(world.users).to_numpy()
    pop = train.groupby("item").size().reindex(world.items).fillna(0).to_numpy() + 1.0
    rows = []
    for mode, gamma in [("mar", 1.0)] + [("mnar", g) for g in GAMMAS]:
        for seed in args.seeds:
            rows += run(world, genres, params, n_per_user, pop, mode, seed, gamma)
            print(mode, gamma, seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "crc_synthetic.csv", index=False, float_format="%.6f")
    g = df.groupby(["mode", "gamma", "eps"])
    L = ["# Conformal risk control in the synthetic world", "",
         "Generated by `experiments/crc_synthetic.py`. Model: Frank-Hall SVM with the u1 "
         f"development choice {json.dumps(params)}. {N_SPLITS} random calibration/evaluation "
         f"splits of up to {N_USERS} users for each of {len(args.seeds)} world draws.", "",
         "Every risk is disliked recommended items per candidate item. Observed: on held-out "
         "rated items (what a practitioner can measure). Realised: on the user's catalogue, with "
         "the ratings already drawn in the simulated world. Fresh: on the catalogue, for a newly "
         "drawn rating. Self-selection strength gamma scales log rho; gamma = 1 is the setting "
         "of the preregistered report. The guarantee targets mean observed risk <= eps; it "
         "carries over to the realised risk only at random.", "",
         "| missingness | gamma | eps | mean l_hat | mean observed risk | mean realised risk "
         "| mean fresh risk | share of splits with realised risk > eps |",
         "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (mode, gamma, eps), h in g:
        gm = "" if mode == "mar" else f"{gamma:g}"
        L.append(f"| {mode} | {gm} | {eps} | {h.lam.mean():.3f} | {h.observed_risk.mean():.4f} | "
                 f"{h.realised_risk.mean():.4f} | {h.fresh_risk.mean():.4f} | "
                 f"{(h.realised_risk > eps).mean():.3f} |")  # fmt: skip
    (out / "crc_synthetic.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
