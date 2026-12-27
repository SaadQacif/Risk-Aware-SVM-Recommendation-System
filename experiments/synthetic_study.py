"""Step 6: the synthetic world, where true rating distributions are known for every pair.

The world is fitted to u1.base only (src/rasvm/synthetic.py). For each missingness mode
("mar", "mnar") and each replicate seed:

1. draw a full rating matrix from the world and observe as many items per user as in u1.base;
2. hold out 10% of the observed ratings (an offline test set, as a practitioner would have);
3. fit the four distributional models on the other 90% with the development choices for u1;
4. on 300 random users, over every item they did not observe (the full catalogue, restricted to
   items seen in training), compare predicted and true distributions: W1, CVaR_a error, and
   whether Theorem 2's bound |CVaR error| <= W1 / a holds pair by pair;
5. for each ranker, compute the true expected bad rate of the top-10 list over that catalogue,
   E[ sum_{j in top 10} P_true(r_j <= 2) ] / 10, and the true mean rating of the list, and
   compare with what protocol P1 on the observed held-out set reports for the same model.

Usage: python experiments/synthetic_study.py --root data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import BAD, K, genres_frame, make, ranker_tables

from rasvm.data.movielens import MovieLens100K
from rasvm.metrics import topk_inclusion
from rasvm.rankers import all_rankers, lexicographic, score
from rasvm.risk import lower_cvar, mean, prob_at_most, wasserstein1
from rasvm.synthetic import LEVELS, fit_world

N_EVAL_USERS = 300
A_CHECK = (0.1, 0.3)


def topk_value(scores_by_user, values_by_user) -> float:
    """Mean over users of the tie-aware expected mean of `values` over the top K."""
    out = [
        (topk_inclusion(s, K) * v).sum() / K
        for s, v in zip(scores_by_user, values_by_user, strict=True)
    ]
    return float(np.mean(out))


def run(ml, genres, choices, mode, seed, world, pop, n_per_user, wname) -> list[dict]:
    rng = np.random.default_rng([seed, 0 if mode == "mar" else 1, int(wname == "item-scale")])
    R = world.sample_ratings(rng)
    obs = world.observe(R, n_per_user, mode, rng, pop=pop)
    hold = rng.random(len(obs)) < 0.10
    train, held = obs[~hold].reset_index(drop=True), obs[hold].reset_index(drop=True)
    items_seen = np.unique(train.item)
    uidx = rng.choice(len(world.users), size=N_EVAL_USERS, replace=False)
    seen = set(zip(obs.user, obs.item, strict=True))
    b_seen = pd.Index(world.items).get_indexer(items_seen)
    rows = []
    for name, params in choices["params"].items():
        m = make(name, params, genres).fit(train)
        # offline P1 on the observed held-out set
        lv, Ph = m.predict_dist(held.user.to_numpy(), held.item.to_numpy())
        p1 = ranker_tables(held, lv, Ph)
        # full-catalogue truth
        stats = {"w1": [], "ratio": [], "viol": 0, "n": 0}
        cerr = {a: [] for a in A_CHECK}
        rank_scores = {tag: [] for tag in p1}
        true_bad, true_mean, ora_bad = [], [], []
        for a in uidx:
            u = world.users[a]
            keep = np.array([(u, it) not in seen for it in items_seen])
            b = b_seen[keep]
            its = items_seen[keep]
            _, P = m.predict_dist(np.full(len(its), u), its)
            T = world.dist(np.full(len(b), a), b)
            w1 = wasserstein1(LEVELS, P, T)
            stats["w1"].append(w1.mean())
            for al in A_CHECK:
                e = np.abs(lower_cvar(LEVELS, P, al) - lower_cvar(LEVELS, T, al))
                cerr[al].append(e.mean())
                stats["viol"] += int((e > w1 / al + 1e-9).sum())
                stats["ratio"].append(np.mean(e * al / np.maximum(w1, 1e-12)))
            stats["n"] += len(b)
            for name_r, param in all_rankers():
                tag = name_r if param is None else f"{name_r}_{param}"
                rank_scores[tag].append(score(name_r, LEVELS, P, param, cut=BAD))
            true_bad.append(prob_at_most(LEVELS, T, BAD))
            true_mean.append(mean(LEVELS, T))
            ora_bad.append(lexicographic(lower_cvar(LEVELS, T, 0.1), mean(LEVELS, T)))
        base = {"world": wname, "mode": mode, "seed": seed, "model": name,
                "w1": np.mean(stats["w1"]),
                **{f"cvar_err_{al}": np.mean(cerr[al]) for al in A_CHECK},
                "bound_violations": stats["viol"],
                "bound_use": np.mean(stats["ratio"])}  # fmt: skip
        for tag, sc in rank_scores.items():
            rows.append({
                **base, "ranker": tag,
                "true_bad": topk_value(sc, true_bad), "true_mean": topk_value(sc, true_mean),
                "p1_bad": p1[tag].bad_hit.mean(), "p1_ndcg": p1[tag].ndcg.mean(),
            })  # fmt: skip
        if name == next(iter(choices["params"])):
            oracles = (("oracle_mean", true_mean), ("oracle_cvar_0.1", ora_bad),
                       ("oracle_dislike", [-b for b in true_bad]))  # fmt: skip
            for tag, sc in oracles:
                rows.append({**base, "model": "oracle", "ranker": tag,
                             "true_bad": topk_value(sc, true_bad),
                             "true_mean": topk_value(sc, true_mean)})  # fmt: skip
        print(wname, mode, seed, name, f"W1 {base['w1']:.3f} viol {stats['viol']}", flush=True)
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
    choices = json.loads((out / "dev_choices.json").read_text())["u1"]
    train = ml.fold("u1").train
    rows = []
    for wname in ("one-scale", "item-scale"):
        world = fit_world(train, item_scale=wname == "item-scale")
        counts = train.groupby("user").size()
        n_per_user = counts.reindex(world.users).to_numpy()
        pop = train.groupby("item").size().reindex(world.items).fillna(0).to_numpy() + 1.0
        for mode in ("mar", "mnar"):
            for seed in args.seeds:
                rows += run(ml, genres, choices, mode, seed, world, pop, n_per_user, wname)
    df = pd.DataFrame(rows)
    df.to_csv(out / "synthetic.csv", index=False, float_format="%.6f")
    write_md(df, out / "synthetic.md")


def write_md(df: pd.DataFrame, path: Path) -> None:
    keys = ["world", "mode", "model", "ranker"]
    g = df.groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    L = ["# Synthetic world fitted to u1.base", "",
         "Generated by `experiments/synthetic_study.py`. Means over replicate seeds "
         f"{sorted(df.seed.unique().tolist())}. Worlds: cumulative logit on an MF mean with one "
         "logistic scale for every pair (one-scale), or one scale per item (item-scale). In the "
         "one-scale world every risk functional ranks items as the mean does (docs/theory.md, "
         "Proposition 8), so the oracle rows coincide there.", "",
         "## Distribution error on the unobserved catalogue", "",
         "| world | missingness | model | mean W1 | mean CVaR_0.1 error | mean CVaR_0.3 error "
         "| bound violations | mean error / (W1/a) |",
         "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    d = df[df.model != "oracle"].drop_duplicates(["world", "mode", "seed", "model"])
    for (world, mode, model), h in d.groupby(["world", "mode", "model"], sort=False):
        L.append(f"| {world} | {mode} | {model} | {h.w1.mean():.4f} | "
                 f"{h['cvar_err_0.1'].mean():.4f} | "
                 f"{h['cvar_err_0.3'].mean():.4f} | {int(h.bound_violations.sum())} | "
                 f"{h.bound_use.mean():.3f} |")  # fmt: skip
    L += ["", "## Top-10 lists: truth on the full catalogue against offline P1", "",
          "true bad: expected share of the 10 items the user would rate 1 or 2. "
          "P1 bad: bad-hit@10 measured on the observed held-out ratings.", "",
          "| world | missingness | model | ranker | true bad | true mean rating | P1 bad "
          "| P1 NDCG |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for _, r in g.iterrows():
        p1b = "" if pd.isna(r.get("p1_bad")) else f"{r.p1_bad:.4f}"
        p1n = "" if pd.isna(r.get("p1_ndcg")) else f"{r.p1_ndcg:.4f}"
        L.append(f"| {r.world} | {r['mode']} | {r.model} | {r.ranker} | {r.true_bad:.4f} | "
                 f"{r.true_mean:.3f} | {p1b} | {p1n} |")  # fmt: skip
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
