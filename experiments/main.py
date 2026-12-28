"""Step 10: the preregistered test analysis (PREREGISTRATION.md). Reads uX.test.

For each official fold the models are refitted on all of uX.base with the configurations that
experiments/development.py chose on validation (results/dev_choices.json), then scored once on
uX.test. Hypothesis tests follow PREREGISTRATION.md exactly; anything else in the output is
descriptive and marked so.

Added after the audit of Dec 26, 2026 (listed as deviations in docs/REPORT.md): a sensitivity
analysis whose test matches the H2 estimand (the mean paired difference: a paired t-test and a
bootstrap test of the mean, beside the preregistered Wilcoxon test, which concerns the median of
the paired differences under symmetry), the direct dislike-probability ranker among the
descriptive rankers, and per-user tables in results/per_user/ with users replaced by a fixed
random row number, so that the figures and paired tests can be rerun without the data.

Usage: python experiments/main.py --root data

References:
    Wilcoxon 1945, https://doi.org/10.2307/3001968
    Holm 1979, https://www.jstor.org/stable/4615733
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import BAD, MIN_ITEMS, K, dist_metrics, genres_frame, make
from scipy.stats import ttest_1samp, wilcoxon

from rasvm.data.movielens import MovieLens100K
from rasvm.evaluate import evaluate_p1, evaluate_p2
from rasvm.rankers import all_rankers, score
from rasvm.risk import prob_at_most

ROOT = Path(__file__).resolve().parents[1]
B = 10_000
BRIER_MARGIN = 0.002  # H1 non-inferiority margin on the Brier score of P(r <= 2)
NDCG_MARGIN = 0.01  # H2 non-inferiority margin on mean NDCG@10
ALPHA = 0.05
COMPARATORS = ("ordinal_logit", "gaussian_mf")


def cluster_boot_ratio(num: np.ndarray, den: np.ndarray, rng) -> np.ndarray:
    """Bootstrap over users of sum(num) / sum(den); num, den are per-user totals."""
    W = rng.multinomial(len(num), np.full(len(num), 1 / len(num)), size=B)
    return (W @ num) / (W @ den)


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, adj, run = len(keys), {}, 0.0
    for r, k in enumerate(keys):
        run = max(run, min(1.0, (m - r) * p[k]))
        adj[k] = run
    return adj


def chunked_dist(model, users, items, size=200_000):
    parts = [model.predict_dist(users[s : s + size], items[s : s + size]) for s in
             range(0, len(users), size)]  # fmt: skip
    return parts[0][0], np.vstack([P for _, P in parts])


def h1_test(d_u, n_u, rng, label, comp):
    est = d_u.sum() / n_u.sum()
    boot = cluster_boot_ratio(d_u, n_u, rng)
    p = (1 + np.sum(boot >= BRIER_MARGIN)) / (B + 1)
    return {"scope": label, "hypothesis": "H1", "test": f"Brier SVM - {comp} < {BRIER_MARGIN}",
            "estimate": est, "ci_low": np.quantile(boot, 0.025),
            "ci_high": np.quantile(boot, 0.975), "p": p, "units": len(d_u)}  # fmt: skip


def h2_tests(d_bad, d_ndcg, rng, label):
    out = []
    boot = d_bad[rng.integers(0, len(d_bad), (B, len(d_bad)))].mean(axis=1)
    p = wilcoxon(d_bad, alternative="less").pvalue if np.any(d_bad != 0) else 1.0
    out.append({"scope": label, "hypothesis": "H2", "test": "bad-hit CVaR - mean < 0",
                "estimate": d_bad.mean(), "ci_low": np.quantile(boot, 0.025),
                "ci_high": np.quantile(boot, 0.975), "p": p, "units": len(d_bad),
                "units_changed": int((d_bad != 0).sum())})  # fmt: skip
    boot = d_ndcg[rng.integers(0, len(d_ndcg), (B, len(d_ndcg)))].mean(axis=1)
    out.append({"scope": label, "hypothesis": "H2",
                "test": f"NDCG CVaR - mean > -{NDCG_MARGIN}", "estimate": d_ndcg.mean(),
                "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                "p": (1 + np.sum(boot <= -NDCG_MARGIN)) / (B + 1),
                "units": len(d_ndcg)})  # fmt: skip
    return out


def h2_mean_tests(d_bad, rng, label):
    """Tests of the mean paired change in bad-hit@10 (sensitivity, not preregistered)."""
    boot = d_bad[rng.integers(0, len(d_bad), (B, len(d_bad)))].mean(axis=1)
    centred = boot - d_bad.mean()  # bootstrap distribution of the mean under H0: mean = 0
    return [
        {"scope": label, "test": "paired t, mean change in bad-hit < 0", "estimate": d_bad.mean(),
         "p": ttest_1samp(d_bad, 0.0, alternative="less").pvalue, "units": len(d_bad)},
        {"scope": label, "test": "bootstrap, mean change in bad-hit < 0", "estimate": d_bad.mean(),
         "p": (1 + np.sum(centred <= d_bad.mean())) / (B + 1), "units": len(d_bad)},
    ]  # fmt: skip


def publish_per_user(raw: Path, dest: Path) -> None:
    """Per-user tables for results/per_user/, with each MovieLens user id replaced by a fixed
    random row number (the same in every table). They hold metrics, never ratings."""
    dest.mkdir(parents=True, exist_ok=True)
    key = dict(zip(range(1, 944), np.random.default_rng(943).permutation(943) + 1, strict=True))
    p1 = pd.concat([pd.read_csv(f) for f in sorted(raw.glob("main_p1_u?_*.csv"))])
    for name, df in (("p1_rankers", p1), ("h2", pd.read_csv(raw / "main_h2_by_user.csv")),
                     ("brier", pd.read_csv(raw / "main_brier_by_user.csv"))):  # fmt: skip
        df = df.assign(user=df.user.map(key)).sort_values(["fold", "user"], kind="stable")
        # mtime 0 keeps the gzip header, and so the file, the same from one run to the next
        df.to_csv(dest / f"{name}.csv.gz", index=False, float_format="%.6f",
                  compression={"method": "gzip", "mtime": 0})  # fmt: skip


def run_fold(ml, genres, fold, choice, raw: Path):
    f = ml.fold(fold)
    test = f.test.reset_index(drop=True)
    dists, desc = {}, []
    for name, params in choice["params"].items():
        m = make(name, params, genres).fit(f.train)
        levels, P = m.predict_dist(test.user.to_numpy(), test.item.to_numpy())
        dists[name] = (m, levels, P)
        desc.append({"fold": fold, "model": name, **dist_metrics(levels, P, test.rating)})
        print(fold, name, desc[-1], flush=True)
    y = (test.rating <= BAD).to_numpy(float)
    ucode, uinv = np.unique(test.user, return_inverse=True)
    n_u = np.bincount(uinv).astype(float)
    sq = {n: (prob_at_most(lv, P, BAD) - y) ** 2 for n, (_, lv, P) in dists.items()}
    brier = pd.DataFrame({"user": ucode, "n": n_u, "fold": fold})
    for comp in COMPARATORS:
        brier[comp] = np.bincount(uinv, weights=sq["frank_hall_svm"] - sq[comp])
    # rankers with the H2 model, P1, users with more than k test items
    a = choice["alpha"]
    h2_model = choice["h2_model"]
    _, lv, P = dists[h2_model]
    keep = (test.groupby("user")["item"].transform("size") >= MIN_ITEMS).to_numpy()
    h, Pk = test[keep], P[keep]
    tabs = {}
    for rname, param in all_rankers():
        tag = rname if param is None else f"{rname}_{param}"
        sc = score(rname, lv, Pk, param, cut=BAD)
        tabs[tag] = evaluate_p1(h, sc, k=K, bad=lambda r: r <= BAD).set_index("user")
        tabs[tag].assign(fold=fold, ranker=tag).to_csv(raw / f"main_p1_{fold}_{tag}.csv")
    rank_desc = [{"fold": fold, "model": h2_model, "ranker": t, "bad_hit": v.bad_hit.mean(),
                  "ndcg": v.ndcg.mean()} for t, v in tabs.items()]  # fmt: skip
    chosen = tabs["mean"] if a >= 1.0 else tabs[f"cvar_{a}"]
    base = tabs["mean"]
    h2 = pd.DataFrame({"user": base.index, "fold": fold, "alpha": a,
                       "d_bad": (chosen.bad_hit - base.bad_hit).to_numpy(),
                       "d_ndcg": (chosen.ndcg - base.ndcg).to_numpy()})  # fmt: skip
    # descriptive P2 for the H2 model: mean and the chosen CVaR level over the full catalogue
    users, items = np.arange(1, 944), np.arange(1, 1683)
    uu, ii = np.repeat(users, len(items)), np.tile(items, len(users))
    lvf, Pf = chunked_dist(dists[h2_model][0], uu, ii)
    p2 = []
    for rname, param in [("mean", None)] + ([("cvar", a)] if a < 1 else []):
        S = score(rname, lvf, Pf, param, cut=BAD).reshape(len(users), len(items))
        t, cov = evaluate_p2(f.train, f.test, users, items, S, k=K)
        tag = rname if param is None else f"{rname}_{param}"
        p2.append({"fold": fold, "ranker": tag, "recall": t.recall.mean(), "ndcg": t.ndcg.mean(),
                   "coverage": cov})  # fmt: skip
    return desc, brier, h2, rank_desc, p2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if not (ROOT / "PREREGISTRATION.md").exists():
        raise SystemExit("PREREGISTRATION.md is missing: the test analysis is preregistered")
    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    choices = json.loads((out / "dev_choices.json").read_text())
    ml = MovieLens100K(args.root)
    genres = genres_frame(ml)
    D, BR, H2, Rk, P2 = [], [], [], [], []
    for fold in ("u1", "u2", "u3", "u4", "u5"):
        d, br, h2, r, p = run_fold(ml, genres, fold, choices[fold], raw)
        D, Rk, P2 = D + d, Rk + r, P2 + p
        BR.append(br)
        H2.append(h2)
    BR, H2 = pd.concat(BR), pd.concat(H2)
    BR.to_csv(raw / "main_brier_by_user.csv", index=False)
    H2.to_csv(raw / "main_h2_by_user.csv", index=False)
    rng = np.random.default_rng(2026)
    # primary tests: pooled over the five disjoint test folds, one unit per user
    pooled = BR.groupby("user")[["n", *COMPARATORS]].sum()
    T = [h1_test(pooled[c].to_numpy(), pooled.n.to_numpy(), rng, "pooled", c) for c in COMPARATORS]
    per_user = H2.groupby("user")[["d_bad", "d_ndcg"]].mean()
    T += h2_tests(per_user.d_bad.to_numpy(), per_user.d_ndcg.to_numpy(), rng, "pooled")
    S = pd.DataFrame(h2_mean_tests(per_user.d_bad.to_numpy(), rng, "pooled"))
    T = pd.DataFrame(T)
    T["p_holm"] = pd.Series(holm(dict(T.p.items())))
    T["reject"] = T.p_holm < ALPHA
    # replication by fold: unadjusted, descriptive
    R = []
    for fold in ("u1", "u2", "u3", "u4", "u5"):
        b = BR[BR.fold == fold]
        R += [h1_test(b[c].to_numpy(), b.n.to_numpy(), rng, fold, c) for c in COMPARATORS]
        h = H2[H2.fold == fold]
        if h.alpha.iloc[0] < 1.0:
            R += h2_tests(h.d_bad.to_numpy(), h.d_ndcg.to_numpy(), rng, fold)
    R = pd.DataFrame(R)
    for name, df in (("main_models", D), ("main_tests", T), ("main_by_fold", R),
                     ("main_rankers", Rk), ("main_p2", P2), ("main_sensitivity", S)):  # fmt: skip
        pd.DataFrame(df).to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    publish_per_user(raw, out / "per_user")
    write_md(pd.DataFrame(D), T, R, pd.DataFrame(Rk), pd.DataFrame(P2), S, out / "main.md")


def write_md(D, T, R, Rk, P2, S, path: Path) -> None:
    L = ["# Main results on the official test folds", "",
         "Generated by `experiments/main.py`, the analysis fixed in PREREGISTRATION.md. "
         "p-values are one-sided.", "",
         "## Primary tests (pooled over the five test folds, one unit per user, Holm)", "",
         "| hypothesis | test | estimate | 95% CI | users | p | Holm p | reject H0 |",
         "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for _, r in T.iterrows():
        L.append(f"| {r.hypothesis} | {r.test} | {r.estimate:+.4f} | "
                 f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {int(r.units)} | {r.p:.2g} | "
                 f"{r.p_holm:.2g} | {'yes' if r.reject else 'no'} |")  # fmt: skip
    L += ["", "## Sensitivity: tests of the mean change in bad-hit@10 (not preregistered)", "",
          "The preregistered Wilcoxon test concerns the median of the paired differences; these "
          "two test the mean, the quantity reported as the H2 estimate.", "",
          "| test | estimate | users | p |", "|---|---|---|---|"]  # fmt: skip
    for _, r in S.iterrows():
        L.append(f"| {r.test} | {r.estimate:+.4f} | {int(r.units)} | {r.p:.2g} |")
    L += [
        "",
        "## Replication by fold (unadjusted, descriptive)",
        "",
        "| fold | test | estimate | 95% CI | users | p |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in R.iterrows():
        L.append(f"| {r.scope} | {r.test} | {r.estimate:+.4f} | "
                 f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {int(r.units)} | {r.p:.2g} |")  # fmt: skip
    L += [
        "",
        "## Distributional models on uX.test (descriptive)",
        "",
        "| model | log loss | RMSE | Brier P(r<=2) | ECE P(r<=2) |",
        "|---|---|---|---|---|",
    ]
    for name, g in D.groupby("model", sort=False):
        L.append(f"| {name} | " + " | ".join(
            f"{g[c].mean():.4f} [{g[c].min():.4f}, {g[c].max():.4f}]"
            for c in ("log_loss", "rmse", "brier_bad", "ece_bad")) + " |")  # fmt: skip
    L += [
        "",
        "Mean over folds [min, max].",
        "",
        "## All rankers, P1 (descriptive)",
        "",
        "| ranker | bad-hit@10 | NDCG@10 |",
        "|---|---|---|",
    ]
    for t, g in Rk.groupby("ranker", sort=False):
        L.append(f"| {t} | {g.bad_hit.mean():.4f} | {g.ndcg.mean():.4f} |")
    L += [
        "",
        "## Full catalogue, P2 (descriptive)",
        "",
        "| fold | ranker | recall@10 | NDCG@10 | coverage |",
        "|---|---|---|---|---|",
    ]
    for _, r in P2.iterrows():
        L.append(f"| {r.fold} | {r.ranker} | {r.recall:.4f} | {r.ndcg:.4f} | {r.coverage:.4f} |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
