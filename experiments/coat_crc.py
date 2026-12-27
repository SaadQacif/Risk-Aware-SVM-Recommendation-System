"""Conformal risk control on Coat, from chosen to random exposure (docs/PREREGISTRATION_COAT.md).

For each user 8 of the 24 self-selected ratings are held out; the Frank-Hall SVM is fitted on the
other 16, with C chosen by validation log loss on those 16 alone. Only then are the random
ratings read. The loss at strictness l is disliked recommended coats per candidate coat, on the
held-out self-selected coats (L_sel) or on the 16 random coats (L_rand), as in
src/rasvm/conformal.py.

H4a: calibrated and evaluated on L_rand over 500 random 50/50 user splits, the mean realised risk
is at most eps + 2 SE for every eps. H4b: calibrated on L_sel of all users, the mean L_rand minus
eps has a 95% user-bootstrap interval above 0 for every eps.

Usage: python experiments/coat_crc.py --root data

References:
    Frank and Hall 2001, https://doi.org/10.1007/3-540-44795-4_13
    Schnabel et al. 2016, https://proceedings.mlr.press/v48/schnabel16.html
    Holm 1979, https://www.jstor.org/stable/4615733
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rasvm.conformal import GRID, in_set, recommended_dislike_share, risk_control, set_losses
from rasvm.data.coat import Coat, holdout_mask, to_long
from rasvm.metrics import bad_hit_rate_at_k, brier, ece, log_loss, ndcg_at_k
from rasvm.models.svm import FrankHallSVM
from rasvm.rankers import ALPHAS, score

CUT = 2.0
EPS = (0.05, 0.10, 0.15)
C_GRID = (0.001, 0.003, 0.01, 0.03)
N_HOLD, N_VAL = 8, 4
N_SPLITS, N_BOOT, K = 500, 10_000, 5
SEED_HOLD, SEED_VAL, SEED_SPLIT, SEED_BOOT = 0, 1, 4, 5
ROOT = Path(__file__).resolve().parents[1]


def pairs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-based (user, item) of the True entries of a users x items mask, row by row."""
    u, i = np.nonzero(mask)
    return u + 1, i + 1


def rows(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Values of the True entries of `mask`, as a users x (entries per user) matrix."""
    per = mask.sum(axis=1)
    if len(set(per)) != 1:
        raise ValueError("every user needs the same number of entries")
    return values[mask].reshape(mask.shape[0], per[0])


def choose_C(fit: np.ndarray, items: pd.DataFrame) -> tuple[float, list[dict]]:
    val = holdout_mask(fit, N_VAL, SEED_VAL)
    train = to_long(fit, ~val)
    u, i = pairs(val)
    r = fit[val].astype(float)
    table = []
    for C in C_GRID:
        levels, P = FrankHallSVM(items, C=C).fit(train).predict_dist(u, i)
        idx = np.searchsorted(levels, r)
        table.append({"C": C, "log_loss": float(-np.log(P[np.arange(len(r)), idx]).mean())})
    return min(table, key=lambda t: t["log_loss"])["C"], table


def p_bad(model: FrankHallSVM, mask: np.ndarray) -> np.ndarray:
    u, i = pairs(mask)
    levels, P = model.predict_dist(u, i)
    out = np.zeros(mask.shape)
    out[mask] = P[:, levels <= CUT].sum(axis=1)
    return rows(out, mask)


def split_rule(L_cal: np.ndarray, L_ev: np.ndarray, eps: float, seed: int) -> np.ndarray:
    """Realised evaluation risk over N_SPLITS random 50/50 user splits."""
    n, out = len(L_cal), np.empty(N_SPLITS)
    for s in range(N_SPLITS):
        perm = np.random.default_rng([seed, s]).permutation(n)
        cal, ev = perm[: n // 2], perm[n // 2 :]
        g = np.searchsorted(GRID, risk_control(L_cal[cal], eps))
        out[s] = L_ev[ev, g].mean()
    return out


def transfer(L_sel: np.ndarray, L_rand: np.ndarray, eps: float) -> dict:
    """H4b: calibrate on every user's L_sel, measure mean L_rand - eps, bootstrap over users."""
    n = len(L_sel)
    lam = risk_control(L_sel, eps)
    delta = L_rand[:, np.searchsorted(GRID, lam)].mean() - eps
    rng = np.random.default_rng(SEED_BOOT)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        g = np.searchsorted(GRID, risk_control(L_sel[idx], eps))
        boot[b] = L_rand[idx, g].mean() - eps
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"eps": eps, "lam": lam, "delta": delta, "lo": lo, "hi": hi, "p": (boot <= 0).mean()}


def holm(p: list[float]) -> list[float]:
    order, adj, run = np.argsort(p), [0.0] * len(p), 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[k]))
        adj[k] = run
    return adj


def masked_losses(p, y, keep, grid=GRID) -> np.ndarray:
    """Like set_losses, over the candidates where `keep` is True, divided by their number."""
    inside = in_set(p[:, :, None], np.asarray(grid)[None, None, :])
    m = np.maximum(keep.sum(axis=1), 1)[:, None]
    return (inside * (y * keep)[:, :, None]).sum(axis=1) / m


def sensitivity_unseen(p_sel, y_sel, p_rand, y_rand, unseen) -> list[dict]:
    """H4b's statistic with the random coats the model was fitted on left out."""
    L_sel, L_unseen = set_losses(p_sel, y_sel), masked_losses(p_rand, y_rand, unseen)
    out = []
    for eps in EPS:
        g = np.searchsorted(GRID, risk_control(L_sel, eps))
        out.append({"eps": eps, "risk": L_unseen[:, g].mean()})
    return out


def analyse(p_sel, y_sel, p_rand, y_rand) -> dict:
    L_sel, L_rand = set_losses(p_sel, y_sel), set_losses(p_rand, y_rand)
    pred_sel = set_losses(p_sel, p_sel)
    h4a, h4b, desc = [], [], []
    for eps in EPS:
        r = split_rule(L_rand, L_rand, eps, SEED_SPLIT)
        se = r.std(ddof=1) / np.sqrt(N_SPLITS)
        h4a.append(
            {"eps": eps, "mean_risk": r.mean(), "se": se, "holds": bool(r.mean() <= eps + 2 * se)}
        )
        h4b.append(transfer(L_sel, L_rand, eps))
        for name, Lc, Le in (("sel to sel", L_sel, L_sel), ("sel to rand", L_sel, L_rand)):
            v = split_rule(Lc, Le, eps, SEED_SPLIT)
            desc.append({"eps": eps, "rule": f"crc, {name}", "mean_risk": v.mean(),
                         "share_above": (v > eps).mean()})  # fmt: skip
        ok = np.flatnonzero(pred_sel.mean(axis=0) <= eps)
        lam_pi = float(GRID[ok[0]])
        desc.append({"eps": eps, "rule": "plug-in, sel to rand",
                     "mean_risk": L_rand[:, np.searchsorted(GRID, lam_pi)].mean(),
                     "share_above": float("nan")})  # fmt: skip
        lam = risk_control(L_sel, eps)
        sizes = in_set(p_rand, lam).sum(axis=1)
        h4b[-1].update(set_size=sizes.mean(), empty_share=(sizes == 0).mean(),
                       rec_dislike=recommended_dislike_share(p_rand, y_rand, lam),
                       ratio=(h4b[-1]["delta"] + eps) / eps)  # fmt: skip
    for h, a in zip(h4b, holm([h["p"] for h in h4b]), strict=True):
        h["p_holm"] = a
    cal = {}
    for name, p, y in (("held-out self-selected", p_sel, y_sel), ("random", p_rand, y_rand)):
        p, y = p.ravel(), y.ravel()
        cal[name] = {"base_rate": y.mean(), "mean_p": p.mean(), "brier": brier(p, y),
                     "ece": ece(p, y), "log_loss": log_loss(p, y)}  # fmt: skip
    h4b_holds = any(h["p_holm"] < 0.05 for h in h4b)
    return {"h4a": h4a, "h4b": h4b, "h4b_holds": h4b_holds, "desc": desc, "calibration": cal}


def ranking(levels, P_rand, r_rand) -> pd.DataFrame:
    """Per-user bad-hit@K and NDCG@K on the 16 random coats for each ranker."""
    out = []
    rankers = [("mean", None)] + [("cvar", a) for a in ALPHAS] + [("dislike", None)]
    for u in range(len(r_rand)):
        bad, gain = r_rand[u] <= CUT, 2.0 ** r_rand[u] - 1
        for name, a in rankers:
            s = score(name, levels, P_rand[u], a, CUT)
            out.append({"user": u, "ranker": name if a is None else f"cvar {a}",
                        "bad_hit": bad_hit_rate_at_k(s, bad, K),
                        "ndcg": ndcg_at_k(s, gain, K)})  # fmt: skip
    return pd.DataFrame(out)


def ranking_table(df: pd.DataFrame) -> list[str]:
    base = df[df.ranker == "mean"].set_index("user")
    rng = np.random.default_rng(SEED_BOOT)
    L = ["| ranker | bad-hit@5 | change vs mean, 95% CI | NDCG@5 | change vs mean, 95% CI |",
         "|---|---|---|---|---|"]  # fmt: skip
    for name, h in df.groupby("ranker", sort=False):
        h = h.set_index("user")
        cells = []
        for col in ("bad_hit", "ndcg"):
            d = (h[col] - base[col]).dropna().to_numpy()
            b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            lo, hi = np.quantile(b, [0.025, 0.975])
            cells.append(f"{h[col].mean():.4f} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    return L


def report(res: dict, C: float, val_table: list[dict], rank_lines: list[str]) -> list[str]:
    L = ["# Coat: conformal risk control from chosen to random exposure", "",
         "Generated by `experiments/coat_crc.py`, preregistered in `docs/PREREGISTRATION_COAT.md`. "
         f"Frank-Hall SVM, C = {C} chosen by validation log loss on the self-selected fitting "
         "ratings. Risk is disliked recommended coats per candidate coat.", "",
         "| C | validation log loss |", "|---|---|",
         *[f"| {t['C']} | {t['log_loss']:.4f} |" for t in val_table], "",
         "## Calibration of the dislike probability", "",
         "| ratings | dislike base rate | mean predicted | Brier | ECE | log loss |",
         "|---|---|---|---|---|---|"]  # fmt: skip
    for name, c in res["calibration"].items():
        L.append(f"| {name} | {c['base_rate']:.4f} | {c['mean_p']:.4f} | {c['brier']:.4f} | "
                 f"{c['ece']:.4f} | {c['log_loss']:.4f} |")  # fmt: skip
    L += ["", "## H4a, calibrated and evaluated on random coats", "",
          "| eps | mean realised risk | SE over splits | holds |", "|---|---|---|---|"]  # fmt: skip
    L += [
        f"| {h['eps']} | {h['mean_risk']:.4f} | {h['se']:.5f} | {h['holds']} |" for h in res["h4a"]
    ]
    L += ["", "## H4b, calibrated on self-selected coats, evaluated on random coats", "",
          f"H4b holds (risk above eps at some level, Holm-adjusted p < 0.05): {res['h4b_holds']}.",
          "", "| eps | l | realised risk | risk / eps | 95% CI of risk - eps | p | Holm p "
          "| mean set size | dislike share among recommended | users with an empty set |",
          "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for h in res["h4b"]:
        L.append(f"| {h['eps']} | {h['lam']:.3f} | {h['delta'] + h['eps']:.4f} | "
                 f"{h['ratio']:.2f} | [{h['lo']:+.4f}, {h['hi']:+.4f}] | {h['p']:.4f} | "
                 f"{h['p_holm']:.4f} | {h['set_size']:.2f} | {h['rec_dislike']:.4f} | "
                 f"{h['empty_share']:.3f} |")  # fmt: skip
    L += ["", "## Reported, not tested", "",
          "| eps | rule | mean realised risk | share of splits above eps |",
          "|---|---|---|---|"]  # fmt: skip
    L += [
        f"| {d['eps']} | {d['rule']} | {d['mean_risk']:.4f} | {d['share_above']:.3f} |"
        for d in res["desc"]
    ]
    L += ["", "## Ranking the 16 random coats", "", *rank_lines]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if not (ROOT / "docs" / "PREREGISTRATION_COAT.md").exists():
        raise SystemExit("docs/PREREGISTRATION_COAT.md is missing: this analysis is preregistered")
    coat, out = Coat(args.root), Path(args.out)
    sel, items = coat.self_selected(), coat.item_features()
    H = holdout_mask(sel, N_HOLD, SEED_HOLD)
    fit = np.where(H, 0, sel)
    C, val_table = choose_C(fit, items)
    model = FrankHallSVM(items, C=C).fit(to_long(fit))
    rnd = coat.random()  # read only now, after the model is fixed
    R = rnd > 0
    p_sel, y_sel = p_bad(model, H), rows((sel <= CUT) & H, H).astype(float)
    p_rand, y_rand = p_bad(model, R), rows((rnd <= CUT) & R, R).astype(float)
    res = analyse(p_sel, y_sel, p_rand, y_rand)
    unseen = rows(~(fit > 0) & R, R)  # random coats the model was not fitted on
    sens = sensitivity_unseen(p_sel, y_sel, p_rand, y_rand, unseen)
    u, i = pairs(R)
    levels, P = model.predict_dist(u, i)
    rank = ranking(levels, P.reshape(len(rnd), -1, len(levels)), rows(rnd.astype(float), R))
    overlap = ((sel > 0) & R).sum(axis=1)
    md = report(res, C, val_table, ranking_table(rank))
    md += ["", "## Structure and a sensitivity check", "",
           f"Random coats that are also self-selected: {int(overlap.sum())} pairs, for "
           f"{int((overlap > 0).sum())} of {len(sel)} users, so the random coats were drawn from "
           "the whole catalogue. Of these, "
           f"{int((~unseen).sum())} pairs are among the coats the model was fitted on. "
           "Their ratings in the two files agree for "
           f"{int((sel[(sel > 0) & R] == rnd[(sel > 0) & R]).sum())} of {int(overlap.sum())}.", "",
           "Risk on the random coats the model was not fitted on, at the l calibrated on the "
           "held-out self-selected coats (descriptive):", "",
           "| eps | realised risk |", "|---|---|",
           *[f"| {d['eps']} | {d['risk']:.4f} |" for d in sens]]  # fmt: skip
    (out / "coat.md").write_text("\n".join(md) + "\n")
    (out / "coat.json").write_text(
        json.dumps({k: res[k] for k in ("h4a", "h4b", "h4b_holds")}, indent=1, default=float) + "\n"
    )


if __name__ == "__main__":
    main()
