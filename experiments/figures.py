"""Figures for the README and report, written to docs/figures/ as SVG.

Needs the optional extra: pip install -e ".[figures]". Reads only files in results/ (the
risk-return figure reads the per-user tables in results/raw/, written by experiments/main.py).

Usage: python experiments/figures.py --results results --out docs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rasvm.risk import lower_cvar

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_LIGHT = "#bcd6f5"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LEVELS = np.arange(1.0, 6.0)
FMT = "svg"

plt.rcParams.update({
    "font.family": "STIXGeneral", "font.size": 11, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "path",
    "svg.hashsalt": "rasvm",
    "figure.facecolor": "white", "axes.facecolor": "white", "mathtext.fontset": "stix",
})  # fmt: skip


def _save(fig, out: Path, name: str) -> None:
    meta = {"Date": None} if FMT == "svg" else None  # no timestamp, so reruns are byte-stable
    fig.savefig(out / f"{name}.{FMT}", dpi=200, metadata=meta)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_cvar(out: Path) -> None:
    """Two rating distributions with the same mean and very different lower tails."""
    items = {
        "steady film": np.array([0.02, 0.08, 0.80, 0.08, 0.02]),
        "polarising film": np.array([0.30, 0.10, 0.20, 0.10, 0.30]),
    }
    a = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, (name, p) in zip(axes, items.items(), strict=True):
        cum = np.r_[0, np.cumsum(p)[:-1]]
        tail = np.clip(np.minimum(p, a - cum), 0, None)
        ax.bar(LEVELS, p, width=0.62, color=BLUE_LIGHT, edgecolor="white", linewidth=2)
        ax.bar(LEVELS, tail, width=0.62, color=BLUE, edgecolor="white", linewidth=2)
        mean, cvar = float(p @ LEVELS), float(lower_cvar(LEVELS, p[None], a)[0])
        ax.set_title(name, loc="left", color=INK, fontsize=10.5)
        note = (
            rf"$\mathbb{{E}}[X] = {mean:.1f}$" + "\n" + rf"$\mathrm{{CVaR}}_{{0.2}} = {cvar:.1f}$"
        )
        ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top", color=INK)
        ax.set_xticks(LEVELS)
        ax.set_xlabel("rating")
        _grid(ax)
    axes[0].set_ylabel("probability")
    from matplotlib.patches import Patch

    handles = [
        Patch(color=BLUE, label=r"worst 20% of the mass"),
        Patch(color=BLUE_LIGHT, label="rest"),
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out, "cvar")
    plt.close(fig)


def _per_user(raw: Path, tag: str) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(raw.glob(f"main_p1_u?_{tag}.csv"))]
    return pd.concat(frames).set_index(["fold", "user"])


def fig_risk_return(results: Path, out: Path, B: int = 4000) -> None:
    """Pooled change against mean ranking, with 95% bootstrap intervals over users."""
    raw = results / "raw"
    base = _per_user(raw, "mean")
    rng = np.random.default_rng(0)
    rows = []
    for fam, params in (("cvar", (0.05, 0.1, 0.2, 0.3, 0.5)), ("penalty", (0.5, 1.0, 2.0, 4.0))):
        for v in params:
            t = _per_user(raw, f"{fam}_{v}")
            d = (t[["bad_hit", "ndcg"]] - base[["bad_hit", "ndcg"]]).groupby("user").mean()
            idx = rng.integers(0, len(d), (B, len(d)))
            bb, bn = d.bad_hit.to_numpy()[idx].mean(1), d.ndcg.to_numpy()[idx].mean(1)
            rows.append((fam, v, d.ndcg.mean(), d.bad_hit.mean(), *np.quantile(bn, [0.025, 0.975]),
                         *np.quantile(bb, [0.025, 0.975])))  # fmt: skip
    df = pd.DataFrame(rows, columns=["fam", "v", "dn", "db", "dn_lo", "dn_hi", "db_lo", "db_hi"])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axvspan(-0.0125, -0.01, color="#f2f2f2", zorder=0)
    ax.axvline(-0.01, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(-0.0098, 0.0031, "NDCG margin", color=INK2, fontsize=8.5, va="top")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(0, color=INK2, linewidth=0.8)
    pen = r"$\mathbb{E}[r] - \lambda \Pr(r \leq 2)$"
    for fam, color, label in (("cvar", BLUE, r"$\mathrm{CVaR}_\alpha$"), ("penalty", ORANGE, pen)):
        g = df[df.fam == fam]
        ax.errorbar(g.dn, g.db, xerr=[g.dn - g.dn_lo, g.dn_hi - g.dn],
                    yerr=[g.db - g.db_lo, g.db_hi - g.db], fmt="o", color=color, ms=6,
                    ecolor=color, elinewidth=1.2, capsize=0, mec="white", mew=1.5,
                    label=label)  # fmt: skip
        if fam == "cvar":
            for _, r in g.iterrows():
                ax.annotate(rf"$\alpha={r.v:g}$", (r.dn, r.db), textcoords="offset points",
                            xytext=(6, 6), fontsize=9.5, color=INK)  # fmt: skip
        else:
            ax.text(-0.0001, -0.0014, r"$\lambda \in \{0.5, 1, 2, 4\}$", ha="right",
                    fontsize=9.5, color=INK)  # fmt: skip
    ax.set_xlim(-0.0125, 0.0015)
    ax.set_xlabel("change in NDCG@10 against mean ranking")
    ax.set_ylabel("change in bad-hit rate@10 (lower is better)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _grid(ax, "both")
    fig.tight_layout()
    _save(fig, out, "risk_return")
    plt.close(fig)


def fig_guarantee(results: Path, out: Path) -> None:
    """Realised dislike rate against the target, on Jester and in the synthetic world."""
    j = pd.read_csv(results / "jester_test.csv")
    s = pd.read_csv(results / "crc_synthetic.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    lim = (0, 0.22)
    for ax in axes:
        ax.plot(lim, lim, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel(r"target $\varepsilon$")
        _grid(ax, "both")
    ax = axes[0]
    styles = {"crc": (BLUE, "conformal", "-", BLUE, 3),
              "plug-in": (ORANGE, "plug-in", "--", "white", 2),
              "fixed": (AQUA, r"fixed $\lambda=0.5$", "-", AQUA, 2)}  # fmt: skip
    for rule, (color, label, ls, mfc, z) in styles.items():
        g = j[j.rule == rule].groupby("eps").risk
        m, lo, hi = g.mean(), g.quantile(0.025), g.quantile(0.975)
        ax.errorbar(m.index, m, yerr=[m - lo, hi - m], fmt="o", ls=ls, color=color, ms=5.5,
                    lw=1.8, elinewidth=1.2, mfc=mfc, mec=color, mew=1.5, label=label,
                    zorder=z)  # fmt: skip
    ax.set_ylabel("realised dislike rate")
    ax.set_title("Jester test users", loc="left", color=INK, fontsize=10.5)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax = axes[1]
    for mode, color, label in (("mar", BLUE, "missing at random"),
                               ("mnar", ORANGE, "self-selected")):  # fmt: skip
        g = s[s["mode"] == mode].groupby("eps")[["observed_risk", "true_risk"]].mean()
        ax.plot(g.index, g.true_risk, "o-", color=color, lw=2, ms=5, mec="white", mew=1.5,
                label=f"{label}, true")  # fmt: skip
        ax.plot(g.index, g.observed_risk, "o", color=color, ms=5, mfc="white", mew=1.5,
                label=f"{label}, observed")  # fmt: skip
    ax.set_title("synthetic world, unseen catalogue", loc="left", color=INK, fontsize=10.5)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    _save(fig, out, "guarantee")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--format", default="svg", choices=["svg", "png"])
    args = ap.parse_args()
    global FMT
    FMT = args.format
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_cvar(out)
    fig_risk_return(Path(args.results), out)
    fig_guarantee(Path(args.results), out)


if __name__ == "__main__":
    main()
