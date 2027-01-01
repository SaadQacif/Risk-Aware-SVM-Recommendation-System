"""Figures for the README and report, written to docs/figures/ as SVG (PDF for paper/).

Needs the optional extra: pip install -e ".[figures]". Reads only committed files in results/
(the risk-return figure reads the per-user tables in results/per_user/).

Usage: python experiments/figures.py --results results --out docs/figures
       python experiments/figures.py --format pdf --out paper/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rasvm.risk import lower_cvar

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_LIGHT, ORANGE_LIGHT = "#bcd6f5", "#fbd0b9"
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
    # no timestamp, so reruns are byte-stable
    meta = {"svg": {"Date": None}, "pdf": {"CreationDate": None}}.get(FMT)
    fig.savefig(out / f"{name}.{FMT}", dpi=200, metadata=meta)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _note(ax, text, xy, xytext, rad=0.25, ha="left", **kw):
    """A short label with a curved arrow to the point it describes."""
    ax.annotate(text, xy, xytext, ha=ha, va="center", fontsize=9, color=INK2, linespacing=1.15,
                arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.8, "shrinkA": 3,
                            "shrinkB": 4, "mutation_scale": 9,
                            "connectionstyle": f"arc3,rad={rad}"}, **kw)  # fmt: skip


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
    _note(axes[0], "the worst 20% is spread\nover ratings 1 to 3", (3.0, 0.07), (3.7, 0.42),
          rad=-0.3)  # fmt: skip
    _note(axes[1], "all of it sits\nat rating 1", (1.0, 0.16), (2.1, 0.52), rad=0.3)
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


def anim_cvar(out: Path) -> None:
    """GIF: as alpha falls from 1, the two films' CVaRs separate though their means are equal."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    steady, polar = np.array([0.02, 0.08, 0.80, 0.08, 0.02]), np.array([0.3, 0.1, 0.2, 0.1, 0.3])
    films = (("steady film", steady, BLUE, BLUE_LIGHT),
             ("polarising film", polar, ORANGE, ORANGE_LIGHT))  # fmt: skip
    grid = np.linspace(1.0, 0.02, 200)
    curves = [np.array([lower_cvar(LEVELS, p[None], a)[0] for a in grid]) for _, p, _, _ in films]
    sweep = np.r_[np.linspace(1.0, 0.2, 60), np.full(30, 0.2)]  # ends at the level of fig_cvar
    fig = plt.figure(figsize=(7.6, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.25), wspace=0.35)
    bars = [fig.add_subplot(gs[0, 0])]
    bars.append(fig.add_subplot(gs[0, 1], sharey=bars[0]))
    curve_ax = fig.add_subplot(gs[0, 2])

    def draw(a: float) -> None:
        for ax, (name, p, dark, light) in zip(bars, films, strict=True):
            ax.cla()
            cum = np.r_[0, np.cumsum(p)[:-1]]
            tail = np.clip(np.minimum(p, a - cum), 0, None)
            ax.bar(LEVELS, p, width=0.62, color=light, edgecolor="white", linewidth=2)
            ax.bar(LEVELS, tail, width=0.62, color=dark, edgecolor="white", linewidth=2)
            ax.set_title(name, loc="left", color=INK, fontsize=10.5)
            ax.set_xticks(LEVELS)
            ax.set_ylim(0, 0.85)
            ax.set_xlabel("rating")
            _grid(ax)
        bars[0].set_ylabel("probability")
        plt.setp(bars[1].get_yticklabels(), visible=False)
        ax = curve_ax
        ax.cla()
        k = grid >= a
        for (_, _, dark, _), c in zip(films, curves, strict=True):
            ax.plot(grid, c, color=GRID, lw=1.5)
            ax.plot(grid[k], c[k], color=dark, lw=2)
            v = float(np.interp(a, grid[::-1], c[::-1]))
            ax.plot([a], [v], "o", color=dark, ms=7, mec="white", mew=1.5)
            if a <= 0.85:
                ax.annotate(f"{v:.2f}", (a, v), textcoords="offset points", xytext=(8, -3),
                            fontsize=10, color=INK)  # fmt: skip
        if a > 0.8:
            _note(ax, "same mean", (1.0, 3.0), (0.78, 2.35), rad=-0.3)
        if a < 0.6:
            lo, hi = (float(np.interp(a, grid[::-1], c[::-1])) for c in curves[::-1])
            ax.annotate("", (a + 0.04, hi), (a + 0.04, lo),
                        arrowprops={"arrowstyle": "<|-|>", "color": INK2, "lw": 0.8,
                                    "mutation_scale": 8})  # fmt: skip
            ax.text(a + 0.07, (lo + hi) / 2, f"gap {hi - lo:.2f}", ha="right", va="center",
                    fontsize=9, color=INK2,
                    bbox={"fc": "white", "ec": "none", "pad": 1})  # fmt: skip
        ax.set_xlim(1.02, 0.0)
        ax.set_ylim(0.8, 3.2)
        ax.set_xlabel(r"level $\alpha$ (worst share of the mass)")
        ax.set_title(rf"$\mathrm{{CVaR}}_\alpha$, now $\alpha = {a:.2f}$", loc="left",
                     color=INK, fontsize=10.5)  # fmt: skip
        _grid(ax, "both")
        fig.subplots_adjust(left=0.07, right=0.97, bottom=0.18, top=0.88)

    anim = FuncAnimation(fig, lambda i: draw(float(sweep[i])), frames=len(sweep))
    anim.save(out / "cvar_sweep.gif", writer=PillowWriter(fps=20), dpi=100)
    plt.close(fig)


def _per_user(p1: pd.DataFrame, tag: str) -> pd.DataFrame:
    return p1[p1.ranker == tag].set_index(["fold", "user"])


def fig_risk_return(results: Path, out: Path, B: int = 4000) -> None:
    """Pooled change against mean ranking, with 95% bootstrap intervals over users."""
    raw = pd.read_csv(results / "per_user" / "p1_rankers.csv.gz")
    base = _per_user(raw, "mean")
    rng = np.random.default_rng(0)
    rows = []
    for fam, params in (("cvar", (0.05, 0.1, 0.2, 0.3, 0.5)), ("penalty", (0.5, 1.0, 2.0, 4.0)),
                        ("dislike", (None,))):  # fmt: skip
        for v in params:
            t = _per_user(raw, fam if v is None else f"{fam}_{v}")
            d = (t[["bad_hit", "ndcg"]] - base[["bad_hit", "ndcg"]]).groupby("user").mean()
            idx = rng.integers(0, len(d), (B, len(d)))
            bb, bn = d.bad_hit.to_numpy()[idx].mean(1), d.ndcg.to_numpy()[idx].mean(1)
            rows.append((fam, v, d.ndcg.mean(), d.bad_hit.mean(), *np.quantile(bn, [0.025, 0.975]),
                         *np.quantile(bb, [0.025, 0.975])))  # fmt: skip
    df = pd.DataFrame(rows, columns=["fam", "v", "dn", "db", "dn_lo", "dn_hi", "db_lo", "db_hi"])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axvspan(-0.0125, -0.01, color="#f2f2f2", zorder=0)
    ax.axvline(-0.01, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(-0.0098, 0.0035, "NDCG margin", color=INK2, fontsize=8.5, va="top")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(0, color=INK2, linewidth=0.8)
    pen = r"$\mathbb{E}[r] - \lambda \Pr(r \leq 2)$"
    styles = (("cvar", BLUE, r"$\mathrm{CVaR}_\alpha$"), ("penalty", ORANGE, pen),
              ("dislike", AQUA, r"$-\Pr(r \leq 2)$"))  # fmt: skip
    for fam, color, label in styles:
        g = df[df.fam == fam]
        ax.errorbar(g.dn, g.db, xerr=[g.dn - g.dn_lo, g.dn_hi - g.dn],
                    yerr=[g.db - g.db_lo, g.db_hi - g.db], fmt="o", color=color, ms=6,
                    ecolor=color, elinewidth=1.2, capsize=0, mec="white", mew=1.5,
                    label=label)  # fmt: skip
        if fam == "dislike":
            r = g.iloc[0]
            ax.annotate("dislike probability", (r.dn, r.db), textcoords="offset points",
                        xytext=(6, -16), fontsize=9.5, color=INK)  # fmt: skip
        if fam == "cvar":
            for _, r in g.iterrows():
                off = (4, 16) if r.v == 0.5 else (6, 6)  # keep clear of the alpha=0.3 bar
                ax.annotate(rf"$\alpha={r.v:g}$", (r.dn, r.db), textcoords="offset points",
                            xytext=off, fontsize=9.5, color=INK,
                            bbox={"fc": "white", "ec": "none", "pad": 0.5})  # fmt: skip
    ax.plot([0], [0], "o", ms=11, mfc="none", mec=INK, mew=1.2, zorder=5)
    _note(ax, "mean ranking\n(the origin)", (0, 0), (0.0006, 0.0021), rad=0.3, ha="center")
    _note(ax, "every penalty $\\lambda \\in \\{0.5, 1, 2, 4\\}$\nbarely moves the list",
          (-0.0006, -0.0002), (-0.0026, -0.0020), rad=0.3, ha="center")  # fmt: skip
    _note(ax, "past the NDCG margin", (-0.0110, -0.0004), (-0.0085, -0.0022), rad=-0.3,
          ha="center")  # fmt: skip
    ax.set_xlim(-0.0125, 0.0015)
    ax.set_ylim(-0.0026, 0.0037)
    ax.set_xlabel("change in NDCG@10 against mean ranking")
    ax.set_ylabel("change in bad-hit rate@10 (lower is better)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=9.5)
    _grid(ax, "both")
    fig.tight_layout()
    _save(fig, out, "risk_return")
    plt.close(fig)


def fig_guarantee(results: Path, out: Path) -> None:
    """What conformal risk control bounds, what it leaves free, and when it carries over."""
    j = pd.read_csv(results / "jester_test.csv")
    s = pd.read_csv(results / "crc_synthetic.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7))
    lim = (0, 0.30)
    for ax in axes:
        ax.plot(lim, lim, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel(r"target $\varepsilon$")
        _grid(ax, "both")
    styles = {"crc": (BLUE, "conformal", "-", BLUE, 3),
              "plug-in": (ORANGE, "plug-in", "--", "white", 2),
              "fixed": (AQUA, r"fixed $\lambda=0.5$", "-", AQUA, 2)}  # fmt: skip
    for ax, col in ((axes[0], "risk"), (axes[1], "rec_dislike")):
        for rule, (color, label, ls, mfc, z) in styles.items():
            g = j[j.rule == rule].groupby("eps")[col]
            m, lo, hi = g.mean(), g.quantile(0.025), g.quantile(0.975)
            ax.errorbar(m.index, m, yerr=[m - lo, hi - m], fmt="o", ls=ls, color=color, ms=5.5,
                        lw=1.8, elinewidth=1.2, mfc=mfc, mec=color, mew=1.5, label=label,
                        zorder=z)  # fmt: skip
    ax = axes[0]
    ax.set_ylabel("rate")
    ax.set_title("Jester: dislikes per candidate joke", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    _note(ax, "bounded by\nthe guarantee", (0.10, 0.10), (0.02, 0.165), rad=0.3)
    _note(ax, "a fixed rule misses", (0.10, 0.193), (0.012, 0.262), rad=-0.25)
    ax = axes[1]
    ax.set_title("Jester: dislike share of kept jokes", loc="left", color=INK, fontsize=10)
    base = 0.2853
    ax.axhline(base, color=INK2, lw=0.8)
    ax.text(0.005, base + 0.004, "base rate of dislikes, 0.285", fontsize=9, color=INK2)
    _note(ax, "not controlled: above\nthe target, below\nthe base rate", (0.10, 0.163),
          (0.13, 0.06), rad=0.3)  # fmt: skip
    ax = axes[2]
    for mode, color in (("mar", BLUE), ("mnar", ORANGE)):
        h = s[(s["mode"] == mode) & ((s.gamma == 1.0) | (mode == "mar"))]
        g = h.groupby("eps")[["observed_risk", "realised_risk", "fresh_risk"]].mean()
        ax.plot(g.index, g.realised_risk, "o-", color=color, lw=2, ms=5, mec="white", mew=1.5)
        ax.plot(g.index, g.fresh_risk, ls=(0, (2, 2)), color=color, lw=1.2)
        ax.plot(g.index, g.observed_risk, "o", color=color, ms=5, mfc="white", mew=1.5)
    ax.set_title("synthetic benchmark: catalogue risk", loc="left", color=INK, fontsize=10)
    _note(ax, "self-selected:\nrealised risk 2.1 to\n2.6 times the target", (0.037, 0.095),
          (0.004, 0.255), rad=0.25)  # fmt: skip
    _note(ax, "at random:\non target", (0.07, 0.066), (0.135, 0.105), rad=0.3)
    _note(ax, "open circles: risk on\nheld-out rated items;\ndashed: a fresh rating",
          (0.10, 0.079), (0.115, 0.03), rad=-0.3)  # fmt: skip
    fig.tight_layout()
    _save(fig, out, "guarantee")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--format", default="svg", choices=["svg", "png", "pdf"])
    args = ap.parse_args()
    global FMT
    FMT = args.format
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_cvar(out)
    if FMT != "pdf":  # the paper uses the still figures only
        anim_cvar(out)
    fig_risk_return(Path(args.results), out)
    fig_guarantee(Path(args.results), out)


if __name__ == "__main__":
    main()
