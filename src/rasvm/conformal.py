"""Conformal risk control for recommendation sets (docs/theory.md, Theorem 7).

For user i and strictness l in [0, 1], the recommended set is the items with predicted dislike
probability strictly below 1 - l; the loss is the number of recommended items the user dislikes
divided by the number m of candidate items, a candidate-normalised harmful exposure. It is not
the share of recommended items that are disliked; `recommended_dislike_share` reports that. The
loss is in [0, 1], non-increasing in l, and 0 at
l = 1 (empty set). Given n exchangeable calibration users,

    l_hat = min { l in grid : n/(n+1) * mean_i L_i(l) + 1/(n+1) <= eps }

gives E[L_new(l_hat)] <= eps (Angelopoulos et al. 2024). Using a finite grid that contains l = 1
keeps the guarantee: the infimum over the grid is at least the infimum over [0, 1].

References:
    Angelopoulos et al. 2024, https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html
"""

from __future__ import annotations

import numpy as np

GRID = np.linspace(0.0, 1.0, 1001)


def set_losses(p_bad: np.ndarray, y_bad: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Loss of every user at every l. p_bad, y_bad: users x m. Returns users x len(grid)."""
    p_bad, y_bad = np.asarray(p_bad, float), np.asarray(y_bad, float)
    if p_bad.shape != y_bad.shape:
        raise ValueError("p_bad and y_bad must have the same shape")
    m = p_bad.shape[1]
    inside = in_set(p_bad[:, :, None], np.asarray(grid)[None, None, :])
    return (inside * y_bad[:, :, None]).sum(axis=1) / m


def in_set(p_bad, lam):
    """Item membership at strictness lam. The one comparison used everywhere, so that losses and
    set sizes agree at floating-point boundaries."""
    return (1.0 - np.asarray(p_bad, float)) > lam


def risk_control(cal_losses: np.ndarray, eps: float, grid: np.ndarray = GRID, B: float = 1.0):
    """Smallest l on the grid whose inflated calibration risk is at most eps."""
    L = np.asarray(cal_losses, float)
    if not np.all(np.isfinite(L)) or np.any(L < 0) or np.any(L > B):
        raise ValueError(f"losses must lie in [0, B] with B = {B}")
    if np.any(np.diff(L, axis=1) > 1e-12):
        raise ValueError("losses must be non-increasing in l")
    if grid[-1] != 1.0 or np.any(L[:, -1] != 0):
        raise ValueError("the grid must end at l = 1 with zero loss")
    n = L.shape[0]
    bound = n / (n + 1) * L.mean(axis=0) + B / (n + 1)
    ok = np.flatnonzero(bound <= eps)
    return float(grid[ok[0]]) if len(ok) else 1.0


def set_sizes(p_bad: np.ndarray, lam: float) -> np.ndarray:
    return in_set(p_bad, lam).sum(axis=1)


def recommended_dislike_share(p_bad, y_bad, lam: float) -> float:
    """Pooled share of recommended items that are disliked, sum of dislikes over sum of set sizes.
    Not controlled by risk_control; reported next to it. NaN when nothing is recommended."""
    inside = in_set(p_bad, lam)
    n = inside.sum()
    return float((inside * np.asarray(y_bad, float)).sum() / n) if n else float("nan")
