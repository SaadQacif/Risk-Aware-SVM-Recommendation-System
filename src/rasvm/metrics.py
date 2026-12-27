"""Ranking and calibration metrics.

Ranking metrics are tie-aware: when several items share a score, the reported value is the
exact expectation over a uniformly random order of the tied items (McSherry and Najork 2008).
A model that outputs the same score for every item therefore gets the score of a random ranking,
not whatever order the items happened to be stored in. Scores tie only when exactly equal as
floats; no tolerance is applied.

For a tie group occupying positions s+1..s+g of the ranking (1-based), each member

  * is in the top k with probability  clip(k - s, 0, g) / g,
  * has expected DCG discount         (1/g) * sum_{q=s+1}^{min(s+g, k)} 1 / log2(q + 1).

References:
    McSherry and Najork 2008, https://doi.org/10.1007/978-3-540-78646-7_38
    Kumar, Liang and Ma 2019, https://papers.nips.cc/paper/8635-verified-uncertainty-calibration
"""

from __future__ import annotations

import numpy as np


def _tie_groups(scores):
    """For each item: (start, size) of its tie group in descending score order."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError("scores must be 1-d")
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN")
    n = len(scores)
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    new_group = np.r_[True, s[1:] != s[:-1]] if n else np.zeros(0, bool)
    gid = np.cumsum(new_group) - 1
    starts = np.flatnonzero(new_group)
    sizes = np.diff(np.r_[starts, n])
    start, size = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    start[order], size[order] = starts[gid], sizes[gid]
    return start, size


def topk_inclusion(scores, k: int) -> np.ndarray:
    """Probability that each item is in the top k under random tie-breaking."""
    if k < 1:
        raise ValueError("k must be >= 1")
    start, size = _tie_groups(scores)
    return np.clip(k - start, 0, size) / np.maximum(size, 1)


def expected_discount(scores, k: int) -> np.ndarray:
    """Expected DCG discount of each item, truncated at rank k."""
    if k < 1:
        raise ValueError("k must be >= 1")
    start, size = _tie_groups(scores)
    n = len(start)
    # D[q] = sum_{i=1}^{q} 1/log2(i+1), D[0] = 0, for q up to min(n, k)
    m = min(n, k)
    D = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, m + 2)))]
    lo = np.minimum(start, m)
    hi = np.minimum(start + size, m)
    return (D[hi] - D[lo]) / np.maximum(size, 1)


def dcg_at_k(scores, gains, k: int) -> float:
    gains = np.asarray(gains, dtype=float)
    return float(expected_discount(scores, k) @ gains)


def ndcg_at_k(scores, gains, k: int) -> float:
    """Expected DCG@k divided by the ideal DCG@k. NaN when every gain is zero."""
    gains = np.asarray(gains, dtype=float)
    if np.any(gains < 0):
        raise ValueError("gains must be non-negative")
    ideal = np.sort(gains)[::-1][:k]
    idcg = float(ideal @ (1.0 / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg_at_k(scores, gains, k) / idcg if idcg > 0 else float("nan")


def recall_at_k(scores, relevant, k: int) -> float:
    """Expected share of relevant items in the top k. NaN when nothing is relevant."""
    relevant = np.asarray(relevant, dtype=bool)
    n = relevant.sum()
    return float(topk_inclusion(scores, k)[relevant].sum() / n) if n else float("nan")


def bad_hit_rate_at_k(scores, bad, k: int) -> float:
    """Expected share of the top k that is disliked; the top k has min(k, n) items."""
    bad = np.asarray(bad, dtype=bool)
    if len(bad) == 0:
        return float("nan")
    return float(topk_inclusion(scores, k)[bad].sum() / min(k, len(bad)))


# --- calibration ------------------------------------------------------------------------------


def _check_prob(p, y):
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("p and y must be 1-d arrays of the same length")
    if np.any((p < 0) | (p > 1)) or not np.all((y == 0) | (y == 1)):
        raise ValueError("p must be in [0, 1] and y in {0, 1}")
    return p, y


def brier(p, y) -> float:
    p, y = _check_prob(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    """Mean negative log-likelihood. Infinite if a certain prediction is wrong; no clipping."""
    p, y = _check_prob(p, y)
    with np.errstate(divide="ignore"):
        ll = np.where(y == 1, np.log(p), np.log1p(-p))
    return float(-ll.mean())


def reliability(p, y, n_bins: int = 15, strategy: str = "uniform"):
    """Per-bin (count, mean prediction, observed frequency).

    uniform: bins [0, 1/B), ..., [(B-1)/B, 1], so p = 1 falls in the last bin.
    quantile: B bins with (nearly) equal counts, split at sorted positions; equal predictions
    always share a bin, so bins can be uneven when many predictions tie.
    Empty bins are dropped.
    """
    p, y = _check_prob(p, y)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "uniform":
        b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    elif strategy == "quantile":
        # rank of the first occurrence of each value, so equal predictions share a bin
        first = np.searchsorted(np.sort(p), p, side="left")
        b = first * n_bins // max(len(p), 1)
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    count = np.bincount(b, minlength=n_bins)
    keep = count > 0
    conf = np.bincount(b, weights=p, minlength=n_bins)[keep] / count[keep]
    freq = np.bincount(b, weights=y, minlength=n_bins)[keep] / count[keep]
    return count[keep], conf, freq


def ece(p, y, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Expected calibration error: sum over bins of (n_b / n) * |freq_b - conf_b|.

    With fixed bins this estimate is biased upwards on finite samples and depends on the bin
    count (Kumar, Liang and Ma 2019), so report the bin count and read it next to the Brier score.
    """
    count, conf, freq = reliability(p, y, n_bins, strategy)
    return float(np.sum(count / count.sum() * np.abs(freq - conf)))
