"""Per-user evaluation for the two protocols in docs/ROADMAP.md.

P1 ranks each user's held-out rated items; it is where the bad-hit rate is defined.
P2 ranks every item the user did not rate in training; it measures recall and NDCG against
held-out ratings at or above a relevance threshold, and catalogue coverage.

Both return one row per user so that later steps can run paired tests across users.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .metrics import bad_hit_rate_at_k, ndcg_at_k, recall_at_k, topk_inclusion


def movielens_gain(r: np.ndarray) -> np.ndarray:
    """Graded gain 2^r - 1 for ratings 1..5."""
    return 2.0 ** np.asarray(r, dtype=float) - 1.0


def evaluate_p1(
    test: pd.DataFrame,
    scores,
    k: int = 10,
    bad: Callable[[np.ndarray], np.ndarray] = lambda r: r <= 2,
    gain: Callable[[np.ndarray], np.ndarray] = movielens_gain,
) -> pd.DataFrame:
    """`test` has columns user, item, rating; `scores[j]` scores row j of `test`."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(test):
        raise ValueError("one score per test row is needed")
    df = test[["user", "item", "rating"]].assign(score=scores)
    rows = []
    for user, g in df.groupby("user", sort=True):
        r = g["rating"].to_numpy(dtype=float)
        s = g["score"].to_numpy()
        rows.append(
            {
                "user": user,
                "n_items": len(g),
                "ndcg": ndcg_at_k(s, gain(r), k),
                "bad_hit": bad_hit_rate_at_k(s, bad(r), k),
            }
        )
    return pd.DataFrame(rows)


def evaluate_p2(
    train: pd.DataFrame,
    test: pd.DataFrame,
    users: np.ndarray,
    items: np.ndarray,
    score_matrix: np.ndarray,
    k: int = 10,
    relevant_min: float = 4,
) -> tuple[pd.DataFrame, float]:
    """Full-catalogue ranking.

    `score_matrix[a, b]` scores user `users[a]` for item `items[b]`. Items the user rated in
    `train` are removed from their candidate list. Users with no relevant held-out item are left
    out of the per-user table (recall is undefined for them) but still count for coverage.

    Coverage is the expected share of `items` that appear in at least one user's top k, with ties
    broken independently and uniformly at random for each user.

    Only users in `users` and items in `items` are evaluated: held-out ratings of other items, and
    users missing from `users`, are ignored, so pass the full catalogue and user list.
    """
    users, items = np.asarray(users), np.asarray(items)
    S = np.asarray(score_matrix, dtype=float)
    if S.shape != (len(users), len(items)):
        raise ValueError("score_matrix must be len(users) x len(items)")
    col = pd.Index(items)
    seen = train.groupby("user")["item"].apply(lambda x: col.get_indexer(x[x.isin(col)]))
    rel = (
        test[test["rating"] >= relevant_min]
        .groupby("user")["item"]
        .apply(lambda x: col.get_indexer(x[x.isin(col)]))
    )
    log_miss = np.zeros(len(items))  # sum over users of log P(item not in that user's top k)
    rows = []
    for a, user in enumerate(users):
        cand = np.ones(len(items), dtype=bool)
        if user in seen.index:
            cand[seen[user]] = False
        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            continue
        p_in = topk_inclusion(S[a, idx], k)
        with np.errstate(divide="ignore"):
            log_miss[idx] += np.log1p(-np.minimum(p_in, 1.0))
        if user in rel.index and len(rel[user]):
            relevant = np.isin(idx, rel[user])
            rows.append(
                {
                    "user": user,
                    "n_relevant": int(relevant.sum()),
                    "recall": recall_at_k(S[a, idx], relevant, k),
                    "ndcg": ndcg_at_k(S[a, idx], relevant.astype(float), k),
                }
            )
    coverage = float(np.mean(1.0 - np.exp(log_miss)))
    return pd.DataFrame(rows), coverage
