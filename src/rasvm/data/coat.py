"""Coat (Schnabel et al. 2016): 290 users x 300 coats, ratings 1 to 5, 0 = not rated.

Each user rated 24 coats they had explored while shopping (`train.ascii`, self-selected) and 16
coats picked at random by the experimenters (`test.ascii`). The release also has binary user and
item covariates. The data are CC BY-NC 4.0 and are not redistributed with this project.

Users and coats are numbered from 1 here, in file order, as in MovieLens.

References:
    Schnabel et al. 2016, https://proceedings.mlr.press/v48/schnabel16.html
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .store import ensure

N_USERS, N_ITEMS = 290, 300
N_SELECTED, N_RANDOM = 24, 16


def parse_ratings(raw: np.ndarray, per_user: int, source: str = "matrix") -> np.ndarray:
    """Check a users x items rating matrix against the documented design and return it as int.

    Every entry must be an integer in 0..5 and every user must have exactly `per_user` ratings.
    """
    M = np.asarray(raw, dtype=float)
    if M.shape != (N_USERS, N_ITEMS):
        raise ValueError(f"{source}: expected shape {(N_USERS, N_ITEMS)}, got {M.shape}")
    if not np.all(np.isfinite(M)) or np.any(M != np.round(M)) or M.min() < 0 or M.max() > 5:
        raise ValueError(f"{source}: entries must be integers in 0..5")
    counts = (M > 0).sum(axis=1)
    if np.any(counts != per_user):
        bad = np.flatnonzero(counts != per_user)
        raise ValueError(f"{source}: {len(bad)} users without exactly {per_user} ratings")
    return M.astype(np.int8)


def parse_features(raw: np.ndarray, n_rows: int, source: str = "features") -> np.ndarray:
    F = np.asarray(raw, dtype=float)
    if F.ndim != 2 or F.shape[0] != n_rows:
        raise ValueError(f"{source}: expected {n_rows} rows, got shape {F.shape}")
    if not np.isin(F, (0.0, 1.0)).all():
        raise ValueError(f"{source}: features must be 0 or 1")
    return F.astype(np.int8)


def to_long(M: np.ndarray, mask: np.ndarray | None = None) -> pd.DataFrame:
    """Rated entries (optionally restricted to `mask`) as a user, item, rating frame, 1-based."""
    keep = M > 0 if mask is None else (M > 0) & mask
    u, i = np.nonzero(keep)
    return pd.DataFrame({"user": u + 1, "item": i + 1, "rating": M[u, i].astype(float)})


def holdout_mask(M: np.ndarray, n_hold: int, seed: int) -> np.ndarray:
    """Per user, in increasing user order, a permutation of the user's rated coats from one
    generator seeded with `seed`; the first `n_hold` are held out. Returns a boolean mask."""
    rng = np.random.default_rng(seed)
    H = np.zeros(M.shape, dtype=bool)
    for u in range(M.shape[0]):
        rated = np.flatnonzero(M[u] > 0)
        if len(rated) <= n_hold:
            raise ValueError(f"user {u + 1} has {len(rated)} ratings, cannot hold out {n_hold}")
        H[u, rng.permutation(rated)[:n_hold]] = True
    return H


def item_frame(F: np.ndarray) -> pd.DataFrame:
    """Item covariates indexed by 1-based coat id, in the shape `rasvm.models.svm` takes."""
    return pd.DataFrame(F, index=np.arange(1, F.shape[0] + 1),
                        columns=[f"f{k}" for k in range(F.shape[1])])  # fmt: skip


class Coat:
    """Reader for the pinned Coat files."""

    def __init__(self, root: str | Path = "data", verify: bool = True):
        self.folder = ensure(root, "coat") if verify else Path(root) / "coat"

    def _load(self, name: str) -> np.ndarray:
        return np.loadtxt(self.folder / name)

    def self_selected(self) -> np.ndarray:
        return parse_ratings(self._load("train.ascii"), N_SELECTED, "train.ascii")

    def random(self) -> np.ndarray:
        return parse_ratings(self._load("test.ascii"), N_RANDOM, "test.ascii")

    def item_features(self) -> pd.DataFrame:
        return item_frame(parse_features(self._load("item_features.ascii"), N_ITEMS, "items"))
