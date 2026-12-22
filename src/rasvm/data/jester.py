"""Jester dataset 1: 73,421 users x 100 jokes, ratings in [-10, 10], 99 = not rated."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .registry import DATASETS
from .store import ensure

N_JOKES = 100
MISSING = 99.0
# Jokes rated by (almost) every user; 1-based ids as in the dataset documentation.
DENSE_JOKES = (5, 7, 8, 13, 15, 16, 17, 18, 19, 20)
FILES = ("jester-data-1.xls", "jester-data-2.xls", "jester-data-3.xls")


def parse_sheet(raw: np.ndarray, source: str = "sheet") -> np.ndarray:
    """Turn a raw sheet (count column + 100 rating columns) into a float matrix with NaN gaps.

    Checks the documented format: 101 columns, every rating in [-10, 10] or exactly 99, and the
    first column equal to the number of rated jokes in that row.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != N_JOKES + 1:
        raise ValueError(f"{source}: expected {N_JOKES + 1} columns, got shape {raw.shape}")
    counts, r = raw[:, 0], raw[:, 1:].copy()
    missing = r == MISSING
    bad = ~missing & ((r < -10) | (r > 10) | ~np.isfinite(r))
    if bad.any():
        raise ValueError(f"{source}: {int(bad.sum())} ratings outside [-10, 10]")
    if not np.array_equal(counts, (~missing).sum(axis=1)):
        raise ValueError(f"{source}: count column disagrees with the ratings")
    r[missing] = np.nan
    return r


class Jester1:
    """Reader for the pinned Jester dataset 1 files.

    Parsing the xls files takes tens of seconds, so the parsed matrix is cached next to them in
    `ratings.npz`, tagged with the source digests; a cache made from other files is rebuilt.
    """

    def __init__(self, root: str | Path = "data", verify: bool = True):
        self.folder = ensure(root, "jester-1") if verify else Path(root) / "jester-1"

    def matrix(self) -> np.ndarray:
        """Users x 100 float32 matrix (rows in file order 1, 2, 3), NaN where not rated."""
        tag = np.array([DATASETS["jester-1"].files[f] for f in FILES])
        cache = self.folder / "ratings.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as z:
                if np.array_equal(z["sources"], tag):
                    return z["R"]
        parts = [
            parse_sheet(pd.read_excel(self.folder / f, header=None).to_numpy(), f) for f in FILES
        ]
        R = np.vstack(parts).astype(np.float32)
        np.savez_compressed(cache, R=R, sources=tag)
        return R


@dataclass(frozen=True)
class JesterSplit:
    """User-level split for the dense-block protocol (see docs/ROADMAP.md).

    train: training users' full rows. history: test users' rows with the dense block blanked.
    targets: test users' dense-block ratings (users x 10), the only place they appear.
    """

    train_users: np.ndarray
    test_users: np.ndarray
    train: np.ndarray
    history: np.ndarray
    targets: np.ndarray


def split_users(n_users: int, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be in (0, 1)")
    perm = np.random.default_rng(seed).permutation(n_users)
    n_test = round(test_frac * n_users)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def dense_block_split(R: np.ndarray, test_frac: float = 0.2, seed: int = 0) -> JesterSplit:
    tr, te = split_users(R.shape[0], test_frac, seed)
    dense = np.array(DENSE_JOKES) - 1
    history = R[te].copy()
    history[:, dense] = np.nan
    return JesterSplit(tr, te, R[tr].copy(), history, R[te][:, dense].copy())
