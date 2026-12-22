"""MovieLens 100k: ratings, items (all genre flags), users and the official folds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .store import ensure

GENRES = (
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
    "Thriller", "War", "Western",
)  # fmt: skip
FOLDS = ("u1", "u2", "u3", "u4", "u5", "ua", "ub")
_RATING_COLS = ["user", "item", "rating", "timestamp"]


@dataclass(frozen=True)
class Fold:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame


def _read_ratings(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", names=_RATING_COLS, dtype="int64")
    if not df["rating"].between(1, 5).all():
        raise ValueError(f"{path}: ratings outside 1..5")
    if df.duplicated(["user", "item"]).any():
        raise ValueError(f"{path}: duplicate (user, item) pairs")
    return df


class MovieLens100K:
    """Reader for the pinned ml-100k files. `verify=False` is for tests on fixture files."""

    def __init__(self, root: str | Path = "data", verify: bool = True):
        self.folder = ensure(root, "ml-100k") if verify else Path(root) / "ml-100k"

    def ratings(self) -> pd.DataFrame:
        return _read_ratings(self.folder / "u.data")

    def fold(self, name: str) -> Fold:
        if name not in FOLDS:
            raise ValueError(f"unknown fold {name!r}; official folds are {FOLDS}")
        train = _read_ratings(self.folder / f"{name}.base")
        test = _read_ratings(self.folder / f"{name}.test")
        overlap = train.merge(test, on=["user", "item"])
        if len(overlap):
            raise ValueError(f"fold {name}: {len(overlap)} pairs in both base and test")
        return Fold(name, train, test)

    def items(self) -> pd.DataFrame:
        cols = ["item", "title", "release_date", "video_release_date", "imdb_url", *GENRES]
        df = pd.read_csv(self.folder / "u.item", sep="|", names=cols, encoding="latin-1")
        df[list(GENRES)] = df[list(GENRES)].astype("int8")
        return df.drop(columns=["video_release_date", "imdb_url"])

    def genre_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """(item ids, 0/1 matrix items x 19). Multi-genre films keep every flag."""
        df = self.items()
        return df["item"].to_numpy(), df[list(GENRES)].to_numpy()

    def users(self) -> pd.DataFrame:
        cols = ["user", "age", "gender", "occupation", "zip"]
        return pd.read_csv(self.folder / "u.user", sep="|", names=cols, dtype={"zip": str})
