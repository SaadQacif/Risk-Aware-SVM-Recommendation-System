"""Shared pieces of the study scripts: model grids, splits and metric helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rasvm.data.movielens import GENRES, MovieLens100K
from rasvm.evaluate import evaluate_p1
from rasvm.metrics import brier, ece
from rasvm.models import SVOR, FrankHallSVM, GaussianMF, OrdinalLogit
from rasvm.rankers import all_rankers, score
from rasvm.risk import prob_at_most

K = 10
BAD = 2.0
MIN_ITEMS = K + 1  # P1 ranking comparisons use users with more than k held-out items

DIST_GRIDS = {
    "ordinal_logit": [{"l2": v} for v in (100.0, 1000.0, 3000.0)],
    "gaussian_mf": [{"rank": 5, "lam": 10.0}, {"rank": 10, "lam": 15.0}, {"rank": 20, "lam": 15.0}],
    "frank_hall_svm": [{"C": v} for v in (0.001, 0.003, 0.01, 0.03)],
    "svor": [{"C": v} for v in (0.0003, 0.001, 0.003, 0.01)],
}


def genres_frame(ml: MovieLens100K) -> pd.DataFrame:
    ids, G = ml.genre_matrix()
    return pd.DataFrame(G, index=ids, columns=list(GENRES))


def make(name: str, params: dict, genres: pd.DataFrame):
    if name == "ordinal_logit":
        return _WithGenres(OrdinalLogit(**params), genres)
    if name == "gaussian_mf":
        return GaussianMF(**params)
    if name == "frank_hall_svm":
        return FrankHallSVM(genres, **params)
    if name == "svor":
        return SVOR(genres, **params)
    raise ValueError(name)


class _WithGenres:
    def __init__(self, model, genres):
        self.model, self.genres = model, genres

    def fit(self, train):
        self.model.fit(train, item_features=self.genres)
        return self

    def predict_dist(self, users, items):
        return self.model.predict_dist(users, items)


def inner_split(train: pd.DataFrame, fold: str, frac: float = 0.10):
    rng = np.random.default_rng([0, int(fold[1]) if fold[1].isdigit() else 9])
    m = rng.random(len(train)) < frac
    return train[~m].reset_index(drop=True), train[m].reset_index(drop=True)


def dist_metrics(levels, P, ratings) -> dict:
    r = np.asarray(ratings, float)
    idx = np.searchsorted(levels, r)
    ll = float(-np.log(np.maximum(P[np.arange(len(r)), idx], 1e-300)).mean())
    p_bad = prob_at_most(levels, P, BAD)
    y_bad = (r <= BAD).astype(float)
    return {
        "log_loss": ll,
        "rmse": float(np.sqrt(np.mean((P @ levels - r) ** 2))),
        "brier_bad": brier(p_bad, y_bad),
        "ece_bad": ece(p_bad, y_bad),
    }


def ranker_tables(held: pd.DataFrame, levels, P) -> dict[str, pd.DataFrame]:
    """P1 per-user tables (users with more than k held-out items) for every ranker."""
    keep = held.groupby("user")["item"].transform("size") >= MIN_ITEMS
    h, Pk = held[keep.to_numpy()], P[keep.to_numpy()]
    out = {}
    for name, param in all_rankers():
        tag = name if param is None else f"{name}_{param}"
        s = score(name, levels, Pk, param, cut=BAD)
        out[tag] = evaluate_p1(h, s, k=K, bad=lambda r: r <= BAD).set_index("user")
    return out
