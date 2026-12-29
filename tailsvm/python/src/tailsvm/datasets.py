# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Readers for public rating datasets, from copies the user has downloaded.

tailsvm ships no data and downloads nothing. Each dataset keeps its own terms; `SOURCES` gives
where to get it, its terms and what to cite, and `describe` prints them. The SHA-256 digests are
those of the copies used in the accompanying study, so `verify` can tell whether a local copy is
the same.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Source:
    name: str
    homepage: str
    terms: str
    cite: str
    files: dict[str, str] = field(default_factory=dict)


SOURCES = {
    "movielens-100k": Source(
        name="MovieLens 100K",
        homepage="https://grouplens.org/datasets/movielens/100k",
        terms="Research use; no redistribution or commercial use without permission from "
        "GroupLens; see https://files.grouplens.org/datasets/movielens/ml-100k-README.txt",
        cite="Harper and Konstan (2015), https://doi.org/10.1145/2827872",
        files={"u.data": "06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490"},
    ),
    "jester-1": Source(
        name="Jester dataset 1",
        homepage="https://eigentaste.berkeley.edu/dataset",
        terms="Free for research use when acknowledged",
        cite="Goldberg, Roeder, Gupta and Perkins (2001), https://doi.org/10.1023/A:1011419012209",
        files={
            "jester-data-1.xls": "ff4ae5462a7fffc11002a7695f5b3907e8d10b5660de677016d45933ca4f681d",
            "jester-data-2.xls": "bb039e58b17a305aa2f9439475ebe45d0c35d71c8cec561272e4c58369b7c584",
            "jester-data-3.xls": "4c092d1963b9ad0ea69d8bd863c533276519bd61d43ee95770e9f75747eac3fd",
        },
    ),
    "coat": Source(
        name="Coat",
        homepage="https://www.cs.cornell.edu/~schnabts/mnar/",
        terms="CC BY-NC 4.0",
        cite="Schnabel, Swaminathan, Singh, Chandak and Joachims (2016), "
        "https://proceedings.mlr.press/v48/schnabel16.html",
        files={
            "train.ascii": "a87bd9e7eaf3b89f976df3f25d4aa5d5d871be8a00b58947df9e6e015559bd37",
            "test.ascii": "de6714ab105a5e0be8166be7fd313901b29f9a09c3bea307901457d1d71847e6",
            "item_features.ascii": (
                "edea8217ec5606779b4d3bf819f7591dc63bcd5194d619e8048c2322d07630b1"
            ),
        },
    ),
}


def describe(name: str) -> str:
    s = SOURCES[name]
    return f"{s.name}\n  get it from: {s.homepage}\n  terms: {s.terms}\n  cite: {s.cite}"


def _find(root, base: str) -> Path:
    hits = [p for p in Path(root).rglob(base) if p.is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one file named {base} under {root}, found {len(hits)}")
    return hits[0]


def verify(name: str, root: str | Path) -> dict[str, bool]:
    """Whether each file of the dataset under `root` has the study's digest."""
    out = {}
    for base, digest in SOURCES[name].files.items():
        out[base] = hashlib.sha256(_find(root, base).read_bytes()).hexdigest() == digest
    return out


def load_movielens100k(root: str | Path) -> np.ndarray:
    """u.data as an (n, 4) integer array of user, item, rating, timestamp."""
    return np.loadtxt(_find(root, "u.data"), dtype=np.int64)


def load_coat(root: str | Path) -> dict[str, np.ndarray]:
    """Coat's self-selected and random rating matrices (users x items, 0 = not rated) and the
    one-hot item covariates."""
    return {
        "self_selected": np.loadtxt(_find(root, "train.ascii")).astype(np.int8),
        "random": np.loadtxt(_find(root, "test.ascii")).astype(np.int8),
        "item_features": np.loadtxt(_find(root, "item_features.ascii")).astype(np.int8),
    }


def load_jester1(root: str | Path) -> np.ndarray:
    """Jester dataset 1 as a float matrix, NaN where not rated. Needs tailsvm[jester]."""
    import pandas as pd

    parts = []
    for base in ("jester-data-1.xls", "jester-data-2.xls", "jester-data-3.xls"):
        raw = pd.read_excel(_find(root, base), header=None).to_numpy(float)[:, 1:]
        raw[raw == 99] = np.nan
        parts.append(raw)
    return np.vstack(parts)
