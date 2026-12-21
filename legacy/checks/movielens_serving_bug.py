"""Reproduces errata A1, B4 and C4 for the MovieLens part of the original notebook.

Re-creates cells 16-19 with the same features and settings (vectorised), then scores items the
way cell 22 does. Usage: python legacy/checks/movielens_serving_bug.py --root data
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from rasvm.data import ensure

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi",
    "Thriller", "War", "Western",
]  # fmt: skip


def main(root: str) -> None:
    d = ensure(root, "ml-100k")
    df = pd.read_csv(d / "u.data", sep="\t", names=["u", "i", "r", "t"])
    items = pd.read_csv(
        d / "u.item", sep="|", names=["i", "title", "rd", "vrd", "url", *GENRES], encoding="latin-1"
    )
    flags = items[GENRES].to_numpy()
    items["cat"] = flags.argmax(axis=1)  # notebook: first flag in column order
    print(f"films with more than one genre flag: {(flags.sum(axis=1) > 1).sum()} of {len(items)}")

    df = df.merge(items[["i", "cat"]], on="i")
    uf = df.groupby("u").agg(
        ar=("r", "mean"), sr=("r", "std"), n=("r", "size"), cd=("cat", "nunique"), rec=("t", "max")
    )
    uf["cd"] /= len(GENRES)
    itf = df.groupby("i").agg(iar=("r", "mean"), pop=("r", "size"))

    def feats(users, its, rec_div):
        u, i = uf.loc[users], itf.loc[its]
        return np.c_[u.ar, u.sr, u.n, u.cd, u.rec / rec_div, i.iar, i["pop"]]

    rng = np.random.default_rng(42)
    pos = df.sample(10000, random_state=42)
    seen = set(zip(df.u, df.i, strict=True))
    all_u, all_i = df.u.unique(), df.i.unique()
    neg = []
    while len(neg) < 10000:
        a, b = rng.choice(all_u), rng.choice(all_i)
        if (a, b) not in seen:
            neg.append((a, b))
    neg = np.array(neg)
    X = np.r_[feats(pos.u.values, pos.i.values, 1e9), feats(neg[:, 0], neg[:, 1], 1e9)]
    y = np.r_[np.ones(10000), np.zeros(10000)]
    sc = StandardScaler().fit(X)  # as in the notebook: fit before the split
    Xtr, Xte, ytr, yte = train_test_split(
        sc.transform(X), y, test_size=0.2, random_state=42, stratify=y
    )
    t0 = time.time()
    svm = SVC(C=10, gamma="scale", probability=True, random_state=42, class_weight="balanced")
    svm.fit(Xtr, ytr)
    auc_svm = roc_auc_score(yte, svm.predict_proba(Xte)[:, 1])
    print(f"SVM ({time.time() - t0:.0f}s) test AUC: {auc_svm:.4f}")
    print(f"item popularity alone, AUC: {roc_auc_score(yte, Xte[:, 6]):.4f}")
    lr = LogisticRegression().fit(Xtr[:, 5:7], ytr)
    auc_lr = roc_auc_score(yte, lr.predict_proba(Xte[:, 5:7])[:, 1])
    print(f"logistic on the two item features, AUC: {auc_lr:.4f}")

    for div in (1e9, 1e6):  # training used /1e9, the scoring code (cell 22) uses /1e6
        for user in (5, 10, 15, 100):
            p = svm.predict_proba(sc.transform(feats(np.repeat(user, len(all_i)), all_i, div)))[
                :, 1
            ]
            print(
                f"recency/{div:.0e} user {user:3d}: min {p.min():.4f} max {p.max():.4f} "
                f"distinct {np.unique(p.round(6)).size}"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    main(ap.parse_args().root)
