"""A synthetic rating world fitted to MovieLens 100k, where every rating distribution is known.

Real data cannot say how often a recommender shows a user something they would dislike among
items they never rated. This world can. Each (user, item) pair has a true distribution

    P(r <= v_j) = sigmoid((theta_j - m_ui) / s),   m_ui = mu + b_u + b_i + p_u . q_i,

a cumulative-logit model on a matrix-factorisation mean. `fit_world` takes m_ui from a `BiasedMF`
fitted to training ratings, the scale from its out-of-fold residuals, and the thresholds theta
so that the world's rating distribution over the observed pairs matches the training data.

With one scale s for every pair the world is a location family: every pair's distribution is a
shift of one shape, so the mean, CVaR_a and P(r <= t) all rank items the same way (docs/theory.md,
Proposition 8) and risk-aware ranking cannot help. With `item_scale=True` each item gets its own
scale s_i, from its out-of-fold residuals shrunk towards the global scale with a prior weight of
`prior` ratings; items then differ in how polarising they are, as real films do.

Ratings are then drawn for every pair, and each user observes as many items as in the real data,
chosen in one of two ways:

* "mar": uniformly at random among all items (missing at random);
* "mnar": with probability proportional to rho[r] * pop_i, where r is the drawn rating and pop_i
  the item's real popularity. rho increasing in r is self-selection: users rate what they like.
  The default rho = (1, 1.5, 2.5, 4, 6) is an assumption, chosen so that observed ratings skew
  high relative to random exposure, as Marlin and Zemel (2009) found on Yahoo! data.

References:
    Marlin and Zemel 2009, https://doi.org/10.1145/1639714.1639717
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from .models.mf import BiasedMF

LEVELS = np.arange(1.0, 6.0)
RHO = (1.0, 1.5, 2.5, 4.0, 6.0)


@dataclass
class World:
    users: np.ndarray  # user ids, rows of m
    items: np.ndarray  # item ids, columns of m
    m: np.ndarray  # users x items latent means
    theta: np.ndarray  # K-1 thresholds
    s: np.ndarray  # logistic scale of each item

    def cdf(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """True P(r <= v_j), j = 1..K-1, for row indices a and column indices b."""
        return expit((self.theta[None, :] - self.m[a, b][:, None]) / self.s[b][:, None])

    def dist(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        F = self.cdf(a, b)
        F = np.c_[np.zeros(len(F)), F, np.ones(len(F))]
        return np.diff(F, axis=1)

    def sample_ratings(self, rng) -> np.ndarray:
        """One full users x items matrix of ratings drawn from the true distributions."""
        u = rng.random(self.m.shape)
        out = np.ones(self.m.shape)
        for j in range(len(self.theta)):  # r > v_j where u exceeds P(r <= v_j)
            out += u > expit((self.theta[j] - self.m) / self.s[None, :])
        return out

    def observe(self, R: np.ndarray, n_per_user: np.ndarray, mode: str, rng, pop=None, rho=RHO):
        """DataFrame of observed (user, item, rating) under the chosen missingness."""
        rows = []
        n_items = R.shape[1]
        for a in range(R.shape[0]):
            k = int(n_per_user[a])
            if mode == "mar":
                w = np.ones(n_items)
            elif mode == "mnar":
                w = np.asarray(rho)[R[a].astype(int) - 1] * (pop if pop is not None else 1.0)
            else:
                raise ValueError("mode must be 'mar' or 'mnar'")
            pick = rng.choice(n_items, size=k, replace=False, p=w / w.sum())
            rows.append(np.c_[np.full(k, a), pick, R[a, pick]])
        A = np.vstack(rows)
        a, b = A[:, 0].astype(int), A[:, 1].astype(int)
        return pd.DataFrame({"user": self.users[a], "item": self.items[b], "rating": A[:, 2]})


def _thresholds_for(m_obs: np.ndarray, s: np.ndarray, target_cdf: np.ndarray) -> np.ndarray:
    """theta_j solving mean over observed pairs of sigmoid((theta_j - m)/s) = target F_j."""
    lo, hi = m_obs.min() - 50 * s.max(), m_obs.max() + 50 * s.max()
    return np.array(
        [brentq(lambda t, F=F: expit((t - m_obs) / s).mean() - F, lo, hi) for F in target_cdf]
    )


def fit_world(
    train: pd.DataFrame,
    rank: int = 10,
    lam: float = 15.0,
    seed: int = 0,
    item_scale: bool = False,
    prior: float = 20.0,
) -> World:
    users, items = np.unique(train["user"]), np.unique(train["item"])
    mf = BiasedMF(rank=rank, lam=lam, n_iter=15, seed=seed).fit(train)
    uu, ii = np.meshgrid(users, items, indexing="ij")
    m = mf.predict(uu.ravel(), ii.ravel()).reshape(len(users), len(items))
    # scale from out-of-fold residuals; a logistic with scale s has sd s * pi / sqrt(3)
    fold = np.random.default_rng(seed + 1).permutation(len(train)) % 5
    resid = np.empty(len(train))
    for f in range(5):
        hold = fold == f
        part = BiasedMF(rank=rank, lam=lam, n_iter=15, seed=seed).fit(train[~hold])
        resid[hold] = train["rating"].to_numpy(float)[hold] - part.predict(
            train["user"].to_numpy()[hold], train["item"].to_numpy()[hold]
        )
    ua = pd.Index(users).get_indexer(train["user"])
    ib = pd.Index(items).get_indexer(train["item"])
    v = np.mean(resid**2)
    if item_scale:
        n_i = np.bincount(ib, minlength=len(items))
        ss_i = np.bincount(ib, weights=resid**2, minlength=len(items))
        v_i = (ss_i + prior * v) / (n_i + prior)
    else:
        v_i = np.full(len(items), v)
    s = np.sqrt(v_i) * np.sqrt(3) / np.pi
    counts = np.bincount(np.searchsorted(LEVELS, train["rating"]), minlength=5)
    target = np.cumsum(counts)[:-1] / counts.sum()
    theta = _thresholds_for(m[ua, ib], s[ib], target)
    return World(users, items, m, theta, s)
