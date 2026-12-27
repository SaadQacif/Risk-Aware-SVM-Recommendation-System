"""Ordinal SVMs that output a full predictive distribution over ratings.

Two variants, both on the same sparse design (see `Design`):

* `FrankHallSVM`: one linear SVM per threshold for P(r > v_t) (Frank and Hall 2001), fitted with
  the squared hinge loss and an l2 penalty (docs/theory.md, Remark 5), each turned
  into a probability by Platt's sigmoid fitted on cross-fitted decision values, then made
  monotone across thresholds by rearrangement (docs/theory.md, Proposition 6).
* `SVOR`: one score w . x shared by every threshold, fitted with a squared hinge on all
  thresholds at once (a smooth variant of Chu and Keerthi's implicit-constraint SVOR); the score
  is mapped to a distribution by a cumulative-logit model fitted on cross-fitted scores, which is
  monotone by construction.

Design per (user, item): one-hot user, one-hot item, and a standardised dense block made of the
six `RatingStats` features, the 19 genre flags, and 19 user-genre affinities (how much the user's
ratings of that genre exceed the item means, shrunk, times the item's flag for that genre). The
dense block is computed out of fold for training rows, as in `OrdinalLogit`.

References:
    Frank and Hall 2001, https://doi.org/10.1007/3-540-44795-4_13
    Platt 2000, https://ei.is.mpg.de/publications/974
    Chu and Keerthi 2007, https://doi.org/10.1162/neco.2007.19.3.792
    Chernozhukov et al. 2009, https://doi.org/10.1093/biomet/asp030
    Bartlett, Jordan and McAuliffe 2006, https://doi.org/10.1198/016214505000000907
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.svm import LinearSVC

from ..features import RatingStats
from .ordinal import nll_and_grad


def rearrange(H: np.ndarray) -> np.ndarray:
    """Sort each row of exceedance probabilities into non-increasing order, then clip to [0, 1]."""
    return np.clip(-np.sort(-np.asarray(H, dtype=float), axis=1), 0.0, 1.0)


def exceedance_to_dist(H: np.ndarray) -> np.ndarray:
    """Rows of P(r > v_t), t = 1..K-1, non-increasing, to rows of P(r = v_j), j = 1..K."""
    H = np.asarray(H, dtype=float)
    ones, zeros = np.ones((len(H), 1)), np.zeros((len(H), 1))
    S = np.c_[ones, H, zeros]  # P(r > v_0) = 1, ..., P(r > v_K) = 0
    return S[:, :-1] - S[:, 1:]


class UserGenreAffinity:
    """a_ug = (sum over u's ratings of genre g of (r - item_mean) ) / (n_ug + prior)."""

    def __init__(self, genres: pd.DataFrame, prior: float = 5.0):
        self.genres, self.prior = genres, prior

    def fit(self, train: pd.DataFrame, item_mean: pd.Series) -> UserGenreAffinity:
        resid = train["rating"].to_numpy(float) - item_mean.reindex(train["item"]).to_numpy()
        G = self.genres.reindex(train["item"]).fillna(0).to_numpy(float)
        df = pd.DataFrame(G * resid[:, None], columns=self.genres.columns)
        df["user"] = train["user"].to_numpy()
        sums = df.groupby("user").sum()
        counts = pd.DataFrame(G, columns=self.genres.columns).assign(user=df["user"])
        counts = counts.groupby("user").sum()
        self.table_ = sums / (counts + self.prior)
        return self

    def transform(self, users, items) -> np.ndarray:
        A = self.table_.reindex(np.asarray(users)).fillna(0.0).to_numpy()
        G = self.genres.reindex(np.asarray(items)).fillna(0.0).to_numpy(float)
        return A * G


class Design:
    """Builds the sparse design matrix; fit on training ratings only."""

    def __init__(self, genres: pd.DataFrame, prior: float = 5.0, n_folds: int = 5, seed: int = 0):
        self.genres, self.prior, self.n_folds, self.seed = genres, prior, n_folds, seed

    def _dense(self, train_part: pd.DataFrame, users, items) -> np.ndarray:
        st = RatingStats(self.prior).fit(train_part)
        f = st.transform(users, items)
        item_mean = pd.Series(st.items_.mean, index=st.items_.ids)
        aff = UserGenreAffinity(self.genres, self.prior).fit(train_part, item_mean)
        stats = np.c_[
            f.user_mean, f.user_var, np.log1p(f.user_n), f.item_mean, f.item_var,
            np.log1p(f.item_n),
        ]  # fmt: skip
        G = self.genres.reindex(np.asarray(items)).fillna(0.0).to_numpy(float)
        return np.c_[stats, G, aff.transform(users, items)]

    def dense_oof(self, train: pd.DataFrame) -> np.ndarray:
        """Unstandardised dense block for training rows, each row computed out of fold."""
        n = len(train)
        fold = np.random.default_rng(self.seed).permutation(n) % self.n_folds
        u, i = train["user"].to_numpy(), train["item"].to_numpy()
        D = np.empty((n, 6 + 2 * self.genres.shape[1]))
        for f in range(self.n_folds):
            hold = fold == f
            D[hold] = self._dense(train[~hold], u[hold], i[hold])
        return D

    def fit_transform(self, train: pd.DataFrame) -> sp.csr_matrix:
        """Design for the training rows. The standardisation constants use all training rows,
        an O(1/n) dependence on each row, as with any fitted scaler."""
        self.users_ = pd.Index(np.unique(train["user"]))
        self.items_ = pd.Index(np.unique(train["item"]))
        u, i = train["user"].to_numpy(), train["item"].to_numpy()
        D = self.dense_oof(train)
        self.mean_, self.sd_ = D.mean(axis=0), D.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        self.train_ = train
        return self._assemble(u, i, D)

    def transform(self, users, items) -> sp.csr_matrix:
        users, items = np.asarray(users), np.asarray(items)
        return self._assemble(users, items, self._dense(self.train_, users, items))

    def _assemble(self, users, items, D) -> sp.csr_matrix:
        n = len(users)
        pu, pi = self.users_.get_indexer(users), self.items_.get_indexer(items)
        rows = np.arange(n)
        U = sp.csr_matrix(
            (np.ones((pu >= 0).sum()), (rows[pu >= 0], pu[pu >= 0])), shape=(n, len(self.users_))
        )
        Im = sp.csr_matrix(
            (np.ones((pi >= 0).sum()), (rows[pi >= 0], pi[pi >= 0])), shape=(n, len(self.items_))
        )
        Ds = sp.csr_matrix((D - self.mean_) / self.sd_)
        return sp.hstack([U, Im, Ds], format="csr")


class Platt:
    """Platt's (2000) sigmoid p = 1 / (1 + exp(A f + B)) fitted by maximum likelihood with his
    smoothed targets t+ = (N+ + 1) / (N+ + 2) and t- = 1 / (N- + 2)."""

    def fit(self, f: np.ndarray, y: np.ndarray) -> Platt:
        f, y = np.asarray(f, float), np.asarray(y, int)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

        def nll(ab):
            z = ab[0] * f + ab[1]  # p = sigmoid(-z)
            # -[t log p + (1 - t) log(1 - p)] with log p = -logaddexp(0, z)
            val = np.sum(t * np.logaddexp(0, z) + (1 - t) * np.logaddexp(0, -z))
            p = expit(-z)
            g = t - p  # d val / d z
            return val, np.array([g @ f, g.sum()])

        prior = np.log((n_neg + 1) / (n_pos + 1))
        res = minimize(nll, np.array([0.0, prior]), jac=True, method="L-BFGS-B")
        self.A_, self.B_ = res.x
        return self

    def predict(self, f) -> np.ndarray:
        return expit(-(self.A_ * np.asarray(f, float) + self.B_))


def _folds(n, k, seed):
    return np.random.default_rng(seed).permutation(n) % k


def crossfit_designs(genres: pd.DataFrame, train: pd.DataFrame, n_folds: int, seed: int):
    """One (hold, X_fit, X_hold) per calibration fold.

    The design is refitted on the fitting part alone, so no rating in the held-out part reaches
    the features or the standardisation that the fold's model is trained on; the held-out rows are
    then transformed as test pairs are at prediction time.
    """
    fold = _folds(len(train), n_folds, seed + 1)
    users, items = train["user"].to_numpy(), train["item"].to_numpy()
    out = []
    for f in range(n_folds):
        hold = fold == f
        d = Design(genres, seed=seed)
        X_fit = d.fit_transform(train[~hold].reset_index(drop=True))
        out.append((hold, X_fit, d.transform(users[hold], items[hold])))
    return out


class FrankHallSVM:
    def __init__(self, genres: pd.DataFrame, C: float = 0.1, n_folds: int = 5, seed: int = 0):
        self.genres, self.C, self.n_folds, self.seed = genres, C, n_folds, seed

    def _svm(self):
        # primal solver: about 50 times faster than the dual here (many rows, few columns)
        return LinearSVC(C=self.C, loss="squared_hinge", dual=False, max_iter=10_000, tol=1e-6)

    def fit(self, train: pd.DataFrame) -> FrankHallSVM:
        self.levels_ = np.sort(train["rating"].unique()).astype(float)
        self.design_ = Design(self.genres, seed=self.seed)
        X = self.design_.fit_transform(train)
        r = train["rating"].to_numpy(float)
        inner = crossfit_designs(self.genres, train, self.n_folds, self.seed)
        self.svms_, self.platt_ = [], []
        for t in self.levels_[:-1]:
            y = (r > t).astype(int)
            oof = np.empty(len(y))
            for hold, X_fit, X_hold in inner:
                oof[hold] = self._svm().fit(X_fit, y[~hold]).decision_function(X_hold)
            platt = Platt().fit(oof, y)
            self.platt_.append(platt)
            self.svms_.append(self._svm().fit(X, y))
        return self

    def exceedance(self, users, items) -> np.ndarray:
        """Calibrated P(r > v_t) before rearrangement (may cross)."""
        X = self.design_.transform(users, items)
        cols = [
            p.predict(s.decision_function(X)) for s, p in zip(self.svms_, self.platt_, strict=True)
        ]
        return np.column_stack(cols)

    def predict_dist(self, users, items):
        return self.levels_, exceedance_to_dist(rearrange(self.exceedance(users, items)))

    def predict(self, users, items) -> np.ndarray:
        levels, P = self.predict_dist(users, items)
        return P @ levels


def svor_objective(params, X, y, n_levels, C):
    """0.5|w|^2 + C * sum_i sum_t max(0, 1 - s_it (w.x_i - b_t))^2, s_it = +1 if y_i > t else -1.

    y holds category indices 0..K-1; thresholds t = 0..K-2. Returns value and gradient.
    """
    d = X.shape[1]
    w, b = params[:d], params[d:]
    f = X @ w
    S = np.where(y[:, None] > np.arange(n_levels - 1)[None, :], 1.0, -1.0)
    m = 1.0 - S * (f[:, None] - b[None, :])
    h = np.maximum(m, 0.0)
    value = 0.5 * w @ w + C * np.sum(h**2)
    g = -2.0 * C * h * S  # d/d(f - b_t) of C h^2
    grad_w = w + X.T @ g.sum(axis=1)
    grad_b = -g.sum(axis=0)
    return value, np.r_[grad_w, grad_b]


class SVOR:
    def __init__(self, genres: pd.DataFrame, C: float = 0.01, n_folds: int = 5, seed: int = 0):
        self.genres, self.C, self.n_folds, self.seed = genres, C, n_folds, seed

    def _fit_score(self, X, y, K):
        x0 = np.r_[np.zeros(X.shape[1]), np.linspace(-1, 1, K - 1)]
        res = minimize(
            svor_objective, x0, args=(X, y, K, self.C), jac=True, method="L-BFGS-B",
            options={"maxiter": 5000, "gtol": 1e-6},
        )  # fmt: skip
        if not res.success:
            raise RuntimeError(f"SVOR did not converge: {res.message}")
        return res.x[: X.shape[1]], res.x[X.shape[1] :]

    def fit(self, train: pd.DataFrame) -> SVOR:
        self.levels_ = np.sort(train["rating"].unique()).astype(float)
        K = len(self.levels_)
        y = np.searchsorted(self.levels_, train["rating"].to_numpy(float))
        self.design_ = Design(self.genres, seed=self.seed)
        X = self.design_.fit_transform(train)
        oof = np.empty(len(y))
        for hold, X_fit, X_hold in crossfit_designs(self.genres, train, self.n_folds, self.seed):
            w, _ = self._fit_score(X_fit, y[~hold], K)
            oof[hold] = X_hold @ w
        self.s_mean_, self.s_sd_ = oof.mean(), oof.std() or 1.0
        z = ((oof - self.s_mean_) / self.s_sd_)[:, None]
        cum = np.cumsum(np.bincount(y, minlength=K))[:-1] / len(y)
        theta0 = np.log(cum / (1 - cum))
        x0 = np.r_[0.0, theta0[0], np.log(np.maximum(np.diff(theta0), 1e-6))]
        res = minimize(nll_and_grad, x0, args=(z, y, K, 0.0), jac=True, method="L-BFGS-B")
        self.beta_ = res.x[0]
        self.theta_ = np.cumsum(np.r_[res.x[1], np.exp(res.x[2:])])
        self.w_, self.b_ = self._fit_score(X, y, K)
        return self

    def score(self, users, items) -> np.ndarray:
        return self.design_.transform(users, items) @ self.w_

    def predict_dist(self, users, items):
        z = (self.score(users, items) - self.s_mean_) / self.s_sd_
        cdf = expit(self.theta_[None, :] - (self.beta_ * z)[:, None])
        cdf = np.c_[np.zeros(len(z)), cdf, np.ones(len(z))]
        return self.levels_, np.diff(cdf, axis=1)

    def predict(self, users, items) -> np.ndarray:
        levels, P = self.predict_dist(users, items)
        return P @ levels
