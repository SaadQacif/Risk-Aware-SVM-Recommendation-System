import numpy as np

from rasvm.models.jester_svm import DENSE, DenseBlockSVM, history_features


def toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    taste = rng.normal(size=(n, 1))
    R = np.clip(4 * taste + rng.normal(0, 3, (n, 100)), -10, 10)
    R[rng.random((n, 100)) < 0.5] = np.nan
    R[:, DENSE] = np.clip(4 * taste + rng.normal(0, 3, (n, 10)), -10, 10)
    return R


def test_features_ignore_the_dense_block():
    R = toy(50)
    S = R.copy()
    S[:, DENSE] = 9.0
    assert np.array_equal(history_features(R), history_features(S))
    assert history_features(R).shape == (50, 2 * 90 + 2)


def test_probabilities_are_calibrated_and_informative():
    R = toy()
    tr, te = R[:2000], R[2000:]
    m = DenseBlockSVM(cut=-5.0, C=0.1).fit(tr)
    p = m.predict_proba(te)
    y = te[:, DENSE] <= -5.0
    assert p.shape == (1000, 10) and np.all((p > 0) & (p < 1))
    assert abs(p.mean() - y.mean()) < 0.03
    brier, base = np.mean((p - y) ** 2), np.mean((y.mean() - y) ** 2)
    assert brier < 0.85 * base
