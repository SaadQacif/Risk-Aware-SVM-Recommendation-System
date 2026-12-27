import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from sklearn.svm import SVC, NuSVC  # noqa: E402

from tailsvm.cvar_svm import CVaRSVM, upper_cvar  # noqa: E402


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = np.where(X @ np.array([1.0, -0.5, 0.3]) + 0.4 * rng.normal(size=n) > 0, 1, -1)
    return X, y


def test_upper_cvar_matches_its_definition():
    v = np.array([0.0, 1.0, 2.0, 3.0])
    assert upper_cvar(v, 0.5) == pytest.approx(2.5)
    assert upper_cvar(v, 1.0) == pytest.approx(1.5)
    assert upper_cvar(v, 0.375) == pytest.approx((3 + 0.5 * 2) / 1.5)


def test_alpha_one_is_the_ordinary_svm():
    X, y = data()
    C = 5.0
    ours = CVaRSVM(alpha=1.0, C=C).fit(X, y)
    ref = SVC(kernel="linear", C=C / len(y), tol=1e-8).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_[0], atol=2e-3)
    assert ours.intercept_ == pytest.approx(ref.intercept_[0], abs=5e-3)


def test_solution_is_optimal_and_reports_its_cvar():
    X, y = data(seed=1)
    for alpha in (0.05, 0.2):
        m = CVaRSVM(alpha=alpha, C=10.0).fit(X, y)
        obj = 0.5 * m.coef_ @ m.coef_ + 10.0 * m.cvar_
        assert obj == pytest.approx(m.objective_, rel=1e-4)
        assert m.var_ >= -1e-6  # the optimal threshold is non-negative for alpha < 1
        other = CVaRSVM(alpha=1.0, C=10.0).fit(X, y)  # any other (w, b) is no better
        other_obj = 0.5 * other.coef_ @ other.coef_ + 10.0 * upper_cvar(
            other.hinge_losses(X, y), alpha
        )
        assert m.objective_ <= other_obj + 1e-6


def test_tail_losses_shrink_as_alpha_falls():
    X, y = data(seed=2)
    worst = [CVaRSVM(alpha=a, C=10.0).fit(X, y) for a in (1.0, 0.1)]
    tail = [upper_cvar(mdl.hinge_losses(X, y), 0.1) for mdl in worst]
    assert tail[1] <= tail[0] + 1e-6


def test_the_three_regimes():
    """c in (0, 1): the nu-SVM with nu = alpha, rescaled. c = 0: the soft-margin SVM with
    penalty C/(alpha n). Small alpha on noisy data: w = 0."""
    X, y = data(seed=0)
    n = len(y)
    mid = CVaRSVM(alpha=0.3, C=1.0).fit(X, y)
    assert 0 < mid.var_ < 1
    nu = NuSVC(nu=0.3, kernel="linear", tol=1e-10).fit(X, y)
    scale = np.linalg.norm(mid.coef_) / np.linalg.norm(nu.coef_[0])
    assert np.allclose(mid.coef_, scale * nu.coef_[0], atol=1e-4)
    assert mid.intercept_ == pytest.approx(scale * nu.intercept_[0], abs=1e-3)

    capped = CVaRSVM(alpha=0.6, C=10.0).fit(X, y)
    assert abs(capped.var_) < 1e-6
    ref = SVC(kernel="linear", C=10.0 / (0.6 * n), tol=1e-10).fit(X, y)
    assert np.allclose(capped.coef_, ref.coef_[0], atol=2e-3)

    flat = CVaRSVM(alpha=0.1, C=10.0).fit(X, y)
    assert np.linalg.norm(flat.coef_) < 1e-4
