import numpy as np
import pytest

from rasvm.conformal import GRID, risk_control, set_losses, set_sizes


def test_losses_by_hand():
    p = np.array([[0.1, 0.6, 0.3]])
    y = np.array([[1, 0, 1]])
    grid = np.array([0.0, 0.5, 0.75, 1.0])
    # l=0: all items with p < 1 -> {0,1,2}, disliked 2 -> 2/3 ; l=.5: p < .5 -> {0,2} -> 2/3
    # l=.75: p < .25 -> {0} -> 1/3 ; l=1: empty -> 0
    assert np.allclose(set_losses(p, y, grid), [[2 / 3, 2 / 3, 1 / 3, 0]])
    assert list(set_sizes(p, 0.5)) == [2]


def test_losses_are_monotone_and_end_at_zero():
    rng = np.random.default_rng(0)
    L = set_losses(rng.random((50, 10)), rng.random((50, 10)) < 0.4)
    assert np.all(np.diff(L, axis=1) <= 1e-12) and np.all(L[:, -1] == 0)


def test_risk_control_formula():
    L = np.array([[0.5, 0.2, 0.0], [0.3, 0.0, 0.0], [0.4, 0.1, 0.0]])
    grid = np.array([0.0, 0.5, 1.0])
    # n = 3: bound(l) = 3/4 * mean + 1/4 -> [0.55, 0.325, 0.25]
    assert risk_control(L, 0.33, grid) == 0.5
    assert risk_control(L, 0.30, grid) == 1.0
    with pytest.raises(ValueError):
        risk_control(L[:, ::-1], 0.3, grid)


def test_guarantee_holds_in_simulation():
    """E[test loss] <= eps for exchangeable users, with a model that is badly miscalibrated."""
    rng = np.random.default_rng(1)
    eps, n, m, reps = 0.1, 200, 10, 600
    risks = []
    for _ in range(reps):
        true_p = rng.beta(2, 3, (n + 1, m))
        y = rng.random((n + 1, m)) < true_p
        p_hat = np.clip(true_p**0.5, 0, 1)  # systematically wrong probabilities
        L = set_losses(p_hat, y)
        lam = risk_control(L[:n], eps)
        risks.append(L[n, np.searchsorted(GRID, lam)])
    risks = np.array(risks)
    assert risks.mean() <= eps + 3 * risks.std() / np.sqrt(reps)


def test_losses_and_set_sizes_agree_and_bounds_are_checked():
    from rasvm.conformal import recommended_dislike_share, set_losses, set_sizes

    p = np.array([[0.3, 0.7, 1.0 - 0.7]])  # 1 - 0.3 and 0.7 meet at a floating-point boundary
    y = np.ones_like(p)
    for lam in (0.3, 0.7, 0.69999999999999996):
        L = set_losses(p, y, np.array([lam]))[0, 0]
        assert L * p.shape[1] == set_sizes(p, lam)[0]
    assert recommended_dislike_share(p, np.array([[1.0, 0.0, 0.0]]), 0.0) == pytest.approx(1 / 3)
    bad = np.c_[np.full((3, 1), 1.5), np.zeros((3, 1))]
    with pytest.raises(ValueError):
        risk_control(bad, 0.1, grid=np.array([0.0, 1.0]))
