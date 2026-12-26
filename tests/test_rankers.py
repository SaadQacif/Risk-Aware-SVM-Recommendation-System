import numpy as np
import pytest

from rasvm.rankers import _TIE, all_rankers, score
from rasvm.risk import lower_cvar, mean

LEVELS = np.arange(1.0, 6.0)


def test_scores_by_hand():
    P = np.array([[0.1, 0.2, 0.3, 0.25, 0.15], [0.0, 0.0, 0.5, 0.5, 0.0]])
    assert score("mean", LEVELS, P) == pytest.approx([3.15, 3.5])
    assert score("cvar", LEVELS, P, 0.25) == pytest.approx([1.6 + _TIE * 3.15, 3.0 + _TIE * 3.5])
    assert score("penalty", LEVELS, P, 2.0) == pytest.approx([3.15 - 0.6, 3.5])


def test_cvar_tie_break_keeps_cvar_order():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.full(5, 0.5), size=500)
    c, s = lower_cvar(LEVELS, P, 0.1), score("cvar", LEVELS, P, 0.1)
    i, j = rng.integers(0, 500, (2, 20_000))
    strict = c[i] > c[j] + 1e-5  # tie-break is below 5e-6
    assert np.all(s[i][strict] > s[j][strict])
    tied = c[i] == c[j]
    assert np.all(
        (s[i][tied] > s[j][tied]) == (mean(LEVELS, P)[i][tied] > mean(LEVELS, P)[j][tied])
    )


def test_cvar_one_ranks_like_the_mean():
    P = np.random.default_rng(1).dirichlet(np.ones(5), size=300)
    assert np.array_equal(np.argsort(score("cvar", LEVELS, P, 1.0)), np.argsort(mean(LEVELS, P)))


def test_ranker_list_and_errors():
    names = [n for n, _ in all_rankers()]
    assert names[0] == "mean" and names.count("cvar") == 5 and names.count("penalty") == 4
    with pytest.raises(ValueError):
        score("other", LEVELS, np.eye(5))
