import numpy as np
import pytest

from rasvm.rankers import all_rankers, lexicographic, score
from rasvm.risk import lower_cvar, mean

LEVELS = np.arange(1.0, 6.0)


def test_scores_by_hand():
    P = np.array([[0.1, 0.2, 0.3, 0.25, 0.15], [0.0, 0.0, 0.5, 0.5, 0.0]])
    assert score("mean", LEVELS, P) == pytest.approx([3.15, 3.5])
    assert list(score("cvar", LEVELS, P, 0.25)) == [1, 2]  # CVaR 1.6 < 3.0
    assert score("penalty", LEVELS, P, 2.0) == pytest.approx([3.15 - 0.6, 3.5])
    assert score("dislike", LEVELS, P) == pytest.approx([-0.3, 0.0])


def test_lexicographic_never_reverses_the_primary_order():
    # the audit's counterexample: CVaR + 1e-6 E[r] ranks B above A although A has the higher CVaR
    c, m = np.array([2.0, 1.9999998]), np.array([2.0, 3.5])
    assert (c + 1e-6 * m)[1] > (c + 1e-6 * m)[0]
    assert list(lexicographic(c, m)) == [2, 1]
    assert list(lexicographic([1.0, 1.0, 0.5], [3.0, 2.0, 9.0])) == [3, 2, 1]
    assert list(lexicographic([1.0, 1.0], [2.0, 2.0])) == [1, 1]


def test_cvar_tie_break_keeps_cvar_order():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.full(5, 0.5), size=500)
    c, s = lower_cvar(LEVELS, P, 0.1), score("cvar", LEVELS, P, 0.1)
    i, j = rng.integers(0, 500, (2, 20_000))
    strict = np.round(c[i], 12) > np.round(c[j], 12)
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
    assert names[-1] == "dislike"
    with pytest.raises(ValueError):
        score("other", LEVELS, np.eye(5))
