import os
from pathlib import Path

import numpy as np
import pytest

from rasvm.data.jester import DENSE_JOKES, Jester1, dense_block_split, parse_sheet, split_users


def sheet(rows):
    """Build a raw sheet from rows given as {joke: rating}."""
    raw = np.full((len(rows), 101), 99.0)
    for k, row in enumerate(rows):
        for j, v in row.items():
            raw[k, j] = v
        raw[k, 0] = len(row)
    return raw


def test_parse_sheet_ok():
    R = parse_sheet(sheet([{1: 3.5, 100: -10.0}, {5: 10.0}]))
    assert R.shape == (2, 100)
    assert R[0, 0] == 3.5 and R[0, 99] == -10.0 and np.isnan(R[0, 1])
    assert np.isfinite(R).sum() == 3


def test_parse_sheet_checks():
    with pytest.raises(ValueError, match="columns"):
        parse_sheet(np.zeros((2, 50)))
    raw = sheet([{1: 3.0}])
    raw[0, 2] = 11.0
    raw[0, 0] = 2
    with pytest.raises(ValueError, match="outside"):
        parse_sheet(raw)
    raw = sheet([{1: 3.0}])
    raw[0, 0] = 5
    with pytest.raises(ValueError, match="count column"):
        parse_sheet(raw)


def test_split_users_properties():
    tr, te = split_users(1000, 0.2, seed=7)
    assert len(te) == 200 and len(tr) == 800
    assert np.intersect1d(tr, te).size == 0
    assert np.array_equal(np.sort(np.r_[tr, te]), np.arange(1000))
    tr2, te2 = split_users(1000, 0.2, seed=7)
    assert np.array_equal(te, te2)
    assert not np.array_equal(te, split_users(1000, 0.2, seed=8)[1])
    with pytest.raises(ValueError):
        split_users(10, 1.0, 0)


def test_dense_block_split_never_leaks_targets():
    rng = np.random.default_rng(0)
    R = rng.uniform(-10, 10, (300, 100)).astype(np.float32)
    R[rng.random(R.shape) < 0.3] = np.nan
    s = dense_block_split(R, 0.2, seed=1)
    dense = np.array(DENSE_JOKES) - 1
    assert np.array_equal(s.targets, R[s.test_users][:, dense], equal_nan=True)
    assert np.isnan(s.history[:, dense]).all()
    other = np.setdiff1d(np.arange(100), dense)
    assert np.array_equal(s.history[:, other], R[s.test_users][:, other], equal_nan=True)
    assert np.array_equal(s.train, R[s.train_users], equal_nan=True)
    assert np.intersect1d(s.train_users, s.test_users).size == 0
    # every target value appears nowhere in the inputs at its (user, joke) position
    s.targets[:] = 123.0
    assert not np.any(s.train == 123.0) and not np.any(s.history == 123.0)


# --- facts about the installed copy --------------------------------------------------------------

ROOT = os.environ.get("RASVM_DATA", "data")
needs_data = pytest.mark.skipif(
    not (Path(ROOT) / "jester-1").is_dir(), reason="jester-1 not installed"
)


@pytest.fixture(scope="module")
def R():
    return Jester1(ROOT).matrix()


@needs_data
def test_documented_counts(R):
    assert R.shape == (73_421, 100)
    assert int(np.isfinite(R).sum()) == 4_136_360
    assert np.nanmin(R) >= -10 and np.nanmax(R) <= 10


@needs_data
def test_dense_block_is_nearly_complete(R):
    dense = np.array(DENSE_JOKES) - 1
    assert np.isfinite(R[:, dense]).mean(axis=0).min() > 0.999
    assert np.isfinite(R[:, dense]).all(axis=1).mean() > 0.998


@needs_data
def test_cache_is_reused_and_matches(R):
    again = Jester1(ROOT).matrix()
    assert np.array_equal(R, again, equal_nan=True)
