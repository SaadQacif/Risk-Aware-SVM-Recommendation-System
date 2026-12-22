import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rasvm.data.movielens import FOLDS, GENRES, MovieLens100K
from rasvm.features import RatingStats


def write_ratings(path: Path, rows):
    path.write_text("".join(f"{u}\t{i}\t{r}\t{t}\n" for u, i, r, t in rows))


@pytest.fixture
def toy(tmp_path):
    d = tmp_path / "ml-100k"
    d.mkdir()
    rows = [(1, 1, 5, 100), (1, 2, 3, 101), (2, 1, 4, 102), (2, 3, 1, 103), (3, 2, 2, 104)]
    write_ratings(d / "u.data", rows)
    write_ratings(d / "u1.base", rows[:3])
    write_ratings(d / "u1.test", rows[3:])
    flags = [[0] * 19 for _ in range(3)]
    flags[0][GENRES.index("Drama")] = 1
    flags[0][GENRES.index("Romance")] = 1  # multi-genre film
    flags[1][GENRES.index("Action")] = 1
    flags[2][GENRES.index("unknown")] = 1
    lines = [
        f"{k + 1}|Film {k + 1} (1995)|01-Jan-1995||http://x|" + "|".join(map(str, f))
        for k, f in enumerate(flags)
    ]
    (d / "u.item").write_text("\n".join(lines) + "\n", encoding="latin-1")
    (d / "u.user").write_text("1|24|M|technician|85711\n2|53|F|other|00123\n3|23|M|writer|32067\n")
    return MovieLens100K(tmp_path, verify=False)


def test_ratings_and_fold(toy):
    assert len(toy.ratings()) == 5
    f = toy.fold("u1")
    assert len(f.train) == 3 and len(f.test) == 2
    assert list(f.train.columns) == ["user", "item", "rating", "timestamp"]


def test_unknown_fold(toy):
    with pytest.raises(ValueError, match="official folds"):
        toy.fold("u6")


def test_overlapping_fold_is_rejected(toy):
    write_ratings(toy.folder / "u1.test", [(1, 1, 5, 100)])
    with pytest.raises(ValueError, match="both base and test"):
        toy.fold("u1")


def test_bad_rating_and_duplicate_are_rejected(toy):
    write_ratings(toy.folder / "u.data", [(1, 1, 6, 0)])
    with pytest.raises(ValueError, match="outside"):
        toy.ratings()
    write_ratings(toy.folder / "u.data", [(1, 1, 5, 0), (1, 1, 4, 1)])
    with pytest.raises(ValueError, match="duplicate"):
        toy.ratings()


def test_genres_keep_every_flag(toy):
    ids, G = toy.genre_matrix()
    assert G.shape == (3, 19) and list(ids) == [1, 2, 3]
    assert G[0].sum() == 2  # Drama and Romance, not just the first flag in column order


def test_users_keep_zip_as_text(toy):
    assert toy.users().loc[1, "zip"] == "00123"


# --- facts documented in the ml-100k README, checked on the installed copy ---------------------

ROOT = os.environ.get("RASVM_DATA", "data")
needs_data = pytest.mark.skipif(
    not (Path(ROOT) / "ml-100k").is_dir(), reason="ml-100k not installed"
)
KEY = ["user", "item", "rating", "timestamp"]


def as_set(df):
    return set(map(tuple, df[KEY].to_numpy()))


@pytest.fixture(scope="module")
def ml():
    return MovieLens100K(ROOT)


@needs_data
def test_readme_counts(ml):
    r = ml.ratings()
    assert len(r) == 100_000
    assert r.user.nunique() == 943 and r.item.nunique() == 1682
    assert sorted(r.user.unique()) == list(range(1, 944))
    assert sorted(r.item.unique()) == list(range(1, 1683))
    assert r.groupby("user").size().min() >= 20  # "Each user has rated at least 20 movies"
    assert len(ml.items()) == 1682 and len(ml.users()) == 943


@needs_data
def test_folds_are_complements_and_u_tests_partition_the_data(ml):
    full = as_set(ml.ratings())
    seen_test = set()
    for name in FOLDS:
        f = ml.fold(name)
        train, test = as_set(f.train), as_set(f.test)
        assert train.isdisjoint(test) and train | test == full, name
        if name.startswith("u") and name[1].isdigit():
            assert len(test) == 20_000, name
            assert seen_test.isdisjoint(test), name
            seen_test |= test
    assert seen_test == full  # u1..u5 test sets partition u.data


@needs_data
@pytest.mark.parametrize("name", ["ua", "ub"])
def test_ua_ub_hold_out_ten_per_user(ml, name):
    sizes = ml.fold(name).test.groupby("user").size()
    assert len(sizes) == 943 and (sizes == 10).all()


@needs_data
def test_genres_from_the_file(ml):
    _, G = ml.genre_matrix()
    assert G.shape == (1682, 19)
    assert (G.sum(axis=1) >= 1).all()
    assert int((G.sum(axis=1) > 1).sum()) == 849


@needs_data
def test_fold_features_count_only_training_ratings(ml):
    f = ml.fold("u1")
    st = RatingStats().fit(f.train)
    feats = st.transform(f.test.user.to_numpy(), f.test.item.to_numpy())
    train_counts = f.train.groupby("item").size()
    expected = f.test.item.map(train_counts).fillna(0).to_numpy()
    assert np.array_equal(feats.item_n.to_numpy(), expected)
    assert st.users_.n.sum() == len(f.train) and st.items_.n.sum() == len(f.train)
    # some u1 test items never appear in u1.base: they must be treated as cold
    cold = ~f.test.item.isin(f.train.item)
    assert cold.any()
    assert (feats.item_n[cold.to_numpy()] == 0).all()
    assert np.allclose(feats.item_mean[cold.to_numpy()], st.global_mean_)


def test_data_frame_columns_are_integers(toy):
    assert all(pd.api.types.is_integer_dtype(t) for t in toy.ratings().dtypes)
