# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tailsvm import datasets


def test_every_source_names_terms_and_a_citation():
    for name, s in datasets.SOURCES.items():
        text = datasets.describe(name)
        assert s.homepage.startswith("https://") and s.terms and "https://" in s.cite
        assert s.homepage in text and all(len(d) == 64 for d in s.files.values())


def test_readers_on_synthetic_files(tmp_path):
    """Files in the documented formats, filled with synthetic numbers (no dataset rows)."""
    rng = np.random.default_rng(0)
    np.savetxt(tmp_path / "u.data", np.c_[rng.integers(1, 9, (5, 3)), np.arange(5)], fmt="%d")
    sub = tmp_path / "coat" / "user_item_features"
    sub.mkdir(parents=True)
    M = np.zeros((4, 6), int)
    M[np.arange(4), [0, 2, 4, 5]] = [1, 5, 3, 2]
    np.savetxt(tmp_path / "coat" / "train.ascii", M, fmt="%d")
    np.savetxt(tmp_path / "coat" / "test.ascii", M[::-1], fmt="%d")
    np.savetxt(sub / "item_features.ascii", np.eye(6, 3, dtype=int), fmt="%d")
    assert datasets.load_movielens100k(tmp_path).shape == (5, 4)
    coat = datasets.load_coat(tmp_path)
    assert coat["self_selected"].shape == (4, 6) and coat["item_features"].shape == (6, 3)
    assert datasets.verify("coat", tmp_path) == {
        "train.ascii": False,
        "test.ascii": False,
        "item_features.ascii": False,
    }
    with pytest.raises(FileNotFoundError):
        datasets.verify("jester-1", tmp_path)
