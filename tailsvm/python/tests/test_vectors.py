"""The shared vectors that the Rust and Julia tests also check (a copy of tailsvm/testdata)."""

import json
from pathlib import Path

import numpy as np

from tailsvm import ConformalRiskControl, lower_cvar, lower_cvar_variational, wasserstein1
from tailsvm.rankers import lexicographic

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "vectors.json").read_text())
SHARED = HERE.parents[1] / "testdata" / "vectors.json"


def test_copy_matches_the_shared_vectors():
    """In the repository the Python copy must equal the file the Rust and Julia vectors come from.
    In an unpacked source archive the shared file is absent and there is nothing to compare."""
    if SHARED.exists():
        assert json.loads(SHARED.read_text()) == DATA


def test_cvar_and_wasserstein():
    for c in DATA["cvar"]:
        for f in (lower_cvar, lower_cvar_variational):
            assert np.isclose(f(c["levels"], c["probs"], c["alpha"])[0], c["value"], atol=1e-9)
    for c in DATA["wasserstein1"]:
        assert np.isclose(wasserstein1(c["levels"], c["p"], c["q"])[0], c["value"], atol=1e-9)


def test_conformal_and_lexicographic():
    for c in DATA["conformal"]:
        p, y = np.array(c["p_bad"]), np.array(c["y_bad"])
        assert ConformalRiskControl(c["epsilon"]).fit(p, y).lambda_ == c["lambda"]
    for c in DATA["lexicographic"]:
        assert lexicographic(c["primary"], c["secondary"]).tolist() == c["rank"]
