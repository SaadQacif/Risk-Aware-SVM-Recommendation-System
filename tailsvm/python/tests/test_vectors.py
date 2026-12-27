"""The shared vectors that the Rust and Julia tests also check (tailsvm/testdata)."""

import json
from pathlib import Path

import numpy as np

from tailsvm import ConformalRiskControl, lower_cvar, lower_cvar_variational, wasserstein1
from tailsvm.rankers import lexicographic

DATA = json.loads((Path(__file__).resolve().parents[2] / "testdata" / "vectors.json").read_text())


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
