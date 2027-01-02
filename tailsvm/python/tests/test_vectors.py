# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""The shared vectors that the Rust and Julia tests also check (a copy of tailsvm/testdata)."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from tailsvm import (
    ConformalRiskControl,
    lower_cvar,
    lower_cvar_exact,
    lower_cvar_variational,
    wasserstein1,
)
from tailsvm.rankers import cvar_rank, lexicographic

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "vectors.json").read_text())
SHARED = HERE.parents[1] / "testdata" / "vectors.json"


def floats(keys):
    """Keys as floats: the vectors write infinite values as the strings "inf" and "-inf",
    which JSON has no number for, and the library refuses strings."""
    return [float(k) for k in keys]


def test_copy_matches_the_shared_vectors():
    """In the repository the Python copy must equal the file the Rust and Julia vectors come from.
    In an unpacked source archive the shared file is absent and there is nothing to compare."""
    if SHARED.exists():
        assert json.loads(SHARED.read_text()) == DATA


def test_cvar_and_wasserstein():
    for c in DATA["cvar"]:
        exact = Fraction(c["exact"])
        for f, slack in ((lower_cvar, 1), (lower_cvar_variational, 2)):
            got = f(c["levels"], c["probs"], c["alpha"])[0]
            if c["kind"] == "float":  # within the proven rounding bound of the exact value
                assert abs(Fraction(float(got)) - exact) <= slack * Fraction(c["bound"])
            else:  # a float copy of a rational distribution
                assert abs(got - c["value"]) <= 1e-9
    for c in DATA["wasserstein1"]:
        assert np.isclose(wasserstein1(c["levels"], c["p"], c["q"])[0], c["value"], atol=1e-9)


def test_python_gives_the_bits_recorded_in_the_vectors():
    """The Rust and Julia tests require these bits; a change in NumPy's summation order or in
    the kernel would change them and fail here first."""
    for c in DATA["cvar"]:
        got = lower_cvar(c["levels"], c["probs"], c["alpha"])[0]
        var = lower_cvar_variational(c["levels"], c["probs"], c["alpha"])[0]
        assert float(got).hex() == float(c["python"]).hex(), c
        assert float(var).hex() == float(c["python_variational"]).hex(), c


def test_exact_reference_reproduces_every_cvar_value():
    for c in DATA["cvar"]:
        levels = [Fraction(x) for x in c.get("levels_exact", c["levels"])]
        probs = [Fraction(x) for x in c["probs_exact"]]
        assert lower_cvar_exact(levels, probs, Fraction(c["alpha_exact"])) == Fraction(c["exact"])


def test_conformal_and_lexicographic():
    for c in DATA["conformal"]:
        p, y = np.array(c["p_bad"]), np.array(c["y_bad"])
        crc = ConformalRiskControl(c["epsilon"]).fit(p, y)
        assert (crc.lambda_, crc.feasible_) == (c["lambda"], c["feasible"])
        if c.get("float_boundary"):
            assert crc.exact_fallback_
    for c in DATA["lexicographic"]:
        assert lexicographic(floats(c["primary"]), floats(c["secondary"])).tolist() == c["rank"]
    for c in DATA["lexicographic_tol"]:
        ranks = lexicographic(floats(c["primary"]), floats(c["secondary"]), tol=float(c["tol"]))
        assert ranks.tolist() == c["rank"], c


def test_cvar_ranks_are_the_ranks_of_the_exact_pairs():
    for c in DATA["cvar_rank"]:
        assert cvar_rank(c["levels"], c["rows"], c["alpha"]).tolist() == c["rank"]


def test_the_exact_cvar_option_gives_the_correctly_rounded_values():
    for c in DATA["cvar"]:
        got = lower_cvar(c["levels"], c["probs"], c["alpha"], exact=True)[0]
        assert got == c["rounded"], c


def test_risk_floor_vectors():
    from tailsvm.conformal import risk_floor

    for c in DATA["risk_floor"]:
        assert risk_floor(c["r0"], c["n"], c["epsilon"]) == c["value"], c
        assert risk_floor(c["r0"], np.uint64(c["n"]), c["epsilon"]) == c["value"], c
        assert risk_floor(c["r0"], c["n"], c["epsilon"], certified=True) == c["certified"], c
