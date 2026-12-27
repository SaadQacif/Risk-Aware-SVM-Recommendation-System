"""Coat loader checks and the preregistered analysis on synthetic data shaped like Coat.

No Coat rating is used here: the synthetic users have a full rating matrix, choose the coats they
rate in proportion to exp(gamma * rating), and are shown 16 random coats among the rest.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from rasvm.data import verify
from rasvm.data.coat import (
    N_ITEMS,
    N_RANDOM,
    N_SELECTED,
    N_USERS,
    Coat,
    holdout_mask,
    item_frame,
    parse_features,
    parse_ratings,
    to_long,
)

ROOT = Path(__file__).resolve().parents[1]


def verify_ok(root) -> bool:
    return not verify(root, "coat")


def _experiment():
    spec = importlib.util.spec_from_file_location("coat_crc", ROOT / "experiments" / "coat_crc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_coat(gamma: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.6, N_USERS)[:, None]
    b = rng.normal(0, 0.8, N_ITEMS)[None, :]
    full = np.clip(np.rint(3 + a + b + rng.normal(0, 0.9, (N_USERS, N_ITEMS))), 1, 5)
    sel, rnd = np.zeros_like(full), np.zeros_like(full)
    for u in range(N_USERS):
        w = np.exp(gamma * full[u])
        chosen = rng.choice(N_ITEMS, N_SELECTED, replace=False, p=w / w.sum())
        sel[u, chosen] = full[u, chosen]
        rest = np.setdiff1d(np.arange(N_ITEMS), chosen)
        shown = rng.choice(rest, N_RANDOM, replace=False)
        rnd[u, shown] = full[u, shown]
    F = (rng.random((N_ITEMS, 6)) < 0.3).astype(float)
    return parse_ratings(sel, N_SELECTED), parse_ratings(rnd, N_RANDOM), item_frame(F)


def test_parse_ratings_checks_the_design():
    sel, rnd, _ = synthetic_coat(1.0)
    assert sel.dtype == np.int8 and (sel > 0).sum() == N_USERS * N_SELECTED
    bad = sel.astype(float)
    bad[0, np.flatnonzero(bad[0] == 0)[0]] = 3
    with pytest.raises(ValueError, match="exactly 24"):
        parse_ratings(bad, N_SELECTED)
    with pytest.raises(ValueError, match="integers"):
        parse_ratings(np.where(rnd > 0, 2.5, 0), N_RANDOM)
    with pytest.raises(ValueError, match="shape"):
        parse_ratings(rnd[:-1], N_RANDOM)
    with pytest.raises(ValueError, match="0 or 1"):
        parse_features(np.full((N_ITEMS, 2), 0.5), N_ITEMS)


def test_holdout_is_fixed_by_the_seed_and_takes_rated_coats_only():
    sel, _, _ = synthetic_coat(1.0)
    H = holdout_mask(sel, 8, 0)
    assert (H.sum(axis=1) == 8).all() and (sel[H] > 0).all()
    assert np.array_equal(H, holdout_mask(sel, 8, 0))
    assert not np.array_equal(H, holdout_mask(sel, 8, 1))
    long = to_long(sel, ~H)
    assert len(long) == N_USERS * 16 and long.user.min() == 1 and long.item.max() <= N_ITEMS


def test_analysis_on_known_probabilities():
    """With the true dislike probabilities, calibration on random coats controls the risk on
    random coats (H4a). When users choose coats by a low dislike probability (selection on
    covariates, not on the rating), calibration on the chosen coats is conservative at a small
    target and exceeds a large one: the sign of the H4b gap is then not fixed."""
    ex = _experiment()
    ex.N_SPLITS, ex.N_BOOT = 100, 300
    rng = np.random.default_rng(3)
    q = rng.beta(1.5, 4, (N_USERS, 300))
    # chosen coats: the user picks coats they are unlikely to dislike
    w = (1 - q) ** 6
    sel_idx = np.array([rng.choice(300, 8, replace=False, p=r / r.sum()) for r in w])
    rnd_idx = np.array([rng.choice(300, 16, replace=False) for _ in range(N_USERS)])
    take = lambda M, idx: np.take_along_axis(M, idx, axis=1)  # noqa: E731
    y = (rng.random((N_USERS, 300)) < q).astype(float)
    res = ex.analyse(take(q, sel_idx), take(y, sel_idx), take(q, rnd_idx), take(y, rnd_idx))
    assert all(h["holds"] for h in res["h4a"])
    lo_eps, hi_eps = res["h4b"][0], res["h4b"][-1]
    assert lo_eps["hi"] < 0 < hi_eps["lo"]  # conservative at 0.05, above the target at 0.15
    assert res["h4b_holds"]
    cal = res["calibration"]
    assert cal["held-out self-selected"]["base_rate"] < cal["random"]["base_rate"]


def test_pipeline_runs_end_to_end_on_synthetic_coat():
    ex = _experiment()
    ex.N_SPLITS, ex.N_BOOT, ex.C_GRID = 50, 100, (0.003, 0.03)
    sel, rnd, items = synthetic_coat(1.5)
    H = holdout_mask(sel, ex.N_HOLD, ex.SEED_HOLD)
    fit = np.where(H, 0, sel)
    C, table = ex.choose_C(fit, items)
    assert C in ex.C_GRID and len(table) == 2
    model = ex.FrankHallSVM(items, C=C).fit(to_long(fit))
    R = rnd > 0
    p_sel, p_rand = ex.p_bad(model, H), ex.p_bad(model, R)
    assert p_sel.shape == (N_USERS, 8) and p_rand.shape == (N_USERS, 16)
    y_sel = ex.rows((sel <= 2) & H, H).astype(float)
    y_rand = ex.rows((rnd <= 2) & R, R).astype(float)
    res = ex.analyse(p_sel, y_sel, p_rand, y_rand)
    u, i = ex.pairs(R)
    levels, P = model.predict_dist(u, i)
    rank = ex.ranking(levels, P.reshape(N_USERS, 16, len(levels)), ex.rows(rnd.astype(float), R))
    lines = ex.report(res, C, table, ex.ranking_table(rank))
    unseen = ex.rows(~(fit > 0) & R, R)
    sens = ex.sensitivity_unseen(p_sel, y_sel, p_rand, y_rand, unseen)
    assert len(sens) == 3 and all(0 <= d["risk"] <= 1 for d in sens)
    full = ex.masked_losses(p_rand, y_rand, np.ones_like(unseen))
    assert np.allclose(full, ex.set_losses(p_rand, y_rand))
    assert any(line.startswith("## H4b") for line in lines)
    assert "h4b_holds" in res and len(res["h4b"]) == 3


DATA = os.environ.get("RASVM_DATA", "data")
needs_coat = pytest.mark.skipif(not verify_ok(DATA), reason="coat not installed")


@needs_coat
def test_release_matches_the_documented_design():
    """290 users, 300 coats, 24 self-selected and 16 random ratings each, 1 to 5, four item
    covariates one-hot over 33 columns. The random coats can coincide with self-selected ones,
    so they were drawn from the whole catalogue."""
    coat = Coat(DATA)
    sel, rnd, items = coat.self_selected(), coat.random(), coat.item_features()
    assert set(np.unique(sel)) == set(np.unique(rnd)) == {0, 1, 2, 3, 4, 5}
    assert items.shape == (N_ITEMS, 33) and (items.sum(axis=1) == 4).all()
    assert ((sel > 0) & (rnd > 0)).any()
