# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Order-of-magnitude performance gates. The bounds are about fifty times the times measured in
BENCHMARKS.md, so they hold on slow shared machines and fail only when a change makes a hot
path asymptotically or structurally slower, such as a Python loop over users."""

import time

import numpy as np

from tailsvm import ConformalRiskControl, lower_cvar


def best_of(f, repeat=5):
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def test_cvar_of_a_hundred_thousand_distributions():
    w = np.random.default_rng(0).random((100_000, 5)) + 1e-3
    P = w / w.sum(axis=1, keepdims=True)
    assert best_of(lambda: lower_cvar(np.arange(1.0, 6.0), P, 0.2)) < 0.8


def test_conformal_threshold_for_fifty_thousand_candidates():
    rng = np.random.default_rng(1)
    p = rng.random((10_000, 5))
    y = (rng.random((10_000, 5)) < 0.3).astype(float)
    assert best_of(lambda: ConformalRiskControl(0.1).fit(p, y)) < 0.05
