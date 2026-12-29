# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Latency distributions, throughput and peak memory of the Python package.

Every workload is run W times to warm up, then timed in R samples. A sample times a block of
calls sized so that the block takes about a millisecond, and its time is divided by the block
size, so very short calls are not dominated by the timer. The report gives the median, the 95th
and 99th percentiles and the minimum of the per-call times, the number of samples, and the peak
memory that tracemalloc sees during one further call (memory allocated by NumPy and the
interpreter, beyond the inputs), and a distribution-free 95% interval for the median from the
order statistics of the samples. Inputs are made from fixed seeds before timing.

Kernel workloads time one library function on prepared arrays; end-to-end workloads time a
fit or a fit followed by a prediction, input validation and model selection included.

Usage: python scripts/bench.py [--quick] [--json results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
import tracemalloc
from importlib import metadata

import numpy as np

import tailsvm
from tailsvm import (
    ConformalRiskControl,
    OrdinalSVM,
    ThresholdSVM,
    cvar_rank,
    lexicographic,
    lower_cvar,
    mean,
    rank,
)
from tailsvm.risk import cvar_rounding_bound

LEVELS = np.arange(1.0, 6.0)


def rows(n: int, seed: int = 0) -> np.ndarray:
    w = np.random.default_rng(seed).random((n, 5)) + 1e-3
    return w / w.sum(axis=1, keepdims=True)


def tied_rows(n: int, distinct: int = 50, seed: int = 0) -> np.ndarray:
    """n rows drawn from a few distinct distributions with dyadic probabilities, so that many
    rows have equal CVaRs and the exact comparison runs on most of them."""
    rng = np.random.default_rng(seed)
    base = rng.integers(1, 64, (distinct, 5)).astype(float)
    base /= base.sum(axis=1, keepdims=True)
    return base[rng.integers(0, distinct, n)]


def equal_cvar_rows(n: int, seed: int = 0) -> np.ndarray:
    """n distinct dyadic rows whose exact CVaRs at alpha = 1/4 are all 3/2 and whose lowest
    level has mass 1/8 < alpha: the lowest-level shortcut never applies, every row is in one
    group, and the exact pairs are compared for all of them."""
    rng = np.random.default_rng(seed)
    total = 2**20
    q = np.zeros((n, 5))
    q[:, 0] = total // 8
    q[:, 1] = total // 8 + rng.integers(0, total // 8, n)
    rest = total - q[:, :2].sum(axis=1)
    cut = np.sort(rng.integers(0, rest[:, None] + 1, (n, 2)), axis=1)
    q[:, 2], q[:, 3], q[:, 4] = cut[:, 0], cut[:, 1] - cut[:, 0], rest - cut[:, 1]
    return q / total


def near_cvar_rows(n: int, seed: int = 0) -> np.ndarray:
    """The rows of equal_cvar_rows perturbed in the last bits, so that their exact CVaRs differ
    by far less than twice the rounding bound and the computed values cannot order them."""
    P = equal_cvar_rows(n, seed) * (
        1 + np.random.default_rng(seed + 1).uniform(-1, 1, (n, 1)) * 1e-15
    )
    return P / P.sum(axis=1, keepdims=True)


def wide_rows(n: int, K: int, seed: int = 0) -> np.ndarray:
    w = np.random.default_rng(seed).random((n, K)) + 1e-3
    return w / w.sum(axis=1, keepdims=True)


EXTREME_LEVELS = np.array([-1e300, -1e-300, 0.0, 1e-300, 1e300]) / 4


def exact_share(P: np.ndarray, alpha: float, levels: np.ndarray = LEVELS) -> float:
    """The share of rows whose exact key the CVaR ranker computes: the rows of a group of two or
    more computed CVaRs within twice the rounding bound of a neighbour, except where every row
    of the group passes the lowest-level test and its computed mean is more than twice the
    bound of the mean away from its neighbours."""
    from tailsvm.rankers import _bottom_tests
    from tailsvm.risk import _check

    c = lower_cvar(levels, P, alpha)
    order = np.argsort(c, kind="stable")
    cs = c[order]
    starts = np.flatnonzero(np.r_[True, np.diff(cs) > 2 * cvar_rounding_bound(levels, alpha)])
    ends = np.r_[starts[1:], len(c)]
    _, Pn = _check(levels, P)
    T, gap = _bottom_tests(levels, alpha)
    exact = 0
    for a, b in zip(starts, ends, strict=True):
        if b - a < 2:
            continue
        idx = order[a:b]
        if np.all(Pn[idx, 0] >= T):
            m = np.sort(mean(levels, P[idx]))
            close = np.diff(m) <= gap
            exact += int(np.count_nonzero(np.r_[close, False] | np.r_[False, close]))
        else:
            exact += b - a
    return float(exact / len(c))


def ordinal_data(n: int, d: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    z = X @ rng.standard_normal(d) + rng.logistic(size=n)
    y = np.digitize(z, np.quantile(z, [0.2, 0.4, 0.6, 0.8])) + 1
    return X, y


def environment() -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    deps = {}
    for name in ("numpy", "scipy", "scikit-learn", "cvxpy", "threadpoolctl"):
        try:
            deps[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    blas = []
    try:
        from threadpoolctl import threadpool_info

        blas = [{k: i.get(k) for k in ("internal_api", "version", "num_threads")} for i in
                threadpool_info()]  # fmt: skip
    except ImportError:
        pass
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "tailsvm": tailsvm.__version__,
        "dependencies": deps,
        "blas": blas,
    }


def measure(f, warmup: int, samples: int, target: float = 1e-3) -> dict:
    for _ in range(warmup):
        f()
    t = time.perf_counter()
    f()
    once = max(time.perf_counter() - t, 1e-9)
    block = max(1, int(target / once))
    times = []
    for _ in range(samples):
        t = time.perf_counter()
        for _ in range(block):
            f()
        times.append((time.perf_counter() - t) / block)
    times.sort()
    q = statistics.quantiles(times, n=100, method="inclusive")
    # distribution-free 95% interval for the median from order statistics (normal
    # approximation to the binomial), valid for independent samples
    k = max(0, int(samples / 2 - 1.96 * math.sqrt(samples) / 2))
    tracemalloc.start()
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {
        "median_s": statistics.median(times),
        "median_ci95_s": [times[k], times[samples - 1 - k]],
        "p95_s": q[94],
        "p99_s": q[98],
        "min_s": times[0],
        "samples": samples,
        "calls_per_sample": block,
        "peak_bytes": peak,
    }


def workloads(quick: bool):
    one = rows(1)
    yield "kernel", "lower_cvar, 1 distribution", 1, lambda: lower_cvar(LEVELS, one, 0.2)
    for n in (1_000, 100_000) if quick else (1_000, 100_000, 1_000_000):
        P = rows(n)
        name = f"lower_cvar, {n:,} distributions"
        yield "kernel", name, n, lambda P=P: lower_cvar(LEVELS, P, 0.2)
    P = rows(10_000)
    i, j = np.indices(P.shape)
    Y = ((i * 7 + j * 3) % 4 == 0).astype(float)
    yield "kernel", "conformal fit, 10,000 users, 50,000 candidates", 10_000, \
        lambda: ConformalRiskControl(0.1).fit(P, Y)  # fmt: skip
    D = rows(100_000, seed=1)
    yield "kernel", "rank by CVaR then mean, 100,000 items", 100_000, \
        lambda: rank(LEVELS, D, 100_000, by="cvar", alpha=0.2)  # fmt: skip
    for n in (2_000, 20_000) if quick else (2_000, 20_000, 200_000):
        T = tied_rows(n)
        yield "kernel", f"exact CVaR rank, {n:,} rows of 50 distinct distributions", n, \
            lambda T=T: cvar_rank(LEVELS, T, 0.2)  # fmt: skip
    for n in (1_000, 10_000) if quick else (1_000, 10_000, 100_000):
        A = equal_cvar_rows(n)
        name = f"exact CVaR rank, {n:,} distinct rows with equal CVaRs above the lowest level"
        yield "kernel", name, n, lambda A=A: cvar_rank(LEVELS, A, 0.25)
    N = near_cvar_rows(10_000)
    yield "kernel", "exact CVaR rank, 10,000 rows whose CVaRs differ in the last bits", 10_000, \
        lambda: cvar_rank(LEVELS, N, 0.25)  # fmt: skip
    for K in (5, 50, 500):
        Lk, Wk = np.arange(1.0, K + 1.0), wide_rows(10_000, K, seed=6)
        yield "kernel", f"lower_cvar, 10,000 distributions over {K} levels", 10_000, \
            lambda Lk=Lk, Wk=Wk: lower_cvar(Lk, Wk, 0.2)  # fmt: skip
        yield "kernel", f"exact CVaR rank, 10,000 rows over {K} levels", 10_000, \
            lambda Lk=Lk, Wk=Wk: cvar_rank(Lk, Wk, 0.2)  # fmt: skip
    X5 = rows(10_000, seed=7)
    yield "kernel", "exact CVaR rank, 10,000 rows on levels from -2.5e299 to 2.5e299", 10_000, \
        lambda: cvar_rank(EXTREME_LEVELS, X5, 0.2)  # fmt: skip
    one = rows(1)
    yield "kernel", "correctly rounded CVaR, 1 distribution", 1, \
        lambda: lower_cvar(LEVELS, one, 0.2, exact=True)  # fmt: skip
    E = rows(1_000, seed=2)
    yield "kernel", "correctly rounded CVaR, 1,000 distributions", 1_000, \
        lambda: lower_cvar(LEVELS, E, 0.2, exact=True)  # fmt: skip
    keys = np.random.default_rng(3).normal(size=100_000)
    second = np.random.default_rng(4).normal(size=100_000)
    yield "kernel", "lexicographic rank, 100,000 keys", 100_000, \
        lambda: lexicographic(keys, second)  # fmt: skip
    yield "kernel", "lexicographic rank on a grid of 0.01, 100,000 keys", 100_000, \
        lambda: lexicographic(keys, second, tol=0.01)  # fmt: skip
    for users in (1_000, 100_000) if quick else (1_000, 100_000, 1_000_000):
        Pc = rows(users, seed=5)
        i, j = np.indices(Pc.shape)
        Yc = ((i * 7 + j * 3) % 4 == 0).astype(float)
        yield "kernel", f"conformal fit, {users:,} users, {5 * users:,} candidates", users, \
            lambda Pc=Pc, Yc=Yc: ConformalRiskControl(0.1).fit(Pc, Yc)  # fmt: skip
    X, y = ordinal_data(2_000)
    yield "end to end", "ThresholdSVM fit, 2,000 x 20, 5 folds", 2_000, \
        lambda: ThresholdSVM(C=1.0).fit(X, y)  # fmt: skip
    yield "end to end", "OrdinalSVM fit, 2,000 x 20, 5 folds", 2_000, \
        lambda: OrdinalSVM(C=0.01).fit(X, y)  # fmt: skip
    m = ThresholdSVM(C=1.0).fit(X, y)
    yield "end to end", "ThresholdSVM predict_cvar, 2,000 rows", 2_000, \
        lambda: m.predict_cvar(X, alpha=0.2)  # fmt: skip
    try:
        from tailsvm.cvar_svm import CVaRSVM
    except ImportError:
        return
    Xb, yb = X[:500], np.where(y[:500] >= 3, 1, -1)
    yield "end to end", "CVaRSVM fit, 500 x 20", 500, lambda: CVaRSVM(alpha=0.2).fit(Xb, yb)
    c = CVaRSVM(alpha=0.2).fit(Xb, yb)
    for m in (50, 100, 200) if not quick else (100,):
        Xc, yc = Xb[:m], yb[:m]
        cm = CVaRSVM(alpha=0.2).fit(Xc, yc)
        yield "end to end", f"CVaRSVM certify, {m} x 20, exact rationals", m, \
            lambda cm=cm, Xc=Xc, yc=yc: cm.certify(Xc, yc)  # fmt: skip
    del c


def fmt(s: float) -> str:
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if s >= scale:
            return f"{s / scale:.3g} {unit}"
    return f"{s * 1e9:.3g} ns"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer samples and no 1e6 batch")
    ap.add_argument("--json", help="write the results to this file")
    a = ap.parse_args()
    warmup, samples = (3, 30) if a.quick else (10, 200)
    env = environment()
    results = []
    print("| kind | workload | median (95% interval) | p95 | p99 | peak memory |")
    print("| --- | --- | --- | --- | --- | --- |")
    for kind, name, size, f in workloads(a.quick):
        slow = size >= 10**5 and "rank" in name or size >= 10**6 or "fit" in name or \
            "certify" in name or "correctly rounded CVaR, 1,000" in name  # fmt: skip
        r = {"kind": kind, "workload": name, "size": size,
             **measure(f, warmup, max(samples // 10 if slow else samples, 20))}  # fmt: skip
        results.append(r)
        lo, hi = r["median_ci95_s"]
        median = f"{fmt(r['median_s'])} ({fmt(lo)} to {fmt(hi)})"
        print(f"| {kind} | {name} | {median} | {fmt(r['p95_s'])} | {fmt(r['p99_s'])} | "
              f"{r['peak_bytes'] / 1e6:.2f} MB |", flush=True)  # fmt: skip
    shares = {f"{n} tied rows": exact_share(tied_rows(n), 0.2) for n in (2_000, 20_000)}
    shares["100000 random rows"] = exact_share(rows(100_000, seed=1), 0.2)
    shares["10000 distinct rows with equal CVaRs"] = exact_share(equal_cvar_rows(10_000), 0.25)
    shares["10000 rows whose CVaRs differ in the last bits"] = exact_share(
        near_cvar_rows(10_000), 0.25
    )
    for K in (5, 50, 500):
        shares[f"10000 rows over {K} levels"] = exact_share(wide_rows(10_000, K, seed=6), 0.2,
                                                            np.arange(1.0, K + 1.0))  # fmt: skip
    shares["10000 rows on extreme levels"] = exact_share(rows(10_000, seed=7), 0.2, EXTREME_LEVELS)
    print(f"share of rows whose exact key the CVaR ranker computes: {shares}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"environment": env, "warmup": warmup, "results": results,
                       "exact_share": shares}, f, indent=1)  # fmt: skip
            f.write("\n")


if __name__ == "__main__":
    main()
