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
from tailsvm import ConformalRiskControl, OrdinalSVM, ThresholdSVM, lower_cvar, rank

LEVELS = np.arange(1.0, 6.0)


def rows(n: int, seed: int = 0) -> np.ndarray:
    w = np.random.default_rng(seed).random((n, 5)) + 1e-3
    return w / w.sum(axis=1, keepdims=True)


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
    Xc, yc = Xb[:100], yb[:100]
    c100 = CVaRSVM(alpha=0.2).fit(Xc, yc)
    yield "end to end", "CVaRSVM certify, 100 x 20, exact rationals", 100, \
        lambda: c100.certify(Xc, yc)  # fmt: skip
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
        slow = size >= 10**6 or "fit" in name or "certify" in name
        r = {"kind": kind, "workload": name, "size": size,
             **measure(f, warmup, max(samples // 10 if slow else samples, 20))}  # fmt: skip
        results.append(r)
        lo, hi = r["median_ci95_s"]
        median = f"{fmt(r['median_s'])} ({fmt(lo)} to {fmt(hi)})"
        print(f"| {kind} | {name} | {median} | {fmt(r['p95_s'])} | {fmt(r['p99_s'])} | "
              f"{r['peak_bytes'] / 1e6:.2f} MB |", flush=True)  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"environment": env, "warmup": warmup, "results": results}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
