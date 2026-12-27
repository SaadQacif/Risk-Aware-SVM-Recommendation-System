"""Latency, throughput and peak memory of the Python reference for the workloads that
rust/benches/risk.rs measures. Usage: python scripts/bench_python.py"""

import time
import tracemalloc

import numpy as np

from tailsvm import ConformalRiskControl, lower_cvar

LEVELS = np.arange(1.0, 6.0)


def rows(n: int, seed: int = 0) -> np.ndarray:
    w = np.random.default_rng(seed).random((n, 5)) + 1e-3
    return w / w.sum(axis=1, keepdims=True)


def best_of(f, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def peak_bytes(f) -> int:
    tracemalloc.start()
    f()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def main() -> None:
    one = rows(1)
    t = best_of(lambda: lower_cvar(LEVELS, one, 0.2), 2000)
    print(f"lower_cvar one row: {t * 1e9:.0f} ns")
    for n in (1_000, 100_000, 1_000_000):
        P = rows(n)
        t = best_of(lambda P=P: lower_cvar(LEVELS, P, 0.2), 20 if n < 10**6 else 5)
        mem = peak_bytes(lambda P=P: lower_cvar(LEVELS, P, 0.2))
        print(f"lower_cvar batch {n}: {t * 1e3:.3f} ms, {n / t / 1e6:.1f} M rows/s, "
              f"peak {mem / 1e6:.1f} MB beyond the input")  # fmt: skip
    n = 10_000
    p = rows(n)
    i, j = np.indices((n, 5))
    y = ((i * 7 + j * 3) % 4 == 0).astype(float)
    t = best_of(lambda: ConformalRiskControl(0.1).fit(p, y), 20)
    print(f"conformal fit, {5 * n} candidates: {t * 1e3:.3f} ms")


if __name__ == "__main__":
    main()
