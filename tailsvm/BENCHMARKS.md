# Benchmarks

The figures below come from one machine and describe it, not other machines: a virtual machine
with 4 cores of an Intel Xeon at 2.30 GHz (KVM, 16 GB of memory) under Linux 6.18. Python was
CPython 3.13.18 with NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.10.0, CVXPY 1.10.0 (Clarabel) and
OpenBLAS with 4 threads. Rust was rustc 1.97.0 with the default release profile and no
`target-cpu` flag. The raw results, with the environment as each harness recorded it, are in
[`benchmarks/python.json`](benchmarks/python.json) and [`benchmarks/rust.json`](benchmarks/rust.json),
and the tables each harness printed are beside them.

## Method

Both harnesses run the same workloads on the same kind of input: distributions over five levels,
the shape of a rating, made from fixed seeds before timing. Each workload is run ten times to warm
up, then timed in 200 samples (20 for the fits and the batches of a million rows in Python). A
sample times a block of calls sized so that it takes about a millisecond and divides by the block
size, so short calls are not dominated by the timer. The tables give the median with a
distribution-free 95% interval from the order statistics of the samples, and the 95th and 99th
percentiles of the per-call times. With 200 samples the 99th percentile rests on the two slowest
samples, so it shows whether there is a tail rather than measuring it. Python's memory column is
the peak that tracemalloc sees during one call, that is the temporaries of NumPy and the
interpreter beyond the inputs. Rust's harness installs a counting global allocator and reports
the allocations and bytes of one call. Thread counts are set with a rayon pool of 1, 2 or 4
threads.

The intervals describe one run. Two full runs a few minutes apart differed by more than the
intervals on this shared virtual machine: the Python conformal fit took a median of 1.39 ms in
one run and 2.06 ms in the other, and Rust's parallel batch of a million rows on one thread took
22.4 ms and 17.9 ms. Differences smaller than about a factor of 1.5 between rows of these tables
should therefore not be read as real.

[`scripts/bench.py`](scripts/bench.py) (`python scripts/bench.py --json out.json`) and
[`rust/benches/latency.rs`](rust/benches/latency.rs)
(`cargo bench --features parallel --bench latency`, with `TAILSVM_BENCH_JSON=out.json`) reproduce
the tables, and [`julia/bench/bench.jl`](julia/bench/bench.jl) measures the Julia core on the same
workloads with BenchmarkTools. Julia is not installed on the benchmark machine, so its figures
come from the CI job `tailsvm-julia-bench`, which runs on a different machine and prints its own
hardware line, and they are not compared with the tables below. CI runs all three harnesses in a
quick mode on every push, which checks that they work, not the timings.

## Kernels

The kernel workloads time one function of the library on prepared arrays.

| workload | Python median | Rust, 1 thread | Rust, 4 threads |
| --- | --- | --- | --- |
| lower-tail CVaR of one distribution | 28.3 µs | 17.2 ns | |
| CVaR of 1,000 distributions | 133 µs | 14.5 µs | 43.2 µs |
| CVaR of 100,000 distributions | 13.4 ms | 1.60 ms | 0.54 ms |
| CVaR of 1,000,000 distributions | 169 ms | 22.0 ms | 4.0 ms |
| conformal threshold, 10,000 users and 50,000 candidates | 2.06 ms | 0.63 ms | |
| ranking 100,000 items by CVaR, then the mean | 40.5 ms | 7.9 ms | |

On batches, Rust on one thread is 8 to 9 times faster than NumPy. Its batch function writes into
the caller's buffer and allocates nothing, while NumPy holds about 176 bytes of temporaries per
distribution, 176 MB for a million. The parallel batch is slower than the serial one at 1,000
distributions, where handing work to the pool costs more than the work, and pays off from about
100,000 (3.0 times faster on 4 threads). At a million distributions it is 5.5 times faster on 4
threads than the serial batch, more than the number of threads; we have not established why, and
the one-thread figures at this size differ between runs, as noted above. For one distribution
the Python figure is almost all the cost of calling NumPy and validating the input. The rounding
bound of Theorem 19 costs 136 ns in Rust. The conformal threshold allocates 1.2 MB in Rust, for
the sorted breakpoints, and ranking allocates 8.2 MB for the scores and the order. The exact
rational arithmetic of the conformal decision runs only near a boundary, so it does not show in
these workloads.

## End to end

The end-to-end workloads time what a user calls, with input validation, cross-fitting and the
solver included. They exist in Python only, where the models are.

| workload | median | p95 | p99 |
| --- | --- | --- | --- |
| `ThresholdSVM.fit`, 2,000 rows of 20 features, 5 folds | 50.3 ms | 50.7 ms | 50.7 ms |
| `OrdinalSVM.fit`, same data | 18.8 ms | 19.7 ms | 20.5 ms |
| `ThresholdSVM.predict_cvar`, 2,000 rows | 0.83 ms | 0.88 ms | 0.91 ms |
| `CVaRSVM.fit`, 500 rows of 20 features | 9.6 ms | 9.7 ms | 9.8 ms |
| `CVaRSVM.certify`, 100 rows of 20 features, exact rationals | 14.0 ms | 16.3 ms | 39.6 ms |

A kernel speedup is not an end-to-end speedup. Computing the CVaR of 2,000 predictive
distributions takes about 0.3 ms of the 0.83 ms of `predict_cvar`, and the fits are dominated by
the solvers of scikit-learn and Clarabel, which a faster CVaR would not change. The exact
certificate takes 14 ms for 100 rows, longer than a fit of 500 rows, and costs $`O(nd)`$
rational operations whose numerators and denominators grow with the inputs. It is meant to be
run once on a fitted model, not in a loop.

## Design choices these figures support

Python bindings to the Rust core (through PyO3) would make the package depend on a compiled
extension built for every platform. The figures do not justify that cost: in Python the
conformal threshold takes 2 to 3 times as long as in Rust across the two runs, the end-to-end
workloads are dominated by solvers, and a million CVaRs take 0.17 s in NumPy. We therefore keep
the Python package in pure Python and the Rust crate as a separate, benchmarked backend for large
batches and for embedding in other systems. Explicit SIMD was not added, because each
distribution has a handful of levels and the threads already give the larger gain.

## Who does what

Each language has one job. Python holds the models, their calibration and the scikit-learn
interface, which is where users work. Rust holds a validated, allocation-free numerical core for
large batches and embedding in other systems, with property tests and fuzzing. Julia holds a
generic core that runs in `Float32`, `Float64`, `BigFloat` and exact `Rational{BigInt}` arithmetic,
which serves as the reference: its exact results are compared with the rational test vectors
that all three implementations share. The training algorithms are written once, in Python.
