# Benchmarks

These are the figures of tailsvm 0.2.1. The later versions leave the measured kernels unchanged,
except that 0.2.3 forms the loss at strictness 0 exactly in the Python `ConformalRiskControl.fit`,
which adds about a tenth to its time. The measurements characterise performance on the specified
benchmark platform and make no statement about other hardware. The platform is a virtual machine
with 4 cores of an Intel Xeon at 2.10 GHz (KVM, 2 MB of L2 cache per core and 260 MB of shared L3)
under Linux 6.18. Python was CPython 3.13.18 with NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0,
CVXPY 1.10.0 (Clarabel) and OpenBLAS with 4 threads. Rust was rustc 1.97.0 with the default release
profile and no `target-cpu` flag. The raw results, with the environment as each harness recorded it,
are in [`benchmarks/python.json`](benchmarks/python.json) and
[`benchmarks/rust.json`](benchmarks/rust.json), and the tables each harness printed are beside them.
Where 0.2.1 is compared with 0.2.0, both were run on this machine, one after the other, from the
tagged source of 0.2.0.

## Method

Both harnesses run the same workloads on the same kind of input: distributions over five levels, the
shape of a rating, made from fixed seeds before timing. Each workload is run ten times to warm up,
then timed in 200 samples (20 for the fits, the certificates and the batches of a million rows in
Python). A sample times a block of calls sized so that it takes about a millisecond and divides by
the block size, so short calls are not dominated by the timer. The tables give the median with a
distribution-free 95% interval from the order statistics of the samples, and the 95th and 99th
percentiles of the per-call times. With 200 samples the 99th percentile rests on the two slowest
samples, so it indicates the presence of a tail and is not a precise estimate of it. Python's memory
column is the peak that tracemalloc sees during one call, that is the temporaries of NumPy and the
interpreter beyond the inputs. Rust's harness installs a counting global allocator and reports the
allocations and bytes of one call. Thread counts are set with a rayon pool of 1, 2 or 4 threads.

The intervals describe one run. On this shared virtual machine the medians of two runs of the same
code a few minutes apart differ by more than the intervals, by up to about a factor of 1.6 for the
Python ranking and 1.1 for the Rust batches, so differences smaller than about a factor of 1.6
between rows of these tables should not be interpreted as systematic.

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
| lower-tail CVaR of one distribution | 33.8 µs | 50.3 ns | |
| CVaR of 1,000 distributions | 207 µs | 17.9 µs | 54.1 µs |
| CVaR of 100,000 distributions | 21.2 ms | 1.90 ms | 0.80 ms |
| CVaR of 1,000,000 distributions | 194 ms | 36.7 ms | 12.2 ms |
| conformal threshold, 10,000 users and 50,000 candidates | 1.42 ms | 0.77 ms | |
| ranking 100,000 items by CVaR, then the mean | 40.8 ms | 8.9 ms | |

On batches, Rust on one thread is 5 to 12 times faster than NumPy. Its batch function writes into
the caller's buffer and allocates nothing, while NumPy holds about 176 bytes of temporaries per
distribution, 176 MB for a million. The parallel batch is slower than the serial one at 1,000
distributions, where handing work to the pool costs more than the work, and pays off from about
100,000. At a million distributions it is 2.7 times faster on 4 threads than on one thread of the
same pool and 3.0 times faster than the serial loop, and 1.8 times faster on 2 threads; in three
runs the speedup on 4 threads over one thread of the pool was 2.4, 2.7 and 2.7. The earlier
figure of 5.5 times on 4 threads, which was more than the number of threads, came from another
virtual machine and compared the parallel batch with a serial run whose time differed between
runs; it does not recur here, where every speedup is below the number of threads, so it is not
a property of the code. The 100,000 and 1,000,000 rows of five levels take 4 MB and 40 MB, both
inside this machine's L3 cache.

## Exact ranking

`score(by="cvar")` and `cvar_rank` return the ranks of the exact pairs of CVaR and mean, and their
cost depends on how many rows the exact comparison has to see (the corollary to Theorem 19 and the
paragraph after it). On random rating-like rows nearly half of the rows put at least
$`\alpha = 0.2`$ on the lowest rating and share the exact CVaR $`v_1`$; the lowest-level test
recognises all of them, and their computed means are far enough apart that no exact key is computed
for any of the 100,000 rows. Ranking them takes 40.8 ms in Python and 8.9 ms in Rust. On this
machine 0.2.0, which broke ties by the computed means and was not exact, took 58 to 64 ms in Python
over three runs and 15.2 ms in Rust, against 45 to 71 ms and 8.9 ms for 0.2.1 in runs alternated
with those, so on such data the cost of the exact ranker is no higher than that of the 0.2.0 ranker.

The exact path costs most when many rows cannot be ordered by their computed values. Three
kinds of data of that sort are measured; they are hard cases chosen by hand, and none of them
is claimed to be the worst case, for which no bound is proved here. On rows drawn from 50
distinct distributions with probabilities in multiples of 1/64, every row is in a group of equal
computed CVaRs, the exact keys are computed once for each of the 50 distinct rows and shared by
the others, and the cost is that of sorting the rows by their integer keys: in Python 7.0 ms for
2,000 rows, 59 ms for 20,000 and 0.66 s for 200,000, and in Rust 3.0 ms for 2,000 and 25 ms for
20,000, about linear in the number of rows. On distinct rows whose exact CVaRs are all equal,
with mass $`1/8`$ on the lowest level at $`\alpha = 1/4`$, so that the lowest-level shortcut never
applies and every row needs its own key, ranking costs 7.2 ms for 1,000 rows, 76 ms for 10,000
and 0.98 s for 100,000. The same rows perturbed in their last bits, whose exact CVaRs differ by
far less than the rounding bound, cost 92 ms for 10,000. These rows cost about 25 times as much
as random rows over the same five levels (3.1 ms for 10,000), which is the price of deciding
every comparison exactly. [`scripts/bench.py`](scripts/bench.py) also reports the share of rows
whose exact key the ranker computes: 1.0 for the three hard cases and 0.0 for random rows.

The cost grows with the number of levels as the CVaR itself does. For 10,000 random rows the
CVaR takes 1.2 ms over 5 levels, 9.3 ms over 50 and 132 ms over 500, and the exact ranking
3.1 ms, 10.4 ms and 132 ms: no row needs an exact key, so ranking adds the sort to the CVaR.
Levels from $`-2.5 \times 10^{299}`$ to $`2.5 \times 10^{299}`$, with two levels at $`\pm 2.5 \times 10^{-301}`$, cost the same as
levels 1 to 5, 3.2 ms for 10,000 rows, with no exact key either.

The exact rounding bound costs 69 µs in Rust, against about 0.2 µs for the float expression of
0.2.0, because it is evaluated in rational arithmetic; it is computed once per ranking, not once
per row. The correctly rounded CVaR costs 83 µs for one row and 5.8 ms for 1,000 rows in
Python, and 15 µs per row in Rust. The grid ranker with a tolerance costs the same as the exact
lexicographic ranker in Python, 19.7 ms against 21.6 ms for 100,000 keys, because every value away from a cell boundary takes
the float path; in Rust it costs 9.0 ms against 5.0 ms, because it computes and checks each cell.

## Scaling

The conformal threshold scales with the number of candidates as its sort does: 0.19 ms for
1,000 users and 5,000 candidates, 1.42 ms for 10,000, 22 ms for 100,000 and 0.31 s for 1,000,000
users and 5,000,000 candidates, so ten times the candidates cost 7 to 16 times as much. The exact
decision of Proposition 20 runs only near a boundary and does not show in these workloads. The
exact certificate of the CVaR-SVM costs 8.8 ms for 50 rows of 20 features, 17.6 ms for 100 and
24.9 ms for 200, no more than linear in the number of rows, as its $`O(nd)`$ rational operations
predict for inputs of one size.

## End to end

The end-to-end workloads time what a user calls, with input validation, cross-fitting and the
solver included. They exist in Python only, where the models are.

| workload | median | p95 | p99 |
| --- | --- | --- | --- |
| `ThresholdSVM.fit`, 2,000 rows of 20 features, 5 folds | 65.0 ms | 71.9 ms | 74.5 ms |
| `OrdinalSVM.fit`, same data | 24.1 ms | 26.6 ms | 26.8 ms |
| `ThresholdSVM.predict_cvar`, 2,000 rows | 1.06 ms | 1.12 ms | 1.23 ms |
| `CVaRSVM.fit`, 500 rows of 20 features | 12.5 ms | 17.3 ms | 18.4 ms |
| `CVaRSVM.certify`, 100 rows of 20 features, exact rationals | 17.6 ms | 19.8 ms | 21.2 ms |

A kernel speedup is not an end-to-end speedup. Computing the CVaR of 2,000 predictive
distributions takes about 0.4 ms of the 1.1 ms of `predict_cvar`, and the fits are dominated by
the solvers of scikit-learn and Clarabel, which a faster CVaR would not change. The fits of the
ordinal models run several solves whose iteration counts depend on the fold, and they slow down
most when other processes share the machine, because their many small solves compete for the
BLAS threads; these figures were taken on an otherwise idle machine. The exact certificate is meant to be
run once on a fitted model, not in a loop.

## Architectural implications of benchmark results

Python bindings to the Rust core (through PyO3) would make the package depend on a compiled
extension built for every platform. The measured end-to-end performance does not justify introducing
a compiled extension dependency: in Python the conformal threshold takes about 1.8 times as long as
in Rust, the end-to-end workloads are dominated by solvers, and a million CVaRs take 0.19 s in
NumPy. We therefore keep the Python package in pure Python and the Rust crate as a separate,
benchmarked backend for large batches and for embedding in other systems. Explicit SIMD was not
added, because the kernels operate on low-dimensional discrete distributions and the threads already
give the larger gain.

## Language-specific implementation responsibilities

The implementations have distinct computational responsibilities. Python holds the models, their
calibration and the scikit-learn interface, which is where users work. Rust holds a validated,
allocation-free numerical core for large batches and embedding in other systems, with property tests
and fuzzing. Julia holds a generic core that runs in `Float32`, `Float64`, `BigFloat` and exact
`Rational{BigInt}` arithmetic, which serves as the reference: its exact results are compared with
the rational test vectors that all three implementations share. The training algorithms are written
once, in Python.
