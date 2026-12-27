# Benchmarks

The numbers below were measured on one machine, a 4-core Intel Xeon at 2.30 GHz under Linux,
with Python 3.13 and NumPy for the reference, Rust 1.97 in release mode through criterion, and
the median of repeated runs. They show orders of magnitude and the effect of each design choice,
not guarantees for other machines. The workloads are distributions over five levels, the shape of
a rating; [`rust/benches/risk.rs`](rust/benches/risk.rs) and
[`scripts/bench_python.py`](scripts/bench_python.py) reproduce them, and
[`julia/bench/bench.jl`](julia/bench/bench.jl) measures the Julia core on the same workloads.

| workload | Python | Rust, one thread | Rust, four threads |
| --- | --- | --- | --- |
| lower-tail CVaR of one distribution | 26 µs | 17 ns | |
| CVaR of 1,000 distributions | 0.093 ms | 0.016 ms | 0.019 ms |
| CVaR of 100,000 distributions | 15.5 ms | 1.84 ms | 0.71 ms |
| CVaR of 1,000,000 distributions | 181 ms | 27.1 ms | 8.4 ms |
| conformal threshold, 10,000 users and 50,000 candidates | 1.02 ms | 0.74 ms | |

On a batch, Rust is 6 to 8 times faster than NumPy on one thread and up to 21 times faster on
four. Rust's batch function writes into the caller's buffer and allocates nothing, while NumPy
holds about 200 bytes of temporaries per distribution, 200 MB for a million. Threads pay off
from about 100,000 distributions; below that, starting them costs more than they save. For one
distribution, the Python figure is almost entirely the cost of calling NumPy and validating the
input.

The conformal threshold was 176 ms in Python before its matrix path was vectorised. It is now
within 1.5 times of Rust, so Python bindings to the Rust core (through PyO3) would save little
here. They would save more for CVaR on large batches, but a million distributions already take
0.18 s in Python, and the bindings would make the package depend on a compiled extension built
for each platform. We therefore keep the Python package in pure Python and the Rust crate as a
separate, benchmarked backend. Explicit SIMD was not added: the batch loop is short, each
distribution has a handful of levels, and the threads already give the larger gain.

## Who does what

Each language has one job. Python holds the models, their calibration and the scikit-learn
interface, which is where users work. Rust holds a validated, allocation-free numerical core for
large batches and embedding in other systems, with property tests and fuzzing. Julia holds a
generic core that runs in `Float32`, `Float64`, `BigFloat` and exact `Rational{BigInt}` arithmetic,
which serves as the reference: its exact results are compared with the rational test vectors
that all three implementations share. The training algorithms are written once, in Python.
