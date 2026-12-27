# Changelog

## Unreleased

### Fixed

`lower_cvar` in Python lost a first probability far smaller than the next one, because it formed
$`F_{j-1}`$ as `cumsum(P) - P`: a mass of `1e-200` next to a mass of almost 1 gave a CVaR of 1
instead of 0. It also underflowed when $`\alpha`$ was near the smallest float. Both errors are in
0.1.0 and are fixed in Python, Rust and Julia; the cases are in the shared test vectors.

Levels that are not finite, probabilities that are NaN and an empty calibration set are now
rejected with an error instead of producing NaN or a silent default.

### Changed

`ThresholdSVM`, `OrdinalSVM` and `CVaRSVM` are scikit-learn estimators. `predict` of the ordinal
models now returns the most probable label; the mean, which `predict` returned in 0.1.0, is
`predict_mean`. The seed argument is now `random_state`. The calibration folds are stratified by
label, so fits differ slightly from 0.1.0. The raw per-threshold decision values are
`ThresholdSVM.threshold_scores` and the shared score is `OrdinalSVM.score_values`. scikit-learn
1.6 or later is required.

### Added

`CVaRSVM` returns the dual multipliers and a certificate: a duality gap that bounds the
suboptimality of the returned weights, and the residual of every optimality condition. It warns
when the gap exceeds `tol`. `ConformalRiskControl.feasible_` reports whether the target can be met.
`fit` takes `groups` for grouped calibration folds, `predict_cvar` gives the CVaR of each
prediction, and `convergence_` records each fit's optimiser diagnostics. The theory behind these
is in Sections 8 to 11 of [docs/theory.md](../docs/theory.md).

In Rust, `lower_cvar_batch` computes the CVaR of many distributions without allocating, and
`lower_cvar_batch_par` does it in parallel behind the `parallel` feature. The Julia functions are
generic over the number type, so they run in `Float32`, `BigFloat` and exact `Rational{BigInt}`
arithmetic. The Python conformal fit builds its breakpoints as one matrix and is about 170 times
faster. Measured times for the three languages are in [BENCHMARKS.md](BENCHMARKS.md).

Continuous integration now tests the Python package on Linux, Windows and macOS with Python 3.11
to 3.13 and at the lowest supported dependency versions, the Rust crate on the three systems and
at Rust 1.87, and the Julia package on the three systems with Julia 1.10 and the current release.
It also checks types, coverage, known vulnerabilities in the dependencies, the built archives,
the workflows themselves and order-of-magnitude timing gates, and fuzzes the Rust core. Every
action is pinned to a commit. A release workflow builds and tests the release files, writes their
checksums and, once the repository is public, attests their build provenance.

## 0.1.0

First release: the threshold and ordinal SVMs, the CVaR-SVM, the tail-risk rankers, conformal risk
control and the dataset readers in Python, with the numerical core in Rust and Julia.
