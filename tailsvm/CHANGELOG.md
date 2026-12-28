# Changelog

## 0.2.1

### Fixed

The CVaR ranker could reverse an exact CVaR order when form (B) cancels: on levels
$`(0, 1, 10^{18})`$ at $`\alpha = 0.5`$ the rows $`(0, 1, 0)`$ and $`(0.5, 0, 0.5)`$ have exact CVaRs 1 and
0, both computed CVaRs are 0, within the proved bound, and the mean ranked the second row first.
`score(by="cvar")` and the new `cvar_rank` now return the ranks of the exact pairs
$`(\mathrm{CVaR}_\alpha(p^{\star}), \mathbb{E}[p^{\star}])`$: rows whose computed CVaRs are closer than twice the
bound are compared in rational arithmetic (the corollary to Theorem 19). Rust `cvar_scores` does
the same. With `tie_tol` > 0 the ranker is unchanged.

`CVaRSVM.certify` and `certify_exact` overflowed when converting a huge gap to a float before
its square root. The radius is now the smallest float whose square is at least twice the gap,
computed at any scale, and infinite only when that root exceeds the largest float.

`lexicographic` with an infinite tolerance gave equal infinite keys different ranks; an infinite
key is now its own cell, in Python, Rust and Julia. An $`\alpha`$ of a wider type that rounds to 0 in
binary64 is refused instead of divided by. `ConformalRiskControl` accepts a target of any float
type and reads it exactly. `upper_cvar` returns the largest loss at a subnormal $`\alpha`$ instead of 0
and refuses an empty or non-finite input. `observed_minus_catalogue` refuses inclusion
probabilities outside $`[0, 1]`$ and indicators outside $`\lbrace 0, 1 \rbrace`$. `cvar_rounding_bound`
no longer overflows in an intermediate product for levels near the largest float.

### Changed

The Python package is distributed as a wheel and a source archive attached to the GitHub
release, not through PyPI; the READMEs install it from the release.

## 0.2.0

Upgrading from 0.1 is described in [MIGRATION.md](MIGRATION.md).

### Fixed

The CVaR ranker treated two CVaRs as tied when they agreed to 12 decimals, so the mean could
reverse a strict CVaR order: at $`\alpha = 0.5`$ on levels $`(0, 1, 2)`$ it ranked
$`(0.5, 0, 0.5)`$ above $`(0.5 - 2 \cdot 10^{-13}, 0.5 + 2 \cdot 10^{-13}, 0)`$, whose CVaR is larger.
Ties are now exact; approximate ties on an explicit grid are an option, `tie_tol`, with its own
guarantee, and equal infinite keys tie. Fixed in Python, Rust and Julia.

The conformal threshold compared the inflated risk with the target in floating point, which at
targets on a boundary could accept a threshold that the exact inequality rejects. The decision is
now exact (Proposition 20 of the theory); `exact_fallback_` reports when the exact search ran.

`lower_cvar` lost a first probability far smaller than the next one, because it formed
$`F_{j-1}`$ as `cumsum(P) - P`, and underflowed when $`\alpha`$ was near the smallest float. The
variational form disagreed with the direct one on levels $`(0, 10^{-200})`$, probabilities
$`(10^{-200}, 1)`$ and $`\alpha = 10^{-200}`$. Both forms are now computed with sums whose terms
are all non-negative, agree within the proved bound, and match bit for bit across the three
languages.

Accepted probability rows are normalised after the tolerance check, so means, probabilities and
CVaRs stay in their exact ranges. `ConformalRiskControl.keep` and `exposure` validate their input
and raise `NotFittedError` before `fit`. `CVaRSVM.certify` and `hinge_losses` raise `ValueError`
for labels outside `classes_`, NaN included, and for a label vector of the wrong length. Levels that are not finite or spread over more than half
the largest float, NaN probabilities, keys and thresholds, negative errors, a negative `k` and an
empty calibration set raise `ValueError`.

### Changed

`ThresholdSVM`, `OrdinalSVM` and `CVaRSVM` are scikit-learn estimators. `predict` of the ordinal
models returns the most probable label, and the mean is `predict_mean`. The seed argument is
`random_state`, the calibration folds are stratified by label, `OrdinalSVM.score` is
`score_values`, and rankings are integer dense ranks. `CVaRSVM`'s float optimality residuals are
`diagnostics_`, and they are reported as diagnostics, not as a proof. In Rust, `lexicographic` and
`cvar_scores` return `Vec<usize>`, `risk_floor` returns a `Result`, and `Error` has the variants
`Length` and `Argument`. scikit-learn 1.6 or later is required.

### Added

`CVaRSVM.certify` and `certify_exact` check a fitted model in exact rational arithmetic and
return a proved lower and upper bound on the optimal objective, the gap between them and a bound
on the distance of the weights to the optimal weights (Proposition 21); nothing is claimed about
the intercept. `cvar_rounding_bound` gives the proved floating point error bound of the CVaR
(Theorem 19). [SPEC.md](SPEC.md) states the shared contract of the three implementations.
`fit` takes `groups`, `predict_cvar` gives the CVaR of each prediction, and `convergence_` records
each fit's optimiser diagnostics. Rust adds `lower_cvar_batch`, which allocates nothing,
`lower_cvar_batch_par` behind the `parallel` feature, `lexicographic_tol`, `conformal::threshold`
and `conformal::keep`. The Julia functions are generic over the number type and keep it, so they
run in `Float32`, `BigFloat` and exact `Rational{BigInt}` arithmetic.

The theory adds Sections 8 to 11 of [docs/theory.md](../docs/theory.md), with the guarantees in
exact and in floating point arithmetic separated. [TESTING.md](TESTING.md) describes the
contract, regression, property, metamorphic, differential, certificate and lifecycle tests and
the mutation testing of the Python and Rust code. [BENCHMARKS.md](BENCHMARKS.md) reports latency
distributions, memory, allocations and thread scaling with the machine and software used.
Continuous integration tests Python 3.11 to 3.13 on Linux, Windows and macOS and at the lowest
supported dependency versions, Rust on the three systems and at 1.87, and Julia 1.10 and the
current release, with types, coverage, dependency audits, fuzzing and pinned actions. The release
workflow builds and tests the packages outside the repository and writes their checksums.

## 0.1.0

First release: the threshold and ordinal SVMs, the CVaR-SVM, the tail-risk rankers, conformal risk
control and the dataset readers in Python, with the numerical core in Rust and Julia.
