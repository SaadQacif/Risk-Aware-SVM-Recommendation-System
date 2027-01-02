# Changelog

## 0.2.3

### Fixed

`risk_floor` in Python decides that the sample count is an integer from its exact value. It
converted the count to a float first, which accepted $`2^{53} + 1/2`$ given as a `Fraction` and long
doubles whose fractional part binary64 drops.

Julia's `cvar_order_gap` converts both arguments to one type before it multiplies, so
`cvar_order_gap(typemax(Int64), 1)` is $`2^{64}`$ where $`2e`$ overflowed to a negative number.
Narrow floats no longer overflow in the multiplication either, and rational arguments are computed
in `Rational{BigInt}`.

`ConformalRiskControl.risk_at_zero_` is formed exactly and rounded once. Its floating-point sum
could exceed 1 by a rounding error, and `risk_floor` refused it.

### Added

A certified mode of `risk_floor`: `certified=True` in Python, `certified = true` in Julia and
`risk_floor_certified` in Rust return the largest float not above the exact bound, so the returned
number is itself a lower bound. The default is unchanged, the float nearest the exact bound, which
can lie above it by half a unit in the last place. The shared vectors hold both values.

### Documentation

The lower bound of Proposition 9(d) is stated for the mean loss at strictness 0. The package
documentation called it the loss of recommending every candidate, which differs when a candidate has
dislike probability 1, since that candidate is not kept at strictness 0. The jump condition of the
bound is stated for distinct computed scores $`\mathrm{fl}(1 - p)`$, because distinct probabilities
can share one.

## 0.2.2

### Changed

The licence is now the [Apache License 2.0](../LICENSE). Whoever redistributes tailsvm or code
derived from it must include a copy of the licence, keep the copyright lines of the source files,
keep the credit in [`NOTICE`](../NOTICE) readable in what they distribute, and state in each file
they changed that they changed it; they may add their own copyright for their changes. Version
0.2.1 and every earlier version stay available under the MIT licence.

The wheel, the source archive, the crate and the Julia package each carry `LICENSE` and `NOTICE`,
the package metadata gives `Apache-2.0`, and every source file starts with the copyright line and
its SPDX identifier. [`scripts/check_licence.py`](scripts/check_licence.py) checks this in the
repository and in the built archives, in CI and in the release workflow.

Nothing that the library computes, accepts or reports changes: apart from the headers and the
version number, the code is that of 0.2.1.

## 0.2.1

### Fixed

The CVaR ranker could reverse an exact CVaR order when form (B) cancels: on levels
$`(0, 1, 10^{18})`$ at $`\alpha = 0.5`$ the rows $`(0, 1, 0)`$ and $`(0.5, 0, 0.5)`$ have exact CVaRs 1 and
0, both computed CVaRs are 0, within the proved bound, and the mean ranked the second row first.
`score(by="cvar")` and the new `cvar_rank` now return the ranks of the exact pairs
$`(\mathrm{CVaR}_\alpha(p^{\star}), \mathbb{E}[p^{\star}])`$: rows whose computed CVaRs are closer than twice the
bound are compared in rational arithmetic (the corollary to Theorem 19). Rust `cvar_scores` does
the same. The rows are compared through integer keys, so the exact comparison costs about one
eighth of what rational arithmetic costs on heavily tied data, with the same result, and rows
that provably put at least $`\alpha`$ on the lowest level, whose exact CVaR is $`v_1`$, are ordered by
their means in floating point wherever the bound of Proposition 22 separates them, so ranking
ordinary data costs about what it cost in 0.2.0.

The ranker on a grid, `lexicographic(..., tol)` and `score(..., tie_tol)`, could reverse two
primary values more than `tol` apart: with $`a = -24.503174978190223`$, $`b = -21.620448510167844`$
and $`\tau = 2.882726468022379`$, $`b - a \gt \tau`$ but both float cells
$`\lfloor \mathrm{fl}(\mathrm{fl}(x/\tau) + 1/2) \rfloor`$ are $`-8`$. Cells are now exact: computed in floating point only
where the rounding error provably cannot cross an integer, and in rational arithmetic
otherwise, in Python, Rust and Julia (the corollary to Theorem 19). Values near
$`10^{300}`$ on a unit grid, which the float cells merged, are now in their exact cells.

`cvar_rounding_bound` is evaluated in exact rational arithmetic and returned as the smallest
float not below the exact bound, in the three languages; it was a float expression that could
round below the bound it reports.

Julia computes every function in one working type, the promotion of the element types of the
levels and rows and of the type of $`\alpha`$, to which every input is converted before it is
checked. A `Float32` row with `Float64` levels was summed in `Float32` and bounded in `Float64`,
so the error could exceed the bound by a factor of about $`3 \times 10^{6}`$. `cvar_rounding_bound`
takes the working type as an optional third argument, returns the spread when $`3Ku \ge 1`$ (from
683 levels in `Float16`, where $`\gamma_{3K}`$ was negative), and for `BigFloat` evaluates the bound
with upward rounding and the constant proved for arithmetic without subnormals. A floating
working type with less precision than `Float16`, such as a `BigFloat` set to 8 bits, is refused:
its tolerance of 256 ulps reached 2, so a row of zeros passed the sum check and was divided by
its zero mass.

`upper_cvar` is formed exactly and rounded once: it overflowed to infinity on three copies of
the largest float and returned 0 instead of $`1/3`$ for the losses $`(10^{308}, 1, -10^{308})`$ at $`\alpha = 1`$.
`certify_exact`, `CVaRSVM`, `ThresholdSVM` and `OrdinalSVM` convert $`C`$ to binary64 before
checking it, so a long double $`C = 10^{-400}`$, which is 0 in binary64, is refused instead of
certifying the objective with $`C = 0`$. `risk_floor` forms $`n + 1`$ exactly and rounds the
difference once, in the three languages; it overflowed for $`n = 2^{63} - 1`$ in Python and Julia.

Julia's conformal threshold stored every calibration score in the type of the first user's
probabilities, so with a `Float32` user first a `Float64` score of $`0.9`$ was rounded down to
$`0.8999999761581421`$, the threshold fell below it, and `keep` kept the candidate although its
inflated calibration risk was $`2/3`$ against a target of $`1/2`$. Each score is now computed in its
own user's type, as `keep` computes it, and held exactly in the promotion of the users' types,
or refused when that type cannot hold it.

Every numeric argument of the public Python functions and methods raises `ValueError` when it is
not real numbers (`None`, a string, a complex number, a date, a duration, an integer beyond the
float range), where some raised `TypeError`, `OverflowError` or `AttributeError` from inside NumPy
and some accepted a NumPy complex number by dropping its imaginary part, a numeric string or the
day count of a date; the estimators' data and labels keep scikit-learn's validation and its
errors. `exceedance_to_dist` refuses rows outside $`[0, 1]`$, with NaN or with an increasing step,
which gave negative probabilities; `rearrange` refuses arrays that are not 2-d or not finite;
`PlattScaler` checks its decision values and labels and raises `NotFittedError` before `fit`; `lower_cvar_exact`
keeps its documented `TypeError` for non-rational arguments. `observed_minus_catalogue` refuses a
count $`m`$ above the size of the catalogue, and `ThresholdSVM` and `OrdinalSVM` a non-integer
`n_folds` of any type, with `ValueError`.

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

### Added

`lower_cvar(..., exact=True)` and Rust `lower_cvar_correctly_rounded` return the correctly
rounded CVaR of each row, for levels on which form (B) cancels. The test suite gains an oracle
that checks every float result against its exact rational value with the proved bound of
Theorem 19 or Proposition 22 (new: the mean, $`\Pr(X \le t)`$ and $`W_1`$) over magnitudes from
$`10^{-323}`$ to $`10^{300}`$, adversarial tests of the CVaR-SVM certificate (nearly singular,
imbalanced, redundant and badly scaled data, corrupted weights and multipliers), exact tests of
every error message, and direct tests of the exact cells and the filtered exact sort. Julia
exports `working_type`, and [`TRACEABILITY.md`](TRACEABILITY.md) links each theorem to its
assumptions, its code, its tests and what lies outside it. The benchmarks add rows with equal
and nearly equal CVaRs above the lowest level, distributions over 5 to 500 levels and levels
near $`\pm 10^{299}`$.

### Changed

The Python package is distributed through PyPI, and the READMEs install it from there; the same
wheel and source archive are attached to the GitHub release. A new workflow, run by hand on a
published release, uploads the release's own files to TestPyPI or PyPI by trusted publishing
after checking them against the release's checksums, so both places hold the same bytes. The source archive is now
byte-identical across rebuilds of a commit, like the wheel and the crate. The repository holds
a hashed lock of the Python development environment and a `Cargo.lock` that builds with Rust
1.87; CI tests both locks and the newest dependency versions. The release files include
CycloneDX bills of materials for the Python package and the crate, covered by the checksums and
the provenance attestation. Mutation testing writes its results, the status of every mutant, to
`tailsvm/mutation/`.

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
