# Testing

The three implementations are tested against the same specification, [`SPEC.md`](SPEC.md), and the
Python package carries the models as well. This page documents the verification methodology, the
effectiveness of the test suite under mutation analysis, and the verification and reproduction
procedures.

## Verification methodology

The Python suite has 929 tests in [`python/tests`](python/tests). Contract tests
([`test_contracts.py`](python/tests/test_contracts.py)) pin every input check and documented output
of the specification exactly, including the boundaries of the input contract, the bits of the
rounding bound of Theorem 19 and the inputs where rounding would push a summary past the end of its
exact range. Regression tests ([`test_regressions.py`](python/tests/test_regressions.py)) reproduce
each defect found in review on the code it fixes, among them the CVaR ranking that rounded to 12
decimals, the conformal decision taken in floating point, the upper-tail CVaR at the largest float
and under cancellation, a penalty $`C`$ that rounds to 0, $`n + 1`$ overflowing in `risk_floor` and
a count with a fractional part that a float drops. Property tests with Hypothesis
([`test_properties.py`](python/tests/test_properties.py)) check Proposition 11, Theorem 2 and the
strict order kept by the lexicographic ranker on random inputs. Metamorphic tests
([`test_metamorphic.py`](python/tests/test_metamorphic.py)) apply transformations with a known
effect, such as a permutation of the rows, an affine map of the levels, a level with zero mass,
monotone relabelling of the classes or duplication of the training set, and check the effect.
Differential tests ([`test_vectors.py`](python/tests/test_vectors.py)) compare the floating point
results with exact rational values computed independently by
[`scripts/make_vectors.py`](scripts/make_vectors.py), within the proved bound, and the conformal
threshold with a brute-force enumeration over every candidate, including twelve cases placed on
floating point boundaries. An independent oracle ([`test_oracle.py`](python/tests/test_oracle.py))
computes the CVaR, the mean, $`\Pr(X \le t)`$, $`W_1`$ and the exact ranks from their definitions in
rational arithmetic, without the library's code, and checks each float result within its proved
bound (Theorem 19, Proposition 22) over levels from $`10^{-323}`$ to $`10^{300}`$ and $`\alpha`$
down to the smallest float; the largest errors found are about 40% of the bounds. The exact helpers
behind the rankers ([`test_exact_internals.py`](python/tests/test_exact_internals.py)) are checked
against rational references on inputs built to sit where a float shortcut or an integer filter could
go wrong: values within a few ulps of every cell boundary, cells just above $`2^{53}`$ that one
float cannot hold, keys whose ratios differ by less than $`2^{-256}`$, and rows whose exact CVaR is
the lowest level. Every error message of the core is checked word for word
([`test_messages.py`](python/tests/test_messages.py)), and so is the error that every numeric
argument of the public functions and methods but the estimators' data and labels, found from
`tailsvm.__all__`, raises for an input that is not real numbers, over 28 kinds of such input from
None and strings to complex matrices, booleans, integers beyond the float range and values that
NumPy converts silently, such as NumPy complex numbers, numeric strings, dates and durations
([`test_input_types.py`](python/tests/test_input_types.py)). The certificate tests
([`test_certificate.py`](python/tests/test_certificate.py)) check Proposition 21 adversarially:
accurate fits are certified, perturbed weights and arbitrary multipliers keep valid bounds, a forged
fit is refused and its proved radius covers its true distance to the optimum, and the float
diagnostics agree with the exact certificate. A second file
([`test_certificate_exact.py`](python/tests/test_certificate_exact.py)) compares the repaired dual
bound with an independent rational implementation of Proposition 21 and the rounded-up square root
with a bisection over all floats, and adversarial tests
([`test_adversarial.py`](python/tests/test_adversarial.py)) fit and certify on nearly singular,
extremely imbalanced, redundant, constant and badly scaled data at $`C`$ from $`10^{-4}`$ to
$`10^4`$, with corrupted weights and multipliers, and rank 200,000 nearly equal keys. Lifecycle
tests ([`test_lifecycle.py`](python/tests/test_lifecycle.py)) check determinism under a fixed seed,
pickling, cloning, concurrent use from several threads and scikit-learn metadata routing of groups
through cross-validation. The estimators also pass every check of scikit-learn's `check_estimator`
([`test_sklearn_api.py`](python/tests/test_sklearn_api.py)), and invalid, degenerate and extreme
inputs are either rejected or handled exactly
([`test_robustness.py`](python/tests/test_robustness.py)).

The Rust crate has 55 tests and two timing gates that run in release mode. The parity tests
([`rust/tests/parity.rs`](rust/tests/parity.rs)) require the same bits as Python on all 84 CVaR
vectors and the same threshold on all 25 conformal vectors, the contract tests
([`rust/tests/contracts.rs`](rust/tests/contracts.rs)) mirror the Python ones and check that the
parallel batch is bitwise equal to the serial one, and the proptest suite
([`rust/tests/properties.rs`](rust/tests/properties.rs)) checks monotonicity, translation and scale,
agreement of the two CVaR forms, convexity, the Wasserstein bound and the strict order of the
ranker. Unit tests inside the crate check the private exact helpers against rational values: the
grid cells at cell boundaries, the scale of the integer keys, the rounded-up and nearest-float
conversions at ties and at the ends of the range, and the bounds of the lowest-level shortcut. Two
fuzz targets ([`rust/fuzz`](rust/fuzz)) run for a minute each in CI and assert the rounding bound
and the absence of panics on arbitrary bytes. The Julia package runs the same vectors in `Float32`,
`Float64` and `BigFloat` against exact `Rational{BigInt}` references, checks the rounding bound in
every mixture of `Float16`, `Float32`, `Float64` and integer arguments against the exact CVaR of the
inputs converted to their working type, at 683 and more levels in `Float16`, where $`3Ku \ge 1`$,
and for `BigFloat` at 20 and 256 bits ([`julia/test/runtests.jl`](julia/test/runtests.jl)). Its
order gap is checked at the ends of every fixed-width integer type, where a product formed before
the conversion to floating point would overflow. The three languages also share 18 vectors of
`risk_floor` at counts up to $`2^{64} - 1`$, each with the nearest and the certified value, which
must agree bit for bit.

## Test-suite effectiveness under mutation analysis

A mutation tool makes small changes to the code, such as replacing `<` by `<=`, `+` by `-` or a
constant by another, and counts the changes that no test detects. The Python package was mutated
with mutmut 3.10 and the Rust crate with cargo-mutants 27.1. The results for the Rust crate and for
the Python `conformal` module are on the code of 0.2.3, and those for the other Python modules on
the code of 0.2.1, which the later versions leave unchanged apart from licence headers and
docstrings. A mutant counts as detected when a test fails or the run times out (a mutated loop that
no longer ends). The results are data: [`mutation/python-core.json`](mutation/python-core.json),
[`mutation/python-certificate.json`](mutation/python-certificate.json) and
[`mutation/rust.json`](mutation/rust.json) give the status of every mutant and, for each one that no
test detects, its diff and why it survives, with the reasons that were written by reading each
survivor kept in [`mutation/reviewed.json`](mutation/reviewed.json).

| code | mutants | detected | equivalent or message only | survive, not shown equivalent |
| --- | --- | --- | --- | --- |
| Python `risk`, `rankers`, `conformal` | 2,070 | 1,938 | 123 | 9 |
| Python `cvar_svm` (the CVaR-SVM, its diagnostics and the certificate) | 881 | 772 | 105 | 4 |
| Rust `risk`, `rankers`, `conformal` | 638 | 585 | 38 | 15 |

The Rust count leaves out 4 mutants that do not compile.

Most survivors are equivalent to the code they replace, for reasons of a few kinds that the
data files name: the `dtype` of a conversion whose input already has that type or converts
exactly, `strict` in a `zip` over sequences whose lengths are equal by construction or were
checked before, the start value of a sum of rationals, a comparison with a label in
$`\{-1, 1\}`$ such as `s > 0` written `s >= 0`, a comparison at equality where both branches give the
same value, a clip whose bound no summand can cross, a negative zero that is only compared with
IEEE equality or used as a cache key, the sort kind of an `argsort` whose ties are resolved
exactly afterwards, a constant added to the convex objective, and changes that only make a
float shortcut or an integer filter apply less often, so that more rows go to the exact
computation, which gives the same result. A few change only the wording of an error message of
scikit-learn's or the location that a warning reports.

The survivors that are not shown equivalent are listed with their reasons. In the grid ranker, the
mutated margins or tests are smaller than the proved rounding error, so the float cells they accept
are not proved correct, although no input among the boundary tests makes a float cell wrong while
passing them; the float value of the cell is wrong only when $`t`$ lands exactly on an integer,
which the unmutated test also rejects. In the lowest-level shortcut of the CVaR ranker, the mutated
constants make its threshold or the bound of the mean smaller than the proved one by a fraction of
the unit roundoff or of the smallest subnormal, and the current test suite contains no input within
that interval, and one mutant splits two rows whose computed means are exactly twice that bound
apart, whose exact means could then be equal; no test input has means exactly that far apart. In the
integer keys, one mutant would stop the tail sum one unit of $`2^{-2E}`$ early, which needs an input
with an exact remainder of one unit that no test has. In Rust, the grouping threshold $`2 + B`$ in
place of $`2B`$ is unsound only for a bound above 2 and two rows whose computed CVaRs are between
$`2 + B`$ and $`2B`$ apart in the reverse of their exact order; on levels $`(0, 1, 10^{18})`$, where
$`B \approx 1110`$, the largest error observed over 40,000 rows built to cancel was 202. In the
certificate, the step down of the rounded-up square root is never needed by any input tried, because
the rounded estimate is never above the smallest valid float, and the clip of $`\rho`$ at 1 matters
only within the solver's own tolerance.

The models in `ordinal.py` are not mutation tested, because each mutant would refit
cross-fitted SVMs and a run would take hours. They are covered by the scikit-learn checks, the
metamorphic tests and the tests of `test_ordinal.py`. The Julia package is not mutation tested
either; it implements the same specification and passes the same shared vectors, in four number
types, as the two mutation-tested implementations.

## Verification and reproduction procedures

From `tailsvm/python`, `pip install -e ".[dev]"` and `pytest` run the Python suite;
`python ../scripts/mutation.py core` and `python ../scripts/mutation.py certificate` rerun the
two mutation runs in a scratch copy (with mutmut 3 installed) and write their results, and
`python ../scripts/classify_mutants.py <scratch directory> ../mutation/python-core.json` attaches
the diffs and reasons of the survivors. From `tailsvm/rust`,
`cargo test --all-features` runs the Rust suite, `cargo test --release -- --ignored` the timing
gates, `cargo mutants --all-features -f src/risk.rs -f src/rankers.rs -f src/conformal.rs` the
mutation run, whose output `python ../scripts/rust_mutants.py <output directory>` writes to
`mutation/rust.json`, and `cargo +nightly fuzz run risk` a fuzz target. From the repository root,
`julia --project=tailsvm/julia -e "using Pkg; Pkg.test()"` runs the Julia suite. The vectors are
regenerated with `python tailsvm/scripts/make_vectors.py`, which also rewrites the Rust and Julia
copies.
