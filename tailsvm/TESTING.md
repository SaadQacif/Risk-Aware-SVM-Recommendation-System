# Testing

The three implementations are tested against the same specification, [`SPEC.md`](SPEC.md), and
the Python package carries the models as well. This page says what each kind of test checks,
how strong the tests are under mutation testing, and how to rerun everything.

## What the tests check

The Python suite has 525 tests in [`python/tests`](python/tests). Contract tests
([`test_contracts.py`](python/tests/test_contracts.py)) pin every input check and documented
output of the specification exactly, including the boundaries of the input contract, the bits
of the rounding bound of Theorem 19 and the inputs where rounding would push a summary past the
end of its exact range. Regression tests ([`test_regressions.py`](python/tests/test_regressions.py))
reproduce each defect found in review on the code it fixes, among them the CVaR ranking that
rounded to 12 decimals and the conformal decision taken in floating point. Property tests with
Hypothesis ([`test_properties.py`](python/tests/test_properties.py)) check Proposition 11, Theorem 2
and the strict order kept by the lexicographic ranker on random inputs. Metamorphic tests
([`test_metamorphic.py`](python/tests/test_metamorphic.py)) apply transformations with a known
effect, such as a permutation of the rows, an affine map of the levels, a level with zero mass,
monotone relabelling of the classes or duplication of the training set, and check the effect.
Differential tests ([`test_vectors.py`](python/tests/test_vectors.py)) compare the floating point
results with exact rational values computed independently by
[`scripts/make_vectors.py`](scripts/make_vectors.py), within the proved bound, and the conformal
threshold with a brute-force enumeration over every candidate, including twelve cases placed on
floating point boundaries. The certificate tests
([`test_certificate.py`](python/tests/test_certificate.py)) check Proposition 21 adversarially:
accurate fits are certified, perturbed weights and arbitrary multipliers keep valid bounds, a
forged fit is refused and its proved radius covers its true distance to the optimum, and the
float diagnostics agree with the exact certificate. Lifecycle tests
([`test_lifecycle.py`](python/tests/test_lifecycle.py)) check determinism under a fixed seed,
pickling, cloning, concurrent use from several threads and scikit-learn metadata routing of
groups through cross-validation. The estimators also pass every check of scikit-learn's
`check_estimator` ([`test_sklearn_api.py`](python/tests/test_sklearn_api.py)), and invalid, degenerate
and extreme inputs are either rejected or handled exactly
([`test_robustness.py`](python/tests/test_robustness.py)).

The Rust crate has 32 tests and two timing gates that run in release mode. The parity tests
([`rust/tests/parity.rs`](rust/tests/parity.rs)) require the same bits as Python on all 84 CVaR
vectors and the same threshold on all 25 conformal vectors, the contract tests
([`rust/tests/contracts.rs`](rust/tests/contracts.rs)) mirror the Python ones and check that the
parallel batch is bitwise equal to the serial one, and the proptest suite
([`rust/tests/properties.rs`](rust/tests/properties.rs)) checks monotonicity, translation and scale,
agreement of the two CVaR forms, convexity, the Wasserstein bound and the strict order of the
ranker. Two fuzz targets ([`rust/fuzz`](rust/fuzz)) run for a minute each in CI and assert the
rounding bound and the absence of panics on arbitrary bytes. The Julia package runs the same
vectors in `Float32`, `Float64` and `BigFloat` against exact `Rational{BigInt}` references
([`julia/test/runtests.jl`](julia/test/runtests.jl)).

## Mutation testing

A mutation tool makes small changes to the code, such as replacing `<` by `<=`, `+` by `-` or a
constant by another, and counts the changes that no test detects. The Python package was mutated
with mutmut 3.10 and the Rust crate with cargo-mutants 27.1. A mutant counts as detected when a
test fails or the run times out (a mutated loop that no longer ends).

| code | mutants | detected | survivors |
| --- | --- | --- | --- |
| Python `risk`, `rankers`, `conformal` (0.2.1) | 1,347 | 1,153 | 194 |
| Python `cvar_svm` (the CVaR-SVM, its diagnostics and the certificate; 0.2.1) | 841 | 696 | 145 |
| Rust `risk`, `rankers`, `conformal` (0.2.1) | 438 | 422 | 16 |

Every survivor was read. None changes a result that the specification defines. In the 0.2.1
run of the Python core, 56 survivors lie in functions added or changed for 0.2.1 (the exact CVaR
ranker, the exact reading of the target, the checks of the level of risk and of the inclusion
probabilities): 25 change only an error message, and the other 31 are equivalent, being the
`dtype` of an array whose values are already floats or small integers, `strict` in a `zip` over
sequences of one length, the sort kind of an `argsort` whose ties do not affect the result, the
start value of a sum of rationals or a constant added to every mean, and the grouping threshold
or the handling of a single row, which change how much is computed exactly but not the ranks.
In the 0.2.1 run of `cvar_svm`, 19 survivors lie in the square root of the certificate and the
upper-tail CVaR, both changed for 0.2.1: 6 change only an error message, and 13 are equivalent,
being the `dtype` of a float array, two formulas for the scaled argument that are equal, the
divisor of the exponent of the scaling (any exponent gives the same root, and an overflow of the
float conversion gives the same infinite result), comparisons at equality in the loops that step
the root, the step down, which no input needed in 40,000 random trials because the estimate
never exceeds the smallest valid float, and the first term of the upper-tail CVaR when it is a
sum of no losses. The other 138 core survivors and 126 `cvar_svm` survivors lie in code that did
not change and are of the kinds counted next for the 0.2.0 runs. In Python, 115 of the 268 survivors of the 0.2.0 runs change only the wording of an error message or a warning; the tests check
the type of every exception and the wording of the main ones. The others are equivalent to the
code they replace: 52 change the `dtype` argument of a conversion or a validation call whose
input is already a float array or whose integer values convert exactly, 49 drop `strict=True`
from a `zip` over sequences whose lengths were checked before, 8 change a comparison with a
label in $`\{-1, 1\}`$ (for instance `s > 0` into `s >= 0`), 7 send matrix inputs through the
general path for ragged lists, which gives the same result, 4 replace the start value of a sum
of rationals by the integer 0, and 6 change the arguments of `np.errstate` or `np.bincount`
where no warning arises or the length does not matter. The remaining 27 are equivalent for
reasons specific to the line: a clip whose bound cannot be crossed because every summand is
non-negative or the bound is itself a candidate of the maximum, a duplicated candidate of a
maximum, a comparison with a tolerance that no binary64 value can equal, a shift of the tie grid
by a whole cell, which keeps every rank, a rescaling or an early exit that multiplies by 1 or
adds 0 in the equality case, a constant added to the convex objective, which leaves the
minimiser unchanged, a bound on a variable that a constraint already enforces, a parameter check
repeated later in the same call, an extra candidate threshold above every breakpoint, which is
never the first feasible one, and changes to the float pass of the conformal threshold, whose
result is confirmed exactly, so that a change can at most send the computation to the exact
search on inputs at a boundary.

In Rust, 9 of the 16 survivors are of the same kinds: `x + 0.0` written as `x - 0.0` for the secondary
key and for grid cells, where a negative zero is impossible or compares equal to a positive one
in the tie test; the tie grid shifted by a whole cell; the comparison with a tolerance no
binary64 value can equal; and four changes to the private `next_up` in branches that the bound
never reaches (it is never negative and never zero there), the last of them leaving an infinite
bound infinite because it is stepped an even number of times. The other 7 are in the exact CVaR
ranker of 0.2.1 and change only how much is computed exactly, not the ranks: taking a probability
or a remaining mass when the two are equal, multiplying the exact CVaRs by $`\alpha`$ instead of
dividing (the same order), treating a row that is alone in its group as a group of its own,
merging every row into one group, and keying the cache of exact pairs on a negative zero. One of
them, a threshold of $`2 + B`$ in place of $`2B`$, would be unsound for a bound $`B \gt 2`$ only if two rows
had computed CVaRs between $`B + 2`$ and $`2B`$ apart in the reverse of their exact order; Theorem 19
leaves room for that, but on levels $`(0, 1, 10^{18})`$, where $`B \approx 1110`$, the largest error
observed over 40,000 rows built to cancel was 202, so no test input reaches it.

The models in `ordinal.py` are not mutation tested, because each mutant would refit
cross-fitted SVMs and a run would take hours. They are covered by the scikit-learn checks, the
metamorphic tests and the tests of `test_ordinal.py`.

## Running the tests

From `tailsvm/python`, `pip install -e ".[dev]"` and `pytest` run the Python suite;
`python ../scripts/mutation.py core` and `python ../scripts/mutation.py certificate` rerun the
two mutation runs in a scratch copy (with mutmut 3 installed). From `tailsvm/rust`,
`cargo test --all-features` runs the Rust suite, `cargo test --release -- --ignored` the timing
gates, `cargo mutants --all-features -f src/risk.rs -f src/rankers.rs -f src/conformal.rs` the
mutation run, and `cargo +nightly fuzz run risk` a fuzz target. From the repository root,
`julia --project=tailsvm/julia -e "using Pkg; Pkg.test()"` runs the Julia suite. The vectors are
regenerated with `python tailsvm/scripts/make_vectors.py`, which also rewrites the Rust and Julia
copies.
