# Audit of the repository, December 2026

This page records the scope and the methods of the final review of the study and of tailsvm 0.2.0
and 0.2.1, and the questions that remain open. Each statement points to the proof, test, script or
result that supports it.

## Scope of verification

**Mathematics.** Every result of [`docs/theory.md`](theory.md) was rechecked line by line,
assumptions and quantifiers included. Section 11 separates the guarantees that hold in exact
arithmetic from those that hold in IEEE binary64 arithmetic: Theorem 19 bounds the rounding error of
the CVaR kernel, Proposition 20 makes the conformal decision exact for the computed scores, and
Proposition 21 turns any solver output into proved bounds on the CVaR-SVM objective and on the
distance of the weights to the optimum. Section 12 states for each result whether it is known,
adapted or derived in this work, with the source. The proofs were checked by reading and by exact
computation in the tests; none is machine-checked.

**Defects of 0.2.0.** A third review found nine defects in 0.2.0, each reproduced and fixed
in 0.2.1 with a regression test. The main one: on levels $`(0, 1, 10^{18})`$ form (B) cancels, two
rows with exact CVaRs 1 and 0 both compute to 0, within the bound of Theorem 19, and the mean
then ranked them the wrong way; the CVaR ranker now returns the ranks of the exact pairs (the
corollary to Theorem 19). The others were an overflow in the square root of the exact
certificate, inputs at the edge of the contract (an infinite tolerance with infinite keys, an
$`\alpha`$ of a wider type below the binary64 range, a `float32` target, a subnormal or empty
input to the upper-tail CVaR, invalid inclusion probabilities) and an avoidable intermediate
overflow in the rounding bound.

**Defects found while preparing 0.2.1.** A fourth review found that the ranker on a grid,
`lexicographic(..., tol)`, could reverse two values more than `tol` apart, because the float
value of $`x/\tau + 1/2`$ can land exactly on an integer that the exact value is below; the cells
are now exact, computed in floating point only where the rounding error provably cannot cross an
integer (the corollary to Theorem 19). It also found that the rounding bound was itself a float
expression that could round below the bound it reports; it is now evaluated exactly and rounded
up. Benchmarking the exact CVaR ranker then showed that on rating-like data half the rows tie
at the lowest level and were all compared exactly, which made ranking 100,000 random rows twelve
times slower than in 0.2.0; a proved shortcut for rows whose exact CVaR is the lowest level
(the paragraph after the corollary) restores the speed of 0.2.0 with exact results.

**Defects found in the 0.2.1 candidate.** A further review of commit d3b96ad found five more,
each reproduced and fixed before the release. Julia computed a `Float32` row with `Float64`
levels partly in `Float32` but bounded it in `Float64`, so on levels $`(0, 1)`$ with the row
$`(0.1, 0.9)`$ in `Float32` the error was $`2.2 \times 10^{-9}`$ against a bound of $`7.8 \times 10^{-16}`$; every input is
now converted to one working type, the promotion of the argument types, before it is checked,
and the bound is that of the working type. For $`3Ku \ge 1`$, which `Float16` reaches at 683 levels,
$`\gamma_{3K}`$ is undefined and the bound became negative; it is now the spread, which always holds,
and `BigFloat` evaluates its bound with directed rounding and a constant proved for arithmetic
without subnormals (the Remark after Theorem 19). `upper_cvar` overflowed on three copies of
the largest float and returned 0 for $`(10^{308}, 1, -10^{308})`$ at $`\alpha = 1`$; it is now formed
exactly and rounded once. A long double $`C = 10^{-400}`$ passed the check $`C \gt 0`$ and became 0, so the
certificate bounded the objective with $`C = 0`$; parameters are now checked after their conversion.
`risk_floor` formed $`n + 1`$ in `int64` and in Julia's `Int`, where it overflows; it is now exact
for every $`n`$ and rounded once, with the same bits in the three languages. The theorems these
guarantees rest on are linked to their code and tests in
[`tailsvm/TRACEABILITY.md`](../tailsvm/TRACEABILITY.md).

**After the candidate's last review.** A review of commit ace86f4 found that Julia's conformal
threshold stored the calibration scores of all users in the type of the first user, so a score
given in a wider type could be rounded below the threshold that `keep` then compared it with,
which breaks Proposition 20 for mixed types; the scores are now held exactly or refused. It also
found Python entry points that raised errors other than the documented `ValueError` for inputs
that do not convert to numbers, and a step of the grid-cell proof that neglected terms of order
$`u^2`$; both are corrected, the proof now with explicit constants, and the behaviour of empty
candidate sets is stated in the specification.

**Boundary conditions of 0.2.2.** A review of 2 January 2027 examined inputs at the edge of the
conformal functions and the order gap, and its five findings are settled in 0.2.3; the three that
concern code have a regression test each. Julia's order gap multiplied a fixed-width integer before
it divided, so it could overflow. Python's `risk_floor` rounded the sample count to a float before
it tested for an integer. The documentation of the lower bound named the loss of recommending every
candidate where Proposition 9(d) has the loss at strictness 0, and distinct probabilities where the
floating-point condition is on distinct computed scores. The bound is now also available rounded
downwards, so that the returned float is itself a lower bound. Testing these cases showed in
addition that the float sum behind `risk_at_zero_` could exceed 1 by a rounding error; it is now
formed exactly and rounded once. The theorems and the conformal threshold are unaffected.

**Defects of 0.1.** The four defects of the review were reproduced on the code and fixed in Python,
Rust and Julia: CVaR ranking with 12-decimal ties, the direct and variational forms disagreeing
at $`10^{-200}`$, probability summaries leaving their ranges, and unchecked inputs to `keep` and
other functions. A fifth was found during the work: the conformal threshold was decided in
floating point, and on 812 targets placed on boundaries it chose a different threshold 318 times
([`tailsvm/scripts/rounding_study.py`](../tailsvm/scripts/rounding_study.py)). Each defect has a
regression test in [`test_regressions.py`](../tailsvm/python/tests/test_regressions.py) and is
listed in the [changelog](../tailsvm/CHANGELOG.md).

**Certificates.** `CVaRSVM.certify` evaluates the primal objective and a repaired, exactly
feasible dual point in rational arithmetic, independently of the solver. Tests show that
accurate fits are certified, that perturbed weights and arbitrary multipliers keep valid bounds,
and that a forged fit is refused and its proved radius covers its true distance to the optimum
([`test_certificate.py`](../tailsvm/python/tests/test_certificate.py)). No claim is made about the
intercept or the auxiliary variables.

**Consistency of the three implementations.** [`tailsvm/SPEC.md`](../tailsvm/SPEC.md) states the
shared contract and which functions each implementation provides. Python, Rust and Julia give
the same bits on all 84 CVaR vectors, the same threshold on all 25 conformal vectors and the
same ranks on the grid vectors, and Python and Rust the same exact CVaR ranks and the same
correctly rounded CVaRs; every expected value is computed independently in exact arithmetic. The Julia core computes
in the promotion of its argument types, to which it converts every input before the checks, and
is tested in `Float16`, `Float32`, `Float64`, `BigFloat` and `Rational{BigInt}` and in every
mixture of the three IEEE types.

**Tests.** The test layers and the mutation testing are described in
[`tailsvm/TESTING.md`](../tailsvm/TESTING.md). An independent oracle checks every float summary
against its exact rational value and its proved bound over magnitudes from $`10^{-323}`$ to
$`10^{300}`$. Every mutant that no test detects was read, and the data files in
[`tailsvm/mutation`](../tailsvm/mutation) give for each one its diff and either why it is
equivalent or why it survives; 28 of them are not shown equivalent, and each is
described there.

**Benchmarks.** [`tailsvm/BENCHMARKS.md`](../tailsvm/BENCHMARKS.md) gives latency distributions,
memory, allocations and thread scaling with the machine and software versions, separates kernels
from end-to-end workloads, and reports the spread between runs.

**Study.** Every step of the study was rerun from the pinned data. The MovieLens, Coat,
synthetic and baseline tables came out identical to the committed ones, except the wall-clock
seconds of the baseline fits, and the per-user tables are now written with a fixed gzip header so
that a rerun gives the same bytes. [`experiments/numerics_audit.py`](../experiments/numerics_audit.py)
then reran every step with the CVaR ties and the conformal test decided exactly, as tailsvm 0.2
decides them. Exact ties change 658 of 59,339 CVaR rankings and no reported number. The exact
conformal test changes 31 of 42,309 thresholds, each by one grid step, all on Jester; in its test
stage the mean exposure at $`\varepsilon = 0.10`$ becomes 0.0997 instead of 0.0996 and the upper
end of its range 0.1038 instead of 0.1036, and H3 holds either way
([Section 5 of the report](REPORT.md#5-limitations)). tailsvm 0.2.1 goes further and ranks by the
exact pairs of CVaR and mean. Rerun with that ranker, the audit gives every table and per-user file
of the MovieLens, Coat, synthetic and development steps byte for byte as committed: the exact
ranks differ from the study's in 2 of 29 MovieLens rankings and 1,912 of 48,160 synthetic ones,
never in a way that moves a reported top-10 value, and in none of the Coat or development
rankings. The preregistration, its deviations
(Section 6 of the report), the dataset digests, licences and seeds were checked against the code,
and the negative results (H1 against matrix factorisation, H2) are reported as they came out.

**Packages.** The wheel, the source archive and the crate of 0.2.1 were built from the
repository with timestamps from the commit, twice, giving the same bytes, and tested in clean
environments outside it: the full Python suite from the wheel and from the source archive, with
the lowest supported versions on Python 3.11 and with the locked environment on Python 3.13, and
the crate's tests with and without the `parallel` feature, and at Rust 1.87 with the committed
`Cargo.lock`. Version 0.2.1 is published on PyPI, on crates.io and as a GitHub release.

**Licence.** From version 0.2.2 the repository and the packages are under the Apache License 2.0 in
place of the MIT licence, which stays in force for 0.2.1 and earlier. The history was checked before
the change: every commit is the author's, and no file carries a notice of another project. Apart
from the licence header and the version number, the modules and tests of the Python package have the
same syntax trees as in 0.2.1, and the Rust and Julia sources are the same byte for byte, so the
results of this page hold for 0.2.2.
[`tailsvm/scripts/check_licence.py`](../tailsvm/scripts/check_licence.py) checks the licence text,
the credit in `NOTICE`, the metadata and the header of every source file, in the repository and in
each built archive.

**Commit identifiers.** On 2 January 2027 the LaTeX sources of the manuscript were removed from the
history of the repository, which holds the manuscript as `paper/main.pdf`. The commits from 27
December 2026 onwards, and with them the tag `tailsvm-v0.2.2`, therefore have new identifiers, while
their authors, dates and all other files are unchanged. Records written before that day keep the
identifier of their time. The mutation results of version 0.2.2 name a9aa9d1, 20e835d and 2490462,
which are now 518daf5, 2121204 and abeb5ae; those of the second, on `cvar_svm`, are still the
current ones. The crate 0.2.2 on crates.io names 362161a, which is now 3f9ceec, so a crate built
again from the tag differs from the published one in that entry of `.cargo_vcs_info.json`.

## Limitations and open questions

The proofs have been checked by reading and by exact computation on test cases, not by a proof
assistant. A machine-checked proof of Theorem 19, its corollary and Proposition 21 would establish
the encoded statements under their formalised assumptions. It would not by itself establish that the
three implementations conform to those statements, that a compiler, a library or a processor
respects the arithmetic model, or that the modelling assumptions hold in an application.

The floating point guarantees assume IEEE binary64 with rounding to nearest, no fused
multiply-add and sums taken in order. The Python implementation gets ordered sums from
`numpy.cumsum`, which NumPy computes sequentially; a NumPy that changed this would keep the
results within the bound of Theorem 19 only if the order of the sums stayed fixed, and the bitwise
tests against Rust would detect the change. Platforms with extended-precision intermediates are
not supported.

The conformal decision is exact for the scores $`\mathrm{fl}(1 - p)`$ that the library computes, not
for the real numbers $`1 - p`$; the guarantee of Theorem 7 needs exchangeable users, which the
library cannot verify, and it covers the observed loss, which the study's own analysis (Section 6 of
the theory and Section 3.5 of the report) shows can lie well below the catalogue risk when users
choose what they rate. The ordinal models have no finite-sample calibration guarantee, and
`ordinal.py` is not mutation tested, because each mutant would refit cross-fitted SVMs; nor is the
Julia code. The exact certificate costs $`O(nd)`$ rational operations whose sizes grow with the
inputs, so it is practical for checking a model, not for large data.

The benchmarks come from one shared virtual machine, where two runs differed by up to about a
factor of 1.5, and the Julia benchmark runs only in CI, on another machine. The more than linear speedup of the parallel batch reported for 0.2.0 at a million
rows did not recur on the machine of the 0.2.1 figures, where every speedup is below the number
of threads.

The repository is public. The release workflow attests the build provenance of each file and
attaches bills of materials, and the wheel, the source archive and the crate rebuild to the same
bytes from the same commit; the Python environment and the Rust dependencies are locked and
watched by Dependabot. Private vulnerability reporting is not yet turned on in the repository
settings, so SECURITY.md also gives the maintainer's profile as a contact. The Rust crate is
published on crates.io and the Python package on PyPI; the Julia package is not registered.

In the study, the confirmatory test of H2 is restricted to one dataset of 943 users, the official
MovieLens folds overlap, and the other limitations of
[Section 5 of the report](REPORT.md#5-limitations) stand. The study code in `src/rasvm` keeps its
12-decimal CVaR ties and its floating point conformal test, so that it is the code that produced the
reported results; the audit above shows that the exact decisions give the same reported numbers. The
empirical evidence concerns recommender systems only; [`tailsvm/FINANCE.md`](../tailsvm/FINANCE.md)
examines the applicability of the mathematical guarantees to finance.
