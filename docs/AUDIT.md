# Audit of the repository, December 2026

This page records what was checked in the final review of the study and of tailsvm 0.2.0 and 0.2.1, how it
was checked, and what remains open. Each statement points to the proof, test, script or result
that supports it.

## What was checked

**Mathematics.** Every result of [`docs/theory.md`](theory.md) was rechecked line by line,
assumptions and quantifiers included. Section 11 separates the guarantees that hold in exact
arithmetic from those that hold in IEEE binary64 arithmetic: Theorem 19 bounds the rounding error
of the CVaR kernel, Proposition 20 makes the conformal decision exact for the computed scores,
and Proposition 21 turns any solver output into proved bounds on the CVaR-SVM objective and on
the distance of the weights to the optimum. Section 12 says for each result whether it is known,
adapted or ours, with the source. The proofs were checked by reading and by exact computation in
the tests; none is machine-checked.

**Defects of 0.2.0.** A third review found nine defects in 0.2.0, each reproduced and fixed
in 0.2.1 with a regression test. The main one: on levels $`(0, 1, 10^{18})`$ form (B) cancels, two
rows with exact CVaRs 1 and 0 both compute to 0, within the bound of Theorem 19, and the mean
then ranked them the wrong way; the CVaR ranker now returns the ranks of the exact pairs (the
corollary to Theorem 19). The others were an overflow in the square root of the exact
certificate, inputs at the edge of the contract (an infinite tolerance with infinite keys, an
$`\alpha`$ of a wider type below the binary64 range, a `float32` target, a subnormal or empty
input to the upper-tail CVaR, invalid inclusion probabilities) and an avoidable intermediate
overflow in the rounding bound.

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
shared contract. Python, Rust and Julia give the same bits on all 84 CVaR vectors and the same
threshold on all 25 conformal vectors, whose expected values are computed independently in exact
arithmetic. The Julia core keeps the number type of its arguments and is tested in `Float32`,
`Float64`, `BigFloat` and `Rational{BigInt}`.

**Tests.** The test layers and the mutation testing are described in
[`tailsvm/TESTING.md`](../tailsvm/TESTING.md): of the mutants that no test detects, every one was
read, and each either changes only the text of an error message or is equivalent to the code it
replaces, for a reason stated there.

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
exact pairs of CVaR and mean; the study's audit compares with the exact ties of 0.2.0 and has not
been rerun with that ranker. The preregistration, its deviations
(Section 6 of the report), the dataset digests, licences and seeds were checked against the code,
and the negative results (H1 against matrix factorisation, H2) are reported as they came out.

**Packages.** The wheel, the source archive and the crate of 0.2.0 were built from the repository
and tested in clean environments outside it: the full Python suite from the wheel (Python 3.12)
and from the source archive (Python 3.13), the README example from a minimal install
(Python 3.11, no optional dependencies), and the crate's tests with and without the `parallel`
feature, and at Rust 1.87. The name `tailsvm` was free on crates.io when checked, and 0.2.0 is published there.
Nothing has been published.

## What remains open

The proofs have been checked by reading and by exact computation on test cases, not by a proof
assistant. A formal proof of Theorem 19 and Proposition 21 would remove the remaining doubt.

The floating point guarantees assume IEEE binary64 with rounding to nearest, no fused
multiply-add and sums taken in order. The Python implementation gets ordered sums from
`numpy.cumsum`, which NumPy computes sequentially; a NumPy that changed this would keep the
results within the bound of Theorem 19 only if the order of the sums stayed fixed, and the bitwise
tests against Rust would detect the change. Platforms with extended-precision intermediates are
not supported.

The conformal decision is exact for the scores $`\mathrm{fl}(1 - p)`$ that the library computes,
not for the real numbers $`1 - p`$; the guarantee of Theorem 7 needs exchangeable users, which
the study's own analysis (Section 6 of the theory and Section 3.5 of the report) shows can fail
when users choose what they rate. The ordinal models have no finite-sample calibration guarantee,
and `ordinal.py` is not mutation tested, because each mutant would refit cross-fitted SVMs; nor is
the Julia code. The exact certificate costs $`O(nd)`$ rational operations whose sizes grow with the
inputs, so it is practical for checking a model, not for large data.

The benchmarks come from one shared virtual machine, where two runs differed by up to about a
factor of 1.5; the Julia benchmark runs only in CI, on another machine; and the more than linear
speedup of the parallel batch at a million rows is not explained.

The repository is public, and the release workflow attests the build provenance of each file.
Private vulnerability reporting is not yet turned on in the repository settings, so the advisory
link in SECURITY.md works only once it is. The source archive is not byte-reproducible, because it
records file times, and the crate is reproducible only when Cargo resolves the same dependency
versions, since `Cargo.lock` is not committed. The Rust crate is published on crates.io; the
Python package is distributed as files of the GitHub release rather than through PyPI, and the
Julia package is not registered.

In the study, H2 rests on one dataset of 943 users, the official MovieLens folds overlap, and the
other limitations of [Section 5 of the report](REPORT.md#5-limitations) stand. The study code in
`src/rasvm` keeps its 12-decimal CVaR ties and its floating point conformal test, so that it is
the code that produced the reported results; the audit above shows that the exact decisions give
the same reported numbers. The evidence is about recommender systems only;
[`tailsvm/FINANCE.md`](../tailsvm/FINANCE.md) says what would and would not carry over to finance.
