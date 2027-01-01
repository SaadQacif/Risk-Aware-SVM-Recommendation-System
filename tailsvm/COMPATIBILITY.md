# Versions and compatibility

tailsvm follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) with the rule it
gives for versions before 1.0: while the major version is 0, a minor release (0.2 to 0.3) may break
compatibility and a patch release (0.2.0 to 0.2.1) may not. Every breaking change is listed in
[`CHANGELOG.md`](CHANGELOG.md) and explained, with what to write instead, in
[`MIGRATION.md`](MIGRATION.md). Where it is practical, a name that is removed first raises a
`DeprecationWarning` for one minor release. The Python package and the Rust crate carry the same
version number and are released together.

## Public API and compatibility guarantees

The public API is what the documentation names: in Python, the names in `tailsvm.__all__`,
`tailsvm.CVaRSVM`, `tailsvm.cvar_svm.certify_exact` and `ExactCertificate`, and the documented
parameters and fitted attributes of the estimators, as listed in [`python/API.md`](python/API.md);
in Rust, every public item of the crate, as documented on docs.rs. Names that start with an
underscore and modules not listed there may change in any release.

The meaning of each result is covered too. A function's mathematical definition, its accepted
inputs, its errors and its guarantees are those of [`SPEC.md`](SPEC.md) for its version, and a
change to any of them is a breaking change. The exact floating point bits of a result are not
covered: a patch release may change the last bits of a value as long as the bound of Theorem 19,
or the guarantee stated for that function, still holds. The exact decisions (the conformal
threshold, the certificate and rankings with exact ties) are covered: for inputs that give the
same floating point CVaRs and scores, they do not change in a patch release. Fitted models depend
on the versions of NumPy, SciPy, scikit-learn and the solvers, and may differ in their last digits
across those versions. A model pickled with one version of tailsvm is not guaranteed to load in
another.

## Supported platforms

The Python package supports CPython 3.11 to 3.13 with NumPy 1.26, SciPy 1.11, scikit-learn 1.6
and, for `CVaRSVM`, CVXPY 1.5 or later, and CI tests these lowest versions as well as the latest
ones on Linux, Windows and macOS. A Python version is dropped no earlier than its end of life. The
Rust crate's minimum supported Rust version is 1.87, tested in CI; raising it is done in a minor
release. The Julia package, which is not released to the General registry, is tested with Julia
1.10 and the current release.
