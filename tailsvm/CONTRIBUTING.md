# Contributing to tailsvm

Contributions are welcome as issues and pull requests on the
[repository](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System). A report of a
wrong result is the most useful contribution: give the input, the output, the version and the
value you expected, and say how you know the expected value (a proof, an exact computation or
another implementation).

## Contribution and verification requirements

A change to what a function computes starts in the specification. Update
[`SPEC.md`](SPEC.md) and, where the change touches a theorem, [`docs/theory.md`](../docs/theory.md)
with its proof, then change the Python, Rust and Julia implementations together, regenerate the
shared vectors with [`scripts/make_vectors.py`](scripts/make_vectors.py), whose expected values must
come from exact arithmetic and not from one of the implementations, and add a regression test
that fails on the old code. A fixed defect gets an entry under Fixed in
[`CHANGELOG.md`](CHANGELOG.md), and a breaking change an entry in [`MIGRATION.md`](MIGRATION.md).

Every pull request must pass the CI workflow: tests on Linux, Windows and macOS, lints, types,
coverage of at least 90% in Python and Rust, the dependency audits and the fuzz targets. For a
change to `risk`, `rankers`, `conformal` or `cvar_svm`, also run the mutation tests described in
[`TESTING.md`](TESTING.md) and read every new surviving mutant; a survivor that changes a result is
a missing test. Tests use synthetic data only, and no dataset, trained model or file derived from
a dataset is ever committed. Python follows ruff and mypy as configured in
`python/pyproject.toml`, Rust follows `cargo fmt` and clippy with warnings as errors, and the
documentation is prose with maths that renders on GitHub (inline as $`...`$, display in `math`
blocks).

New dependencies need a reason. The Python package depends on NumPy, SciPy and scikit-learn, with
CVXPY optional, and the Rust crate on `num-bigint`, `num-rational` and `num-traits`, with `rayon`
optional; a new one must be widely used, maintained and pass the audits.

## Governance

tailsvm is maintained by Saad Qacif, who reviews and merges pull requests, decides the scope of
the library and makes releases. Decisions are taken in the open on issues and pull requests, and a
decision that changes the specification or a guarantee is recorded in the pull request that makes
it. The library's scope is risk-aware learning with stated guarantees: a method is added when its
guarantee can be stated, proved or cited, and tested. If more maintainers join, this section will
say how they are appointed and how disagreements are settled.

Contributions are accepted under the [Apache License 2.0](../LICENSE) of the project, as Section 5
of the licence says. By opening a pull request you confirm that you wrote the contribution or have
the right to submit it under that licence. A new source file starts with the two lines of the
others, the copyright and `SPDX-License-Identifier: Apache-2.0`, which
[`scripts/check_licence.py`](scripts/check_licence.py) checks in CI, and code taken from another
project needs a compatible licence, its own notices kept and a mention in the pull request.
