# Security policy

## Supported versions

Security fixes are made for the latest release of tailsvm, on crates.io and on the GitHub
releases page, currently the 0.2 series. Earlier versions are not updated.

## Reporting a vulnerability

Please report a vulnerability privately, through the repository's
[security advisories](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/security/advisories/new),
and not in a public issue. Say which version and function are affected and how to reproduce the
problem. The maintainer will confirm the report, say how it will be handled and credit you in the
fix unless you prefer otherwise.

## Scope

tailsvm computes on arrays that the caller passes in and opens no network connection. The dataset
readers in `tailsvm.datasets` read files that the user has downloaded. Two uses need care. A
fitted model is saved with `pickle`, like any scikit-learn estimator, and unpickling runs code, so
never load a model from a source you do not trust. Results from inputs outside the documented
contract are not covered by the guarantees in [`tailsvm/SPEC.md`](tailsvm/SPEC.md); the
library rejects such inputs where it can, and an input that it accepts but then mishandles, such
as one that makes it hang, crash or return a value outside the documented range, is a bug worth
reporting through the same channel.

The dependencies are audited on every change by `pip-audit` and `cargo audit`, and the release
workflow builds the packages from the tagged source and records their checksums.
