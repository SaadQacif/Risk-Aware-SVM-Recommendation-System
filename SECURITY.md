# Security policy

## Supported versions

Security fixes are made for the latest release of tailsvm, on crates.io and on the GitHub
releases page, currently the 0.2 series. Earlier versions are not updated. While the version is
below 1.0, a minor release (0.3, 0.4) may change the interface; every such change is listed in
the changelog, and a function or argument that is to be removed is first kept for one minor
release with a `DeprecationWarning` in Python and `#[deprecated]` in Rust, unless keeping it
would leave a wrong result in place. A patch release (0.2.1) changes no interface; it may change
results only where the earlier result was wrong, and the changelog then says which and why.

## Reporting a vulnerability

Please report a vulnerability privately and not in a public issue: through the repository's
[security advisories](https://github.com/SaadQacif/Risk-Aware-SVM-Recommendation-System/security/advisories/new)
once private reporting is enabled there, and until then by contacting the maintainer through
the GitHub profile of [SaadQacif](https://github.com/SaadQacif). Say which version and function are affected and how to reproduce the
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

The dependencies are audited on every change by `pip-audit` and `cargo audit`, and Dependabot
proposes updates to the pinned actions and the two lock files every week, each tested by the
full CI before it can be merged. The release workflow builds the packages from the tagged source
with timestamps taken from the commit, so a rebuild gives the same bytes, and attaches SHA256
checksums, CycloneDX bills of materials and a signed build provenance attestation for every
file. To check a downloaded file, compare its checksum with `SHA256SUMS` and run
`gh attestation verify <file> --repo SaadQacif/Risk-Aware-SVM-Recommendation-System`.
