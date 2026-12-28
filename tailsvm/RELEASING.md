# Releasing

Releases are made by the maintainer from a tag. Nothing is published from CI. The steps for
version X.Y.Z are these.

First, bump the version in `python/pyproject.toml`, `python/src/tailsvm/__init__.py`,
`rust/Cargo.toml`, `julia/Project.toml` and `../CITATION.cff`, date its section of
`CHANGELOG.md`, regenerate `python/API.md` with `python scripts/api_docs.py` and check with
`python scripts/check_versions.py`. Merge this on `main` and wait for CI to pass.

Second, push the tag `tailsvm-vX.Y.Z`. The release workflow checks that every version agrees with
the tag, builds the wheel, the source archive, the crate and the paper with a fixed
`SOURCE_DATE_EPOCH`, installs and tests each built file outside the repository, writes
`SHA256SUMS` and, once the repository is public, attests the build provenance of each file. Its
artifact holds the files to publish.

Third, download that artifact, check the files against `SHA256SUMS`, create the GitHub release
from the tag with the files attached, and publish:

```bash
python -m twine check tailsvm-X.Y.Z-py3-none-any.whl tailsvm-X.Y.Z.tar.gz
python -m twine upload tailsvm-X.Y.Z-py3-none-any.whl tailsvm-X.Y.Z.tar.gz
cd rust && cargo publish --dry-run && cargo publish
```

`cargo publish` packages the crate again from the tagged source. The release workflow builds it
reproducibly, so `cargo package` followed by `sha256sum target/package/tailsvm-X.Y.Z.crate`
should print the checksum in `SHA256SUMS`; if it does not, the toolchain or the dependency
versions that Cargo resolved differ from the workflow's, and the attached crate is the reference. `--locked` is not used because the repository does not commit a `Cargo.lock` for the library. The upload to PyPI needs an API
token or a trusted publisher configured for the project, and the one to crates.io a token from
crates.io. Publishing cannot be undone: PyPI never accepts the same file name twice, and a crate
version can be yanked but not deleted. The Julia package is not registered.
