# Releasing

Releases are made by the maintainer from a tag, and every upload is a step the maintainer takes.
The steps for version X.Y.Z are these.

First, bump the version in `python/pyproject.toml`, `python/src/tailsvm/__init__.py`,
`rust/Cargo.toml`, `julia/Project.toml` and `../CITATION.cff`, date its section of `CHANGELOG.md`,
regenerate `python/API.md` with `python scripts/api_docs.py` and check with
`python scripts/check_versions.py` and `python scripts/check_licence.py`. Merge this on `main` and
wait for CI to pass.

Second, push the tag `tailsvm-vX.Y.Z`. The release workflow checks that every version agrees with
the tag, builds the wheel, the source archive, the crate and the paper with a fixed
`SOURCE_DATE_EPOCH`, checks that each archive carries `LICENSE`, `NOTICE` and the header of every
source file, installs and tests each built file outside the repository, writes `SHA256SUMS` and,
once the repository is public, attests the build provenance of each file. Its artifact holds the
files to publish.

Third, download that artifact, check the files against `SHA256SUMS`, create the GitHub release
from the tag with the files attached, and publish the crate.

```bash
cd rust && cargo publish --locked --dry-run && cargo publish --locked
```

`cargo publish` packages the crate again from the tagged source with the committed `Cargo.lock`.
The release workflow builds it reproducibly, so `cargo package --locked` followed by
`sha256sum target/package/tailsvm-X.Y.Z.crate` should print the checksum in `SHA256SUMS`; if it
does not, the toolchain differs from the workflow's, and the attached crate is the reference.
Clone on Linux or keep the repository's LF line endings (its `.gitattributes` does this), so that
the published crate has the bytes of the attached one. The upload to crates.io needs a token from
crates.io and cannot be undone: a crate version can be yanked but not deleted.

Fourth, upload the Python files to PyPI with the [`pypi` workflow](../.github/workflows/pypi.yml),
which downloads the wheel and the source archive from the published GitHub release, checks them
against the release's `SHA256SUMS` and with `twine check --strict`, and uploads them by trusted
publishing, so no token is kept anywhere and the index holds the bytes of the release. Before the
first upload to each index, add a pending trusted publisher there (on
[TestPyPI](https://test.pypi.org/manage/account/publishing/) and on
[PyPI](https://pypi.org/manage/account/publishing/)) for the project `tailsvm`, the owner
`SaadQacif`, the repository `Risk-Aware-SVM-Recommendation-System`, the workflow `pypi.yml` and
the environment `testpypi` or `pypi`, and create the two environments under the repository's
Settings, Environments, with the maintainer as a required reviewer. Then run the workflow with
the index `testpypi`, install from TestPyPI in a fresh environment and run the tests,

```bash
python -m venv /tmp/t && /tmp/t/bin/pip install -i https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ "tailsvm==X.Y.Z"
/tmp/t/bin/python -c "import tailsvm; print(tailsvm.__version__)"
```

and only then run it with the index `pypi`. The READMEs, the one inside the wheel included, give
`pip install tailsvm==X.Y.Z` as the way to install, so this step belongs to the same release as
the tag and the crate, and the version is complete once all three are published. An upload to either index cannot be undone: a version
can be yanked, but its file names can never be uploaded again. The Julia package is not
registered; it installs from this repository at the tag.
