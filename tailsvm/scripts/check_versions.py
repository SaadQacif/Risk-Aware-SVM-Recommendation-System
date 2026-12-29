# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Check that the Python package, its module, the Rust crate, the Julia package and CITATION.cff
carry one version, that the changelog has a section for it (or an Unreleased section), and, given
a release tag, that the tag names it.

Usage: python tailsvm/scripts/check_versions.py [tag]
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def versions() -> dict[str, str]:
    py = tomllib.loads((ROOT / "python" / "pyproject.toml").read_text())["project"]["version"]
    rs = tomllib.loads((ROOT / "rust" / "Cargo.toml").read_text())["package"]["version"]
    jl = tomllib.loads((ROOT / "julia" / "Project.toml").read_text())["version"]
    init = (ROOT / "python" / "src" / "tailsvm" / "__init__.py").read_text()
    match = re.search(r'^__version__ = "([^"]+)"$', init, flags=re.MULTILINE)
    module = match.group(1) if match else "missing"
    cff = (ROOT.parent / "CITATION.cff").read_text()
    match = re.search(r"^version: (\S+)$", cff, flags=re.MULTILINE)
    citation = match.group(1) if match else "missing"
    return {"python": py, "python module": module, "rust": rs, "julia": jl, "citation": citation}


def main(argv: list[str]) -> int:
    found = versions()
    if len(set(found.values())) != 1:
        print(f"versions differ: {found}")
        return 1
    version = found["python"]
    changelog = (ROOT / "CHANGELOG.md").read_text()
    headings = re.findall(r"^## (.+)$", changelog, flags=re.MULTILINE)
    if version not in headings and "Unreleased" not in headings:
        print(f"CHANGELOG.md has no section for {version}")
        return 1
    if len(argv) > 1:
        tag = argv[1]
        if tag != f"tailsvm-v{version}":
            print(f"tag {tag} does not match version {version}")
            return 1
        if version not in headings:
            print(f"a release needs a CHANGELOG.md section headed '## {version}'")
            return 1
    print(f"tailsvm {version}: Python, Rust and Julia agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
