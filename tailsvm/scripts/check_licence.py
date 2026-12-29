# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Check that the repository and the built files carry the licence and the credit notice.

In the repository: LICENSE at the root and in each package is the official text of the Apache
License 2.0, the four copies of NOTICE are the same and name the copyright holder, the metadata
of the packages and CITATION.cff give Apache-2.0, and every Python, Rust and Julia source file of
the library starts with the copyright line and the SPDX identifier. In each archive given as an
argument, a wheel, a source archive or a crate: the same LICENSE and NOTICE, the metadata of the
package, and the header of every source file.

Usage: python tailsvm/scripts/check_licence.py [archive ...]
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
PLACES = [".", "tailsvm/python", "tailsvm/rust", "tailsvm/julia"]
SPDX = "Apache-2.0"
HOLDER = "Copyright 2026 Saad Qacif"
# SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt
OFFICIAL = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
COMMENT = {".py": "#", ".jl": "#", ".rs": "//"}


def has_header(name: str, data: bytes) -> bool:
    c = COMMENT[PurePosixPath(name).suffix]
    lines = data.decode("utf-8").splitlines()[:2]
    return lines == [f"{c} {HOLDER}", f"{c} SPDX-License-Identifier: {SPDX}"]


def missing_headers(files: dict[str, bytes]) -> list[str]:
    sources = {n: d for n, d in files.items() if PurePosixPath(n).suffix in COMMENT}
    if not sources:
        return ["no source file found"]
    return [f"{n}: no licence header" for n, d in sources.items() if not has_header(n, d)]


def check_repository() -> list[str]:
    out = []
    notice = (REPO / "NOTICE").read_bytes()
    if HOLDER not in notice.decode("utf-8").splitlines():
        out.append(f"NOTICE has no line '{HOLDER}'")
    for place in PLACES:
        if hashlib.sha256((REPO / place / "LICENSE").read_bytes()).hexdigest() != OFFICIAL:
            out.append(f"{place}/LICENSE is not the official Apache License 2.0")
        if (REPO / place / "NOTICE").read_bytes() != notice:
            out.append(f"{place}/NOTICE differs from the one at the root")
    study = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    python = tomllib.loads((REPO / "tailsvm/python/pyproject.toml").read_text(encoding="utf-8"))
    rust = tomllib.loads((REPO / "tailsvm/rust/Cargo.toml").read_text(encoding="utf-8"))
    citation = re.search(r"^license: (\S+)$", (REPO / "CITATION.cff").read_text(encoding="utf-8"),
                         flags=re.MULTILINE)  # fmt: skip
    found = {"pyproject.toml": study["license"],
             "tailsvm/python/pyproject.toml": python["project"]["license"],
             "tailsvm/rust/Cargo.toml": rust["package"]["license"],
             "CITATION.cff": citation.group(1) if citation else "missing"}  # fmt: skip
    out += [f"{name} gives the licence {value}" for name, value in found.items() if value != SPDX]
    listed = subprocess.run(["git", "ls-files", "-z", "tailsvm"], cwd=REPO, capture_output=True,
                            text=True, check=True).stdout.split("\0")  # fmt: skip
    files = {n: (REPO / n).read_bytes() for n in listed if PurePosixPath(n).suffix in COMMENT}
    return out + missing_headers(files)


def read_archive(path: Path) -> dict[str, bytes]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    with tarfile.open(path, "r:gz") as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def check_archive(path: Path) -> list[str]:
    files = read_archive(path)
    root = min(files).split("/")[0]
    if path.suffix == ".whl":
        info = next(n.split("/")[0] for n in files if n.endswith(".dist-info/METADATA"))
        texts, metadata = f"{info}/licenses/", f"{info}/METADATA"
    elif path.suffix == ".crate":
        texts, metadata = f"{root}/", f"{root}/Cargo.toml"
    else:
        texts, metadata = f"{root}/", f"{root}/PKG-INFO"
    out = [f"{name} is missing or differs from the repository's" for name in ("LICENSE", "NOTICE")
           if files.get(texts + name) != (REPO / name).read_bytes()]  # fmt: skip
    lines = files[metadata].decode("utf-8").splitlines()
    if path.suffix == ".crate":
        wanted = [f'license = "{SPDX}"']
    else:
        wanted = [f"License-Expression: {SPDX}", "License-File: LICENSE", "License-File: NOTICE"]
    out += [f"{metadata} has no line '{line}'" for line in wanted if line not in lines]
    # setuptools adds a setup.cfg but no source file, so every source here is one of the library's
    return [f"{path.name}: {message}" for message in out + missing_headers(files)]


def main(argv: list[str]) -> int:
    problems = check_repository()
    for name in argv[1:]:
        problems += check_archive(Path(name))
    if problems:
        print("\n".join(problems))
        return 1
    print(f"licence {SPDX}: the repository and {len(argv) - 1} archives carry it with the notice")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
