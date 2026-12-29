# Copyright 2026 Saad Qacif
# SPDX-License-Identifier: Apache-2.0
"""Rewrite a source archive so that it depends only on the files in it.

setuptools records the build time for the directories and the files it writes (PKG-INFO and
the egg-info), so two builds of the same commit differ. This rewrites the archive in place
with the members sorted by name, every time set to SOURCE_DATE_EPOCH, owners cleared, modes
normalised to 0644 or 0755, and a gzip header with no time or name. The files themselves are
unchanged. Usage: SOURCE_DATE_EPOCH=... python normalize_sdist.py dist/tailsvm-X.Y.Z.tar.gz
"""

import gzip
import io
import os
import sys
import tarfile


def normalize(path: str, epoch: int) -> None:
    with tarfile.open(path, "r:gz") as src:
        members = sorted(src.getmembers(), key=lambda m: m.name)
        data = {m.name: src.extractfile(m).read() for m in members if m.isfile()}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as out:
        for m in members:
            if not (m.isfile() or m.isdir()):
                raise SystemExit(f"unexpected member type: {m.name}")
            m.mtime = epoch
            m.uid = m.gid = 0
            m.uname = m.gname = ""
            m.pax_headers = {}
            m.mode = 0o755 if m.isdir() or m.mode & 0o111 else 0o644
            out.addfile(m, io.BytesIO(data[m.name]) if m.isfile() else None)
    with open(path, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz:
        gz.write(buf.getvalue())


if __name__ == "__main__":
    normalize(sys.argv[1], int(os.environ["SOURCE_DATE_EPOCH"]))
