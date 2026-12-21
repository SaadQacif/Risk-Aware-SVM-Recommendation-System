"""Download archives, extract only the pinned files, and check every digest."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from .registry import DATASETS, Archive, Dataset

_CHUNK = 1 << 20


class DataIntegrityError(RuntimeError):
    """A dataset file is missing, unsafe to extract, or has the wrong digest."""


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _get(name: str | Dataset) -> Dataset:
    if isinstance(name, Dataset):
        return name
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}") from None


def _is_unsafe(info: zipfile.ZipInfo) -> str | None:
    """Return a reason if a member must not be extracted, else None."""
    name = info.filename.replace("\\", "/")
    p = PurePosixPath(name)
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        return "absolute path"
    if ".." in p.parts:
        return "path climbs out of the target folder"
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        return "symbolic link"
    return None


def _members_by_basename(zf: zipfile.ZipFile) -> dict[str, list[zipfile.ZipInfo]]:
    out: dict[str, list[zipfile.ZipInfo]] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        base = PurePosixPath(info.filename.replace("\\", "/")).name
        out.setdefault(base, []).append(info)
    return out


def extract_archive(zip_path: str | os.PathLike, archive: Archive, dest: str | os.PathLike) -> None:
    """Extract the pinned files of one archive into `dest` (flat), checking each digest.

    Other members are ignored. A file is moved into place only after its digest matches, so a
    failed run never leaves a wrong file behind.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        by_base = _members_by_basename(zf)
        for base, expected in archive.files.items():
            found = by_base.get(base, [])
            if len(found) != 1:
                raise DataIntegrityError(
                    f"{archive.url}: expected exactly one member named {base!r}, found {len(found)}"
                )
            info = found[0]
            reason = _is_unsafe(info)
            if reason:
                raise DataIntegrityError(f"{archive.url}: refusing {info.filename!r} ({reason})")
            fd, tmp = tempfile.mkstemp(dir=dest, prefix=".part-")
            try:
                with os.fdopen(fd, "wb") as out, zf.open(info) as src:
                    shutil.copyfileobj(src, out, _CHUNK)
                got = sha256_file(tmp)
                if got != expected:
                    raise DataIntegrityError(
                        f"{base}: sha256 {got} does not match pinned {expected}"
                    )
                os.replace(tmp, dest / base)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)


def verify(root: str | os.PathLike, name: str | Dataset) -> list[str]:
    """Return a list of problems (empty if every pinned file is present and matches)."""
    ds = _get(name)
    folder = Path(root) / ds.subdir
    problems = []
    for base, expected in ds.files.items():
        path = folder / base
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif (got := sha256_file(path)) != expected:
            problems.append(f"digest mismatch: {path} ({got})")
    return problems


def ensure(root: str | os.PathLike, name: str | Dataset) -> Path:
    """Return the dataset folder, or raise if anything is missing or altered."""
    ds = _get(name)
    problems = verify(root, ds)
    if problems:
        raise DataIntegrityError(
            f"{ds.name} is not ready under {root}:\n  "
            + "\n  ".join(problems)
            + f"\nRun: python -m rasvm.data fetch {ds.name} --root {root}"
        )
    return Path(root) / ds.subdir


def _download(url: str, path: Path, timeout: float = 120.0, tries: int = 3) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "rasvm-data/0.0"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(path, "wb") as out:
                shutil.copyfileobj(resp, out, _CHUNK)
            return
        except OSError as e:  # URLError and timeouts are OSError subclasses
            if attempt == tries:
                raise DataIntegrityError(f"could not download {url}: {e}") from e
            time.sleep(5 * attempt)


def archive_filename(archive: Archive) -> str:
    """File name of an archive as served, e.g. 'ml-100k.zip'."""
    return PurePosixPath(urllib.parse.urlsplit(archive.url).path).name


def fetch(
    root: str | os.PathLike, name: str | Dataset, archives: str | os.PathLike | None = None
) -> Path:
    """Install the pinned files under `root`.

    Archives are downloaded unless `archives` names a folder that already holds them under their
    served file names (useful where Python's TLS setup cannot reach a host but curl or a browser
    can). Either way every extracted file is checked against its pinned digest.
    """
    ds = _get(name)
    dest = Path(root) / ds.subdir
    if not verify(root, ds):
        return dest
    with tempfile.TemporaryDirectory() as tmp:
        for archive in ds.archives:
            fname = archive_filename(archive)
            if archives is not None:
                zpath = Path(archives) / fname
                if not zpath.is_file():
                    raise DataIntegrityError(f"{zpath} not found")
            else:
                zpath = Path(tmp) / fname
                _download(archive.url, zpath)
            extract_archive(zpath, archive, dest)
    return ensure(root, ds)


def install_from_dir(src: str | os.PathLike, root: str | os.PathLike, name: str | Dataset) -> Path:
    """Install the pinned files from a local folder that already holds them (any layout)."""
    ds = _get(name)
    src = Path(src)
    dest = Path(root) / ds.subdir
    dest.mkdir(parents=True, exist_ok=True)
    index: dict[str, list[Path]] = {}
    for p in src.rglob("*"):
        if p.is_file() and not p.is_symlink():
            index.setdefault(p.name, []).append(p)
    for base, expected in ds.files.items():
        matches = [p for p in index.get(base, []) if sha256_file(p) == expected]
        if not matches:
            raise DataIntegrityError(f"no file named {base!r} with the pinned digest under {src}")
        shutil.copyfile(matches[0], dest / base)
    return ensure(root, ds)


def names(datasets: Iterable[str] | None = None) -> list[str]:
    return sorted(DATASETS) if not datasets else [_get(n).name for n in datasets]
