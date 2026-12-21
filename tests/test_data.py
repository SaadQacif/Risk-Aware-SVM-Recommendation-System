import hashlib
import os
import re
import stat
import zipfile
from pathlib import Path

import pytest

from rasvm.data import DATASETS, Archive, DataIntegrityError, Dataset, sha256_file, verify
from rasvm.data.__main__ import main
from rasvm.data.store import _is_unsafe, ensure, extract_archive, install_from_dir


def h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def toy_dataset(files: dict[str, bytes]) -> Dataset:
    return Dataset(
        name="toy",
        subdir="toy",
        archives=(
            Archive(
                url="https://example.invalid/toy.zip", files={k: h(v) for k, v in files.items()}
            ),
        ),
        terms="test",
    )


# --- registry -------------------------------------------------------------------------------


def test_registry_digests_are_sha256_hex():
    for ds in DATASETS.values():
        for base, digest in ds.files.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (ds.name, base)


def test_registry_urls_are_https():
    for ds in DATASETS.values():
        for a in ds.archives:
            assert a.url.startswith("https://")


def test_ml100k_lists_every_official_fold():
    files = DATASETS["ml-100k"].files
    for k in range(1, 6):
        assert f"u{k}.base" in files and f"u{k}.test" in files
    for s in "ab":
        assert f"u{s}.base" in files and f"u{s}.test" in files
    assert {"u.data", "u.item", "u.user", "u.genre"} <= set(files)
    assert len(files) == 23


def test_jester_lists_three_files():
    assert sorted(DATASETS["jester-1"].files) == [f"jester-data-{k}.xls" for k in (1, 2, 3)]


def test_no_digest_is_reused():
    digests = [d for ds in DATASETS.values() for d in ds.files.values()]
    assert len(digests) == len(set(digests))


# --- hashing --------------------------------------------------------------------------------


def test_sha256_file_matches_hashlib(tmp_path):
    data = os.urandom(3 * (1 << 20) + 17)  # spans several read chunks
    p = tmp_path / "f.bin"
    p.write_bytes(data)
    assert sha256_file(p) == h(data)


# --- extraction -----------------------------------------------------------------------------


def test_extract_ok_ignores_extras_and_nested_layout(tmp_path):
    files = {"a.txt": b"alpha", "b.txt": b"beta"}
    ds = toy_dataset(files)
    z = make_zip(tmp_path / "t.zip", {"top/a.txt": b"alpha", "top/sub/b.txt": b"beta", "x": b"!"})
    extract_archive(z, ds.archives[0], tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.txt", "b.txt"]
    assert (tmp_path / "out" / "a.txt").read_bytes() == b"alpha"


def test_extract_wrong_digest_leaves_nothing(tmp_path):
    ds = toy_dataset({"a.txt": b"alpha"})
    z = make_zip(tmp_path / "t.zip", {"a.txt": b"tampered"})
    with pytest.raises(DataIntegrityError, match="does not match"):
        extract_archive(z, ds.archives[0], tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_extract_missing_member(tmp_path):
    ds = toy_dataset({"a.txt": b"alpha"})
    z = make_zip(tmp_path / "t.zip", {"other.txt": b"alpha"})
    with pytest.raises(DataIntegrityError, match="found 0"):
        extract_archive(z, ds.archives[0], tmp_path / "out")


def test_extract_ambiguous_member(tmp_path):
    ds = toy_dataset({"a.txt": b"alpha"})
    z = make_zip(tmp_path / "t.zip", {"x/a.txt": b"alpha", "y/a.txt": b"alpha"})
    with pytest.raises(DataIntegrityError, match="found 2"):
        extract_archive(z, ds.archives[0], tmp_path / "out")


@pytest.mark.parametrize(
    "name", ["../a.txt", "/etc/a.txt", "C:/a.txt", "x/../../a.txt", "..\\a.txt"]
)
def test_unsafe_paths_are_refused(name):
    assert _is_unsafe(zipfile.ZipInfo(name)) is not None


def test_symlink_member_is_refused(tmp_path):
    info = zipfile.ZipInfo("a.txt")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    assert _is_unsafe(info) == "symbolic link"
    with zipfile.ZipFile(tmp_path / "t.zip", "w") as zf:
        zf.writestr(info, b"/etc/passwd")
    ds = toy_dataset({"a.txt": b"/etc/passwd"})
    with pytest.raises(DataIntegrityError, match="symbolic link"):
        extract_archive(tmp_path / "t.zip", ds.archives[0], tmp_path / "out")


def test_plain_member_is_safe():
    assert _is_unsafe(zipfile.ZipInfo("ml-100k/u.data")) is None


# --- verify / ensure / install --------------------------------------------------------------


def test_verify_reports_missing_and_mismatch(tmp_path):
    ds = toy_dataset({"a.txt": b"alpha", "b.txt": b"beta"})
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "a.txt").write_bytes(b"ALPHA")
    problems = verify(tmp_path, ds)
    assert len(problems) == 2
    assert any("missing" in p and "b.txt" in p for p in problems)
    assert any("mismatch" in p and "a.txt" in p for p in problems)
    with pytest.raises(DataIntegrityError):
        ensure(tmp_path, ds)


def test_install_from_dir_picks_the_file_with_the_right_digest(tmp_path):
    ds = toy_dataset({"a.txt": b"alpha"})
    src = tmp_path / "src"
    (src / "old").mkdir(parents=True)
    (src / "new").mkdir()
    (src / "old" / "a.txt").write_bytes(b"stale copy")
    (src / "new" / "a.txt").write_bytes(b"alpha")
    folder = install_from_dir(src, tmp_path / "data", ds)
    assert (folder / "a.txt").read_bytes() == b"alpha"
    assert verify(tmp_path / "data", ds) == []


def test_install_from_dir_fails_without_a_match(tmp_path):
    ds = toy_dataset({"a.txt": b"alpha"})
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.txt").write_bytes(b"nope")
    with pytest.raises(DataIntegrityError):
        install_from_dir(tmp_path / "src", tmp_path / "data", ds)


def test_cli_verify_fails_on_empty_root(tmp_path, capsys):
    assert main(["verify", "ml-100k", "--root", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().out


# --- real data (runs only where the data is installed) ----------------------------------------

DATA_ROOT = os.environ.get("RASVM_DATA", "data")


@pytest.mark.skipif(not (Path(DATA_ROOT) / "ml-100k").is_dir(), reason="ml-100k not installed")
def test_installed_ml100k_is_pinned_copy():
    assert verify(DATA_ROOT, "ml-100k") == []


@pytest.mark.skipif(not (Path(DATA_ROOT) / "jester-1").is_dir(), reason="jester-1 not installed")
def test_installed_jester_is_pinned_copy():
    assert verify(DATA_ROOT, "jester-1") == []


def test_fetch_end_to_end_with_local_archive(tmp_path, monkeypatch):
    import shutil

    from rasvm.data import store as fetch_mod

    files = {"a.txt": b"alpha", "b.txt": b"beta"}
    ds = toy_dataset(files)
    z = make_zip(tmp_path / "src.zip", {"pkg/a.txt": b"alpha", "pkg/b.txt": b"beta"})
    calls = []

    def fake_download(url, path, timeout=60.0):
        calls.append(url)
        shutil.copyfile(z, path)

    monkeypatch.setattr(fetch_mod, "_download", fake_download)
    folder = fetch_mod.fetch(tmp_path / "data", ds)
    assert verify(tmp_path / "data", ds) == []
    assert (folder / "b.txt").read_bytes() == b"beta"
    fetch_mod.fetch(tmp_path / "data", ds)  # already installed: no second download
    assert len(calls) == 1


def test_download_failure_is_reported_not_raised(tmp_path, monkeypatch, capsys):
    import urllib.request

    from rasvm.data import store

    def boom(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    # every dataset is attempted even when the first one fails
    assert main(["fetch", "--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "jester-1: FAILED" in out and "ml-100k: FAILED" in out
    assert "could not download" in out


def test_fetch_from_downloaded_archives_folder(tmp_path):
    from rasvm.data.store import archive_filename, fetch

    ds = toy_dataset({"a.txt": b"alpha"})
    assert archive_filename(ds.archives[0]) == "toy.zip"
    (tmp_path / "zips").mkdir()
    make_zip(tmp_path / "zips" / "toy.zip", {"toy/a.txt": b"alpha"})
    fetch(tmp_path / "data", ds, archives=tmp_path / "zips")
    assert verify(tmp_path / "data", ds) == []
    with pytest.raises(DataIntegrityError, match="not found"):
        fetch(tmp_path / "other", ds, archives=tmp_path / "empty")


def test_served_archive_names():
    from rasvm.data.store import archive_filename

    got = [archive_filename(a) for ds in DATASETS.values() for a in ds.archives]
    assert "ml-100k.zip" in got
    assert sorted(n for n in got if n.startswith("jester")) == [
        f"jester_dataset_1_{k}.zip" for k in (1, 2, 3)
    ]
