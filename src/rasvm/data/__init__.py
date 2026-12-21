"""Dataset download, installation and integrity checks."""

from .registry import DATASETS, Archive, Dataset
from .store import DataIntegrityError, ensure, fetch, install_from_dir, sha256_file, verify

__all__ = [
    "DATASETS",
    "Archive",
    "DataIntegrityError",
    "Dataset",
    "ensure",
    "fetch",
    "install_from_dir",
    "sha256_file",
    "verify",
]
