"""Content-address browser datasets and configuration without including YOLO caches."""

from __future__ import annotations

import hashlib
from pathlib import Path

from agentic_mlops.contracts.browser_training import BrowserTrainingSnapshot


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dataset_digest(root: Path) -> str:
    """Hash file names and bytes; symlinks and external dataset roots are not supported."""
    if not root.is_dir():
        raise ValueError("Dataset directory is missing.")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Pinned datasets may not contain symbolic links.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Pinned datasets may contain only regular files.")
        # Ultralytics regenerates label caches. They are not training inputs.
        if path.suffix == ".cache" and path.relative_to(root).parts[0] == "labels":
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def verify_snapshot(snapshot: BrowserTrainingSnapshot) -> None:
    """Reject changes to the submitted dataset, evidence source or run configuration."""
    if dataset_digest(Path(snapshot.dataset_path)) != snapshot.dataset_sha256:
        raise ValueError(
            "Dataset changed since submission; select the new version and start again."
        )
    if snapshot.holdout_path and dataset_digest(Path(snapshot.holdout_path)) != (
        snapshot.holdout_sha256
    ):
        raise ValueError("Holdout dataset changed since submission.")
    for path, expected_digest in snapshot.file_hashes.items():
        if sha256(path) != expected_digest:
            raise ValueError("A training profile input changed since submission.")
