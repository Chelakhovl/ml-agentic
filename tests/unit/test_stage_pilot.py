"""Pipelines used to demonstrate local browser training and preserve run state."""

from __future__ import annotations

import hashlib
import importlib.util
import tarfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "examples/browser-training/stage.py"
_SPEC = importlib.util.spec_from_file_location("browser_training_stage", _SCRIPT)
assert _SPEC and _SPEC.loader
stage = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stage)


def test_checked_download_validates_artifact_before_writing(tmp_path, monkeypatch):
    import io

    monkeypatch.setattr(stage.request, "urlopen", lambda *_a, **_kw: io.BytesIO(b"fixture"))
    actual_sha = hashlib.sha256(b"fixture").hexdigest()
    target = tmp_path / "sample"
    with pytest.raises(ValueError, match="SHA-256"):
        stage.checked_download("https://fixture.example/sample", "0" * 64, target)
    assert not target.exists()
    stage.checked_download("https://fixture.example/sample", actual_sha, target)
    assert target.read_bytes() == b"fixture"


def test_prepare_does_not_overwrite_existing_root(tmp_path):
    with pytest.raises(FileExistsError):
        stage.prepare(tmp_path)


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="POSIX stage uses flock")
def test_backup_is_offline_and_preserves_stage_fixture(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    (root / "catalog.yaml").write_text("fixture: {}")
    (root / "runs").mkdir()
    (root / "runs" / ".browser-training.sqlite3").write_bytes(b"queue")
    out = tmp_path / "backups"
    with stage.stage_lock(root), pytest.raises(stage.StageBusy):
        stage.backup(root, out)
    assert not list(out.glob("*.tar.gz"))
    with pytest.raises(ValueError, match="outside"):
        stage.backup(root, root / "nested")
    stage.backup(root, out)
    files = list(out.glob("*.tar.gz"))
    assert len(files) == 1 and files[0].stat().st_mode & 0o777 == 0o600
    with tarfile.open(files[0]) as archive:
        assert "stage/catalog.yaml" in archive.getnames()
        assert "stage/runs/.browser-training.sqlite3" in archive.getnames()
        assert "stage/.stage.lock" not in archive.getnames()
