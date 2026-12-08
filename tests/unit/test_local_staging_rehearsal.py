"""Fast checks of the staging rehearsal transport and rollback mechanics."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "examples/local-staging/rehearse.py"
_SPEC = importlib.util.spec_from_file_location("local_staging_rehearsal", _PATH)
assert _SPEC and _SPEC.loader
rehearsal = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = rehearsal
_SPEC.loader.exec_module(rehearsal)


class PlaceholderScorer:
    """Transport test double; the documented rehearsal runs the actual YOLO scorer."""

    def __init__(self, fail_candidate: bool):
        self.fail_candidate = fail_candidate
        self.active = None

    def activate(self, weights):
        self.active = weights.name

    def predict(self, _image):
        if self.fail_candidate and self.active == rehearsal.CANDIDATE:
            return []
        return [{"class_id": rehearsal.BUS_ID, "confidence": 0.9}]


@pytest.fixture()
def fixtures(tmp_path, monkeypatch):
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    entries = {}
    for name in rehearsal.FIXTURES:
        file = fixture_dir / name
        file.write_bytes(f"fixture {name}".encode())
        entries[name] = ("", rehearsal.digest(file))
    monkeypatch.setattr(rehearsal, "FIXTURES", entries)
    return fixture_dir


def _check_pointer(root):
    pointer = json.loads((root / rehearsal.ENDPOINT / "current.json").read_text())
    assert pointer["release"] == 1
    assert Path(pointer["exported_model_path"]).name == rehearsal.BASELINE


def test_local_service_rejects_candidate_and_restores_previous_release(tmp_path, fixtures):
    inputs = rehearsal.pinned_inputs(fixtures, download=False)
    root = tmp_path / "run"
    result = rehearsal.rehearse(root, inputs, PlaceholderScorer(fail_candidate=True))
    assert result["success"]
    assert result["baseline"] == result["restored"]
    assert result["candidate"]["release"] == 2
    assert result["candidate"]["model_sha256"] != result["baseline"]["model_sha256"]
    assert result["candidate"]["detections"] == []
    _check_pointer(root)


def test_unexpected_candidate_success_is_not_a_successful_rehearsal(tmp_path, fixtures):
    inputs = rehearsal.pinned_inputs(fixtures, download=False)
    root = tmp_path / "run"
    with pytest.raises(rehearsal.RehearsalError, match="incompatible candidate passed"):
        rehearsal.rehearse(root, inputs, PlaceholderScorer(fail_candidate=False))
    result = json.loads((root / "staging_report.json").read_text())
    assert not result["success"]
    assert result["baseline"] == result["restored"]
    _check_pointer(root)


def test_altered_fixture_is_rejected_before_launch(fixtures):
    (fixtures / rehearsal.BASELINE).write_bytes(b"different artifact")
    with pytest.raises(rehearsal.RehearsalError, match="wrong SHA-256"):
        rehearsal.pinned_inputs(fixtures, download=False)
