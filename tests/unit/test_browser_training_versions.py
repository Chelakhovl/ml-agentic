"""Regressions for dashboard provenance and exact-weight evidence."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from agentic_mlops.contracts.operating_point import OperatingPointReport
from agentic_mlops.contracts.orchestrator import OrchestratorInput, OrchestratorStatus
from agentic_mlops.tools.browser_operating_point import match_count
from agentic_mlops.tools.browser_training_snapshot import sha256, verify_snapshot
from agentic_mlops.web.app import create_app
from agentic_mlops.web.training_catalog import load_catalog
from agentic_mlops.workflows import orchestrator

POLICY = {
    "dataset_id": "external-fixture-v1",
    "confidence": 0.25,
    "match_iou": 0.5,
    "max_miss_rate": 0.3,
    "max_false_positives_per_image": 1,
    "max_negative_alert_rate": 0.15,
}


@pytest.fixture
def catalog(tmp_path):
    dataset = tmp_path / "dataset"
    for split in ("train", "val"):
        (dataset / "images" / split).mkdir(parents=True)
    (dataset / "images" / "train" / "one.jpg").write_bytes(b"fixture")
    data = dataset / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset),
                "names": ["object"],
                "train": "images/train",
                "val": "images/val",
            }
        )
    )
    (tmp_path / "initial.pt").write_bytes(b"initial checkpoint")
    (tmp_path / "train.yaml").write_text(yaml.safe_dump({"model": str(tmp_path / "initial.pt")}))
    (tmp_path / "policy.yaml").write_text(
        yaml.safe_dump(
            {
                "require_improvement_over_baseline": False,
            }
        )
    )
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"operating_point": POLICY}))
    return {
        "local": {
            "dataset_path": "dataset",
            "data_yaml": "dataset/data.yaml",
            "training_config": "train.yaml",
            "promotion_policy": "policy.yaml",
            "dataset_version": "fixture-v1",
        }
    }


def _load(tmp_path: Path, profiles):
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump(profiles))
    return load_catalog(path)["local"]


def _report(weights: Path, missed: int = 0) -> OperatingPointReport:
    return OperatingPointReport(
        schema_version=1,
        dataset_id=POLICY["dataset_id"],
        model_sha256=sha256(weights),
        confidence=POLICY["confidence"],
        match_iou=POLICY["match_iou"],
        images=4,
        labeled_defects=2,
        missed_defects=missed,
        false_positives=0,
        negative_images=2,
        negative_images_with_detections=0,
    )


def test_snapshot_pins_dataset_yaml_config_and_checkpoint_but_not_generated_cache(
    tmp_path, catalog
):
    profile = _load(tmp_path, catalog)
    snapshot = profile.snapshot("local")
    assert snapshot.dataset_version == "fixture-v1" and snapshot.checkpoint_is_pinned
    cache = profile.dataset_path / "labels/train.cache"
    cache.parent.mkdir()
    cache.write_bytes(b"new generated cache")
    verify_snapshot(snapshot)
    (tmp_path / "initial.pt").write_bytes(b"overwritten checkpoint")
    with pytest.raises(ValueError, match="profile input changed"):
        verify_snapshot(snapshot)
    (profile.dataset_path / "images/train/one.jpg").write_bytes(b"different bytes")
    with pytest.raises(ValueError, match="Dataset changed"):
        verify_snapshot(snapshot)


def test_catalog_blocks_operating_point_without_evidence_and_external_splits(tmp_path, catalog):
    catalog["local"]["evaluation_config"] = "eval.yaml"
    with pytest.raises(ValueError, match="requires a held-out dataset or report"):
        _load(tmp_path, catalog)
    del catalog["local"]["evaluation_config"]
    path = tmp_path / "dataset/data.yaml"
    path.write_text(yaml.safe_dump({"path": str(path.parent), "train": str(tmp_path)}))
    with pytest.raises(ValueError, match="inside the dataset root"):
        _load(tmp_path, catalog)


def test_holdout_matching_uses_class_one_to_one_and_fixed_iou():
    box = (0.4, 0.4, 0.6, 0.6)
    assert match_count([(0, box)], [(1, box)], 0.5) == 0
    assert match_count([(0, box)], [(0, box), (0, box)], 0.5) == 1
    assert match_count([(0, box)], [(0, (0.0, 0.0, 0.05, 0.05))], 0.5) == 0


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("wrong_weight", "need_more_data"),
        ("over_budget", "retrain"),
        ("valid_report", "promote"),
        ("measured", "promote"),
    ],
)
def test_web_evidence_path_goes_through_core_gate(tmp_path, catalog, monkeypatch, mode, expected):
    weights = tmp_path / "candidate.pt"
    weights.write_bytes(b"trained candidate")
    catalog["local"]["evaluation_config"] = "eval.yaml"
    if mode == "measured":
        (tmp_path / "holdout").mkdir()
        catalog["local"]["operating_point_dataset"] = "holdout"
        monkeypatch.setattr(
            orchestrator, "measure_holdout", lambda *a, **k: (_report(weights), 5.5)
        )
    else:
        catalog["local"]["operating_point_report"] = "measured.json"
        report = _report(
            tmp_path / "initial.pt" if mode == "wrong_weight" else weights,
            missed=2 if mode == "over_budget" else 0,
        )
        (tmp_path / "measured.json").write_text(report.model_dump_json())
    profile = _load(tmp_path, catalog)
    inp = OrchestratorInput(
        workflow_id="browser-unit",
        steps=["model_decision", "approval"],
        browser_snapshot=profile.snapshot("local"),
        evaluation_config_path=str(profile.evaluation_config),
        promotion_policy_path=str(profile.promotion_policy),
        operating_point_report_path=(
            str(profile.operating_point_report) if profile.operating_point_report else None
        ),
        interactive_approval=False,
    )
    evaluation = tmp_path / "report.json"
    evaluation.write_text(
        json.dumps(
            {
                "success": True,
                "recommendation": "promote_candidate",
                "model_path": str(weights),
                "metrics": {"map50": 0.9, "map50_95": 0.8, "precision": 0.85, "recall": 0.9},
            }
        )
    )
    outputs = {
        "training": {"best_weights_path": str(weights)},
        "evaluation": {"report_path": str(evaluation)},
    }
    run = orchestrator.OrchestratorWorkflow()
    outputs["model_decision"] = run._dispatch(
        "model_decision", inp, tmp_path, outputs, None
    ).key_outputs
    assert outputs["model_decision"]["decision"] == expected
    approval = run._dispatch("approval", inp, tmp_path, outputs, None)
    if expected == "promote":
        assert approval.pending_approval
        weights.write_bytes(b"replaced candidate")
        approval = run._dispatch("approval", inp, tmp_path, outputs, None)
        assert approval.coarse == "blocked"
        assert "different model weights" in approval.errors[0]
    else:
        assert not approval.pending_approval and approval.coarse == "blocked"


def test_browser_start_and_replay_use_frozen_profile(tmp_path, catalog, monkeypatch):
    _load(tmp_path, catalog)
    _app = create_app(
        runs_dir=str(tmp_path / "runs"),
        training_catalog=str(tmp_path / "catalog.yaml"),
        dashboard_password="secret-unit-test",
    )
    headers = {
        "Authorization": "Basic " + base64.b64encode(b"admin:secret-unit-test").decode(),
        "Origin": "http://testserver",
    }
    seen = []

    def fake_run(_self, inp, **_kwargs):
        seen.append(inp)
        return SimpleNamespace(status=OrchestratorStatus.COMPLETED)

    monkeypatch.setattr(orchestrator.OrchestratorWorkflow, "run", fake_run)
    queue = _app.state.training_queue
    with TestClient(_app, headers=headers, follow_redirects=False) as client:
        page = client.get("/training")
        wf = re.search('name="workflow_id" value="([^"]+)"', page.text).group(1)
        created = client.post("/training", data={"profile": "local", "workflow_id": wf})
        assert created.status_code == 303
        queue.run_worker(once=True)
        assert seen[0].browser_snapshot.dataset_version == "fixture-v1"
        detail = client.get(f"/training/{wf}")
        assert "fixture-v1" in detail.text
        replay = re.search('name="replay_id" value="([^"]+)"', detail.text).group(1)
        reply = client.post(f"/training/{wf}/replay", data={"replay_id": replay})
        assert reply.headers["location"] == f"/training/{replay}"
        reply2 = client.post(f"/training/{wf}/replay", data={"replay_id": replay})
        assert reply2.headers["location"] == reply.headers["location"]
        queue.run_worker(once=True)
        assert len(seen) == 2
        assert seen[1].browser_snapshot.replay_of == wf
        assert seen[1].browser_snapshot.dataset_sha256 == seen[0].browser_snapshot.dataset_sha256
        assert seen[1].approval_action is None
        (tmp_path / "dataset/images/train/one.jpg").write_bytes(b"mutated dataset")
        refusal = client.post(f"/training/{wf}/replay", data={"replay_id": "web-" + "1" * 32})
        assert refusal.status_code == 409 and "Dataset changed" in refusal.text
