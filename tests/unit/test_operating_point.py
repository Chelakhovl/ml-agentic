"""Evidence for a fixed-confidence release decision is configuration-bound."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentic_mlops.cli.main import app
from agentic_mlops.contracts.model_decision import ModelDecision, ModelDecisionInput
from agentic_mlops.tools.model_decider import ModelDecider


def _inputs(tmp_path: Path) -> tuple[ModelDecisionInput, dict]:
    model = tmp_path / "best.pt"
    model.write_bytes(b"candidate checkpoint")
    evaluation = tmp_path / "evaluation.json"
    evaluation.write_text(
        json.dumps(
            {
                "success": True,
                "recommendation": "promote_candidate",
                "model_path": str(model),
                "metrics": {"map50": 0.8, "map50_95": 0.7, "precision": 0.8, "recall": 0.8},
            }
        )
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        """operating_point:
  dataset_id: external-v1
  confidence: 0.25
  match_iou: 0.5
  max_miss_rate: 0.30
  max_false_positives_per_image: 1.0
  max_negative_alert_rate: 0.15
  min_labeled_defects: 10
  min_negative_images: 10
"""
    )
    report = {
        "schema_version": 1,
        "dataset_id": "external-v1",
        "confidence": 0.25,
        "match_iou": 0.5,
        "model_sha256": sha256(model.read_bytes()).hexdigest(),
        "images": 20,
        "negative_images": 10,
        "negative_images_with_detections": 1,
        "labeled_defects": 10,
        "missed_defects": 3,
        "false_positives": 3,
    }
    return ModelDecisionInput(
        evaluation_report_path=str(evaluation),
        evaluation_config_path=str(config),
    ), report


def _decide(tmp_path: Path, inp: ModelDecisionInput, report: dict):
    path = tmp_path / "fixed-confidence.json"
    path.write_text(json.dumps(report))
    return ModelDecider().decide(inp.model_copy(update={"operating_point_report_path": str(path)}))


def test_missing_report_blocks_promote(tmp_path: Path) -> None:
    inp, _ = _inputs(tmp_path)
    result = ModelDecider().decide(inp)
    assert result.decision == ModelDecision.NEED_MORE_DATA
    assert any("Operating-point" in check for check in result.failed_checks)


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"missed_defects": 4}, "Miss rate"),
        ({"false_positives": 21}, "False positives"),
        ({"negative_images_with_detections": 2}, "Negative-image alert rate"),
    ],
)
def test_budget_failure_prevents_promotion(tmp_path: Path, changes: dict, check: str) -> None:
    inp, report = _inputs(tmp_path)
    result = _decide(tmp_path, inp, {**report, **changes})
    assert result.decision == ModelDecision.RETRAIN
    assert any(check in item for item in result.failed_checks)


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset_id": "calibration"},
        {"confidence": 0.15},
        {"match_iou": 0.4},
        {"model_sha256": "a" * 64},
        {"missed_defects": 11},
        {"images": 19, "negative_images": 9},
        {"images": 19, "labeled_defects": 9},
        {"false_positives": True},
    ],
)
def test_mismatched_or_insufficient_evidence_is_not_a_pass(tmp_path: Path, changes: dict) -> None:
    inp, report = _inputs(tmp_path)
    result = _decide(tmp_path, inp, {**report, **changes})
    assert result.decision == ModelDecision.NEED_MORE_DATA
    assert result.failed_checks


def test_eligible_model_still_requires_human_approval(tmp_path: Path) -> None:
    inp, report = _inputs(tmp_path)
    result = _decide(tmp_path, inp, report)
    assert result.decision == ModelDecision.PROMOTE
    assert result.required_approval_gate == "MODEL_APPROVAL"
    assert result.operating_point is not None
    assert result.operating_point.labeled_defects == 10


def test_optional_gate_does_not_change_unconfigured_runs(tmp_path: Path) -> None:
    inp, _ = _inputs(tmp_path)
    result = ModelDecider().decide(inp.model_copy(update={"evaluation_config_path": None}))
    assert result.decision == ModelDecision.PROMOTE


def test_cli_uses_measured_operating_point_report(tmp_path: Path) -> None:
    inp, report = _inputs(tmp_path)
    path = tmp_path / "measured.json"
    path.write_text(json.dumps({**report, "missed_defects": 9}))
    output = tmp_path / "decision"
    result = CliRunner().invoke(
        app,
        [
            "model-decision",
            inp.evaluation_report_path,
            "--evaluation-config",
            str(inp.evaluation_config_path),
            "--operating-point-report",
            str(path),
            "--output-dir",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    decision = json.loads((output / "decision_report.json").read_text())
    assert decision["decision"] == "retrain"
    assert decision["operating_point"]["missed_defects"] == 9
