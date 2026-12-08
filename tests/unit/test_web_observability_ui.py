"""Route-level rendering contracts for the observability dashboard."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from fastapi.testclient import TestClient  # noqa: E402

from agentic_mlops.web.app import create_app  # noqa: E402


@pytest.fixture
def observability(tmp_path):
    runs = tmp_path / "runs"
    artifacts = runs / "wf_observe" / "artifacts"
    monitor = artifacts / "monitoring"
    monitor.mkdir(parents=True)
    client = TestClient(create_app(runs_dir=str(runs)))
    return client, artifacts, monitor


def test_monitoring_renders_class_distribution_without_javascript(observability):
    client, _, run = observability
    (run / "monitoring_report.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "endpoint_name": "inspector",
                "class_distribution": {"hairline": 0.25, "surface": 0.75},
                "metrics": {"error_rate": 0},
            }
        )
    )
    for url in ("/monitoring", "/monitoring/wf_observe/monitoring"):
        response = client.get(url)
        assert response.status_code == 200
        assert '<meter min="0" max="1" value="0.75"' in response.text
        assert "75.0%" in response.text
        assert "0.00%" in response.text
        assert "Not recorded" in response.text
        assert "chart.js" not in response.text.lower()


def test_failed_monitoring_does_not_claim_clean_results(observability):
    client, _, run = observability
    (run / "monitoring_report.json").write_text(
        json.dumps(
            {
                "success": False,
                "status": "failed",
                "endpoint_name": "inspector",
                "message": "No usable predictions",
                "errors": ["Prediction log could not be read"],
            }
        )
    )
    response = client.get("/monitoring/wf_observe/monitoring")
    assert response.status_code == 200
    assert "Prediction log could not be read" in response.text
    assert "No usable predictions" in response.text
    assert "No hard samples detected in this monitoring window" not in response.text


def test_hard_samples_are_available_without_filter_script(observability):
    client, _, run = observability
    (run / "monitoring_report.json").write_text('{"status": "completed"}')
    (run / "hard_samples_manifest.json").write_text(
        json.dumps([{"image_id": "inspection-001", "reason": "low-confidence"}])
    )
    report = client.get("/monitoring/wf_observe/monitoring")
    assert report.status_code == 200
    assert 'for="sample-search"' in report.text
    assert 'data-observability-sample="inspection-001"' in report.text
    assert 'scope="row">inspection-001' in report.text
    aggregate = client.get("/monitoring/hard-samples")
    assert aggregate.status_code == 200
    assert "inspection-001" in aggregate.text
    assert "<summary>Ingest command</summary>" in aggregate.text


def test_cost_breakdown_uses_native_keyboard_expand_and_labels_unknown(observability):
    client, artifacts, _ = observability
    assert "spend is unknown, not zero" in client.get("/costs").text
    (artifacts / "cost_report.json").write_text(
        json.dumps(
            {
                "total_cost_usd": 3.25,
                "entries": [{"step": "training", "cost_usd": 3.25, "duration_seconds": 120}],
            }
        )
    )
    response = client.get("/costs")
    assert response.status_code == 200
    assert "<details" in response.text and "<summary>" in response.text
    assert "$3.2500" in response.text
    assert ">2.0</td>" in response.text
