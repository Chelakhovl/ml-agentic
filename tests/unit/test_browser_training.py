"""Training UI, durable queue and legacy dry-run regressions."""

from __future__ import annotations

import base64
import json
import re
import sqlite3
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from agentic_mlops.contracts.orchestrator import OrchestratorStatus
from agentic_mlops.web.app import create_app
from agentic_mlops.web.training_queue import STEPS, TrainingQueue
from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow

AUTH = ("operator", "local-test-password")
ORIGIN = {"Origin": "http://testserver"}
AUTH_HEADERS = {"Authorization": "Basic " + base64.b64encode(":".join(AUTH).encode()).decode()}


@pytest.fixture
def setup(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for name in ("data.yaml", "training.yaml", "policy.yaml"):
        (tmp_path / name).write_text("{}\n")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "prepared": {
                    "dataset_path": "dataset",
                    "data_yaml": "data.yaml",
                    "training_config": "training.yaml",
                    "promotion_policy": "policy.yaml",
                }
            }
        )
    )
    args = {
        "runs_dir": str(tmp_path / "runs"),
        "training_catalog": str(catalog),
        "dashboard_user": AUTH[0],
        "dashboard_password": AUTH[1],
    }
    return args


def submit(client, **overrides):
    page = client.get("/training")
    match = re.search(r'name="workflow_id" value="([^"]+)"', page.text)
    assert match
    run = match.group(1)
    data = {"workflow_id": run, "profile": "prepared", **overrides}
    return run, data, client.post("/training", data=data, headers=ORIGIN)


def test_opt_in_and_basic_only(setup):
    args = dict(setup)
    assert TestClient(create_app()).get("/training").status_code == 404
    assert TestClient(create_app(**args)).get("/training").status_code == 401
    with pytest.raises(RuntimeError, match="operator password"):
        create_app(**{**args, "dashboard_password": ""})
    with pytest.raises(RuntimeError, match="operator password"):
        create_app(**args, api_key="test")


def test_catalog_and_origin_are_enforced(setup):
    with TestClient(create_app(**setup), headers=AUTH_HEADERS) as client:
        _, data, invalid = submit(client, profile="unknown")
        assert invalid.status_code == 422
        data["profile"] = "prepared"
        assert client.post("/training", data=data).status_code == 403
        assert (
            client.post(
                "/training", data=data, headers={"Origin": "https://elsewhere.test"}
            ).status_code
            == 403
        )
        assert client.get("/training").text.count("prepared") == 2


@pytest.mark.parametrize(
    ("action", "outcome"), [("approve_model", "approved"), ("reject_model", "rejected")]
)
def test_queue_reopen_and_single_decision(setup, monkeypatch, action, outcome):
    recorded = []

    def run(self, inp):
        recorded.append(inp)
        status = OrchestratorStatus.COMPLETED if inp.resume else OrchestratorStatus.PENDING_APPROVAL
        return SimpleNamespace(status=status)

    monkeypatch.setattr(OrchestratorWorkflow, "run", run)
    # Close and recreate dashboard before worker starts, proving the job is persisted.
    with TestClient(create_app(**setup), headers=AUTH_HEADERS, follow_redirects=False) as client:
        wf, data, created = submit(client)
        again = client.post("/training", data=data, headers=ORIGIN)
        assert created.status_code == again.status_code == 303
        assert created.headers["location"] == again.headers["location"]
        assert "Waiting for the local training worker" in client.get(f"/training/{wf}").text
        assert (
            client.post(
                f"/training/{wf}/decision", data={"action": action}, headers=ORIGIN
            ).status_code
            == 409
        )

    queue = TrainingQueue(Path(setup["runs_dir"]))
    queue.run_worker(once=True)
    assert len(recorded) == 1
    inp = recorded[0]
    assert inp.steps == STEPS and not inp.dry_run
    assert inp.training_runner == inp.evaluation_runner == "local-yolo"
    assert not inp.interactive_approval and inp.approval_action is None

    with TestClient(create_app(**setup), headers=AUTH_HEADERS, follow_redirects=False) as client:
        assert "Human decision required" in client.get(f"/training/{wf}").text
        assert client.post(f"/approve/{wf}", data={"action": action}).status_code == 409
        assert client.post(f"/workflows/{wf}/resume").status_code == 409
        decision = f"/training/{wf}/decision"
        data = {"action": action, "approver": "ignored form text"}
        assert client.post(decision, headers=ORIGIN, data=data).status_code == 303
        assert client.post(decision, headers=ORIGIN, data=data).status_code == 409
        queue.run_worker(once=True)
        assert f"<strong>{outcome}</strong>" in client.get(f"/training/{wf}").text
        assert recorded[-1].approver == AUTH[0]
        assert len(recorded) == 2


def test_worker_exception_and_interruption_are_visible(setup, monkeypatch):
    def run(self, inp):
        raise ValueError("local diagnostic, not shown to browser")

    monkeypatch.setattr(OrchestratorWorkflow, "run", run)
    queue = TrainingQueue(Path(setup["runs_dir"]))
    with TestClient(create_app(**setup), headers=AUTH_HEADERS) as client:
        interrupted, _, _ = submit(client)
        failed, _, _ = submit(client)
        with sqlite3.connect(queue.path) as db:
            db.execute("UPDATE jobs SET status='running' WHERE id=?", (interrupted,))
        queue.run_worker(once=True)
        assert queue.get(interrupted)["status"] == "interrupted"
        assert queue.get(failed)["status"] == "failed"
        failure = client.get(f"/training/{failed}").text
        assert "See worker logs" in failure and "local diagnostic" not in failure


def test_legacy_checkbox_routes_to_cli_and_dry_run_is_fake(tmp_path, monkeypatch):
    captured = []
    called = Event()

    def run(self, inp):
        captured.append(inp)
        called.set()

    monkeypatch.setattr(OrchestratorWorkflow, "run", run)
    with TestClient(create_app(runs_dir=str(tmp_path)), follow_redirects=False) as client:
        real = client.post("/workflows/new", data={"workflow_id": "with space", "dry_run": "false"})
        assert real.status_code == 200
        assert "run-workflow" in real.text
        assert captured == []
        dry = client.post(
            "/workflows/new",
            data={"workflow_id": "sandbox", "dry_run": "true", "training_runner": "local-yolo"},
        )
        assert dry.status_code == 303 and called.wait(2)
        assert captured[0].dry_run and captured[0].training_runner == "fake"


def test_failed_evaluation_still_shows_metrics_and_checks(setup):
    with TestClient(create_app(**setup), headers=AUTH_HEADERS) as client:
        wf, _, _ = submit(client)
        runs = Path(setup["runs_dir"])
        run_dir = runs / wf
        output = run_dir / "artifacts" / "evaluation"
        output.mkdir(parents=True)
        (run_dir / "state.json").write_text(
            json.dumps(
                {
                    "steps": STEPS,
                    "completed_steps": ["training"],
                    "step_status": {"evaluation": "FAILED"},
                    "status": "failed",
                }
            )
        )
        (output / "evaluation_report.json").write_text(
            json.dumps({"metrics": {"map50": 0.12}, "failed_checks": ["precision below limit"]})
        )
        TrainingQueue(runs)._set_outcome(wf, "failed")
        report = client.get(f"/training/{wf}").text
        assert "Evaluation metrics" in report and "precision below limit" in report
        assert "Human decision required" not in report
