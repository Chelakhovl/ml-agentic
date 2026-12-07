"""Browser job controls, progress and retry regressions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agentic_mlops.contracts.orchestrator import OrchestratorInput, OrchestratorStatus
from agentic_mlops.tools.training_runner import _write_epoch_progress
from agentic_mlops.web.app import create_app
from agentic_mlops.web.training_queue import STEPS, TrainingQueue
from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow, _StepOutcome
from tests.unit.test_browser_training import AUTH_HEADERS, ORIGIN, submit
from tests.unit.test_browser_training import setup as setup  # expose shared pytest fixture


def test_queue_position_and_immediate_cancel_survive_reopen(setup):
    runs = Path(setup["runs_dir"])
    with TestClient(create_app(**setup), headers=AUTH_HEADERS, follow_redirects=False) as client:
        first, _, _ = submit(client)
        second, _, _ = submit(client)
        assert "Queue position: 2" in client.get(f"/training/{second}").text
        assert client.post(f"/training/{first}/cancel").status_code == 403
        assert client.post(f"/training/{first}/cancel", headers=ORIGIN).status_code == 303
        page = client.get(f"/training/{first}").text
        assert "<strong>cancelled</strong>" in page and "operator · cancelled" in page
        assert "Queue position: 1" in client.get(f"/training/{second}").text
    queue = TrainingQueue(runs)
    assert queue._claim().workflow_id == second
    assert queue.get(first)["status"] == "cancelled"


def test_running_cancel_finishes_active_step_but_starts_no_next_step(tmp_path, monkeypatch):
    queue = TrainingQueue(tmp_path)
    run_id = "web-active"
    inp = OrchestratorInput(workflow_id=run_id, runs_dir=str(tmp_path), steps=STEPS)
    queue.submit("fixture", inp, actor="operator")
    dispatched = []

    def dispatch(self, step, inp, output_root, step_outputs, azure_config):
        dispatched.append(step)
        assert queue.cancel(run_id, "operator")
        assert queue.get(run_id)["status"] == "cancel_requested"
        return _StepOutcome(True, "PASSED")

    monkeypatch.setattr(OrchestratorWorkflow, "_dispatch", dispatch)
    queue.run_worker(once=True)
    assert dispatched == ["dataset_validation"]
    assert queue.get(run_id)["status"] == "cancelled"
    assert "workflow_cancelled" in (tmp_path / run_id / "audit_log.jsonl").read_text()
    assert not queue.decide(run_id, "approve_model", "approver")


def test_retry_is_linked_idempotent_and_resets_approval(setup):
    runs = Path(setup["runs_dir"])
    with TestClient(create_app(**setup), headers=AUTH_HEADERS, follow_redirects=False) as client:
        wf, _, _ = submit(client)
        queue = TrainingQueue(runs)
        queue._set_outcome(wf, "pending_approval")
        assert queue.decide(wf, "approve_model", "approver")
        assert client.post(f"/training/{wf}/cancel", headers=ORIGIN).status_code == 409
        queue._set_outcome(wf, "interrupted", "Interrupted while writing decision.")
        with ThreadPoolExecutor(max_workers=4) as pool:
            children = set(pool.map(lambda _: queue.retry(wf, "operator"), range(4)))
        assert len(children) == 1
        first = client.post(f"/training/{wf}/retry", headers=ORIGIN)
        again = client.post(f"/training/{wf}/retry", headers=ORIGIN)
        assert first.status_code == again.status_code == 303
        assert first.headers["location"] == again.headers["location"]
        assert first.headers["location"].rsplit("/", 1)[-1] in children
        new_id = first.headers["location"].rsplit("/", 1)[-1]

        assert queue.get(wf)["status"] == "interrupted"
        attempt = queue.get_input(new_id)
        initial = queue.get_input(wf)
        assert (attempt.dataset_path, attempt.promotion_policy_path) == (
            initial.dataset_path,
            initial.promotion_policy_path,
        )
        assert attempt.approval_action is None and attempt.approver is None and not attempt.resume
        assert not queue.decide(new_id, "approve_model", "approver")
        assert "retry_requested" in client.get(f"/training/{wf}").text
        assert wf in client.get(f"/training/{new_id}").text


def test_epoch_progress_visible_and_corrupt_snapshot_ignored(setup):
    runs = Path(setup["runs_dir"])
    with TestClient(create_app(**setup), headers=AUTH_HEADERS) as client:
        wf, _, _ = submit(client)
        run = runs / wf
        target = run / "artifacts" / "training" / "epoch_progress.json"
        target.parent.mkdir(parents=True)
        (run / "state.json").write_text('{"steps":["training"],"current_state":"TRAINING_RUNNING"}')
        _write_epoch_progress(
            SimpleNamespace(
                epoch=1, metrics={"metrics/mAP50(B)": 0.551, "metrics/recall(B)": "NaN"}
            ),
            target,
            4,
        )
        details = client.get(f"/training/{wf}").text
        assert "Training epochs completed: 2 / 4" in details
        assert "mAP50: 0.551" in details and "NaN" not in details
        target.write_text("{")
        page = client.get(f"/training/{wf}")
        assert page.status_code == 200 and "Training epochs completed" not in page.text


@pytest.mark.parametrize("terminal", [OrchestratorStatus.FAILED, OrchestratorStatus.BLOCKED])
def test_worker_retains_pipeline_failure_reason(tmp_path, monkeypatch, terminal):
    queue = TrainingQueue(tmp_path)
    run_id = "web-failure"
    queue.submit("fixture", OrchestratorInput(workflow_id=run_id, runs_dir=str(tmp_path)))

    def run(self, inp):
        return SimpleNamespace(status=terminal, message="Test policy declined the model.")

    monkeypatch.setattr(OrchestratorWorkflow, "run", run)
    queue.run_worker(once=True)
    assert queue.get(run_id)["detail"] == "Test policy declined the model."
