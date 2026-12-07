"""Headless browser regression; only the expensive model runner is replaced."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
import yaml

from agentic_mlops.contracts.orchestrator import OrchestratorStatus
from agentic_mlops.web.app import create_app
from agentic_mlops.web.training_accounts import make_password_hash
from agentic_mlops.web.training_queue import TrainingQueue
from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BROWSER_E2E") != "1", reason="Set RUN_BROWSER_E2E=1 for Chromium tests."
)

PASSWORD = "local-browser-fixture-password"


def _fixtures(tmp_path):
    catalog = {}
    for name in ("Eligible smoke", "Below policy"):
        root = tmp_path / name
        (root / "dataset").mkdir(parents=True)
        for filename in ("data.yaml", "training.yaml", "policy.yaml"):
            (root / filename).write_text("{}\n")
        catalog[name] = {
            "dataset_path": str(root / "dataset"),
            "data_yaml": str(root / "data.yaml"),
            "training_config": str(root / "training.yaml"),
            "promotion_policy": str(root / "policy.yaml"),
        }
    catalog_path = tmp_path / "catalog.yaml"
    catalog_path.write_text(yaml.safe_dump(catalog))
    accounts_path = tmp_path / "accounts.yaml"
    accounts_path.write_text(
        yaml.safe_dump(
            {
                role: {"role": role, "password_hash": make_password_hash(PASSWORD)}
                for role in ("operator", "approver", "viewer")
            }
        )
    )
    return catalog_path, accounts_path


def _workflow_fixture(self, inp):
    below = "Below policy" in inp.dataset_path
    status = (
        OrchestratorStatus.COMPLETED
        if inp.resume
        else (OrchestratorStatus.FAILED if below else OrchestratorStatus.PENDING_APPROVAL)
    )
    root = Path(inp.runs_dir) / inp.workflow_id
    output = root / "artifacts/evaluation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_report.json").write_text(
        json.dumps(
            {
                "metrics": {"map50": 0.15 if below else 0.91, "precision": 0.8, "recall": 0.8},
                "failed_checks": ["mAP below configured limit"] if below else [],
            }
        )
    )
    (root / "state.json").write_text(
        json.dumps(
            {
                "workflow_id": inp.workflow_id,
                "steps": inp.steps,
                "completed_steps": ["training"] if below else ["training", "evaluation"],
                "step_status": {"evaluation": "FAILED" if below else "COMPLETED"},
                "status": status.value,
                "current_state": "EVALUATION_FAILED" if below else "MODEL_APPROVAL_REQUIRED",
            }
        )
    )
    if inp.resume:
        (root / "decision-actor.txt").write_text(inp.approver)
    return SimpleNamespace(status=status)


@pytest.mark.parametrize("real", [False, True], ids=["fast-fixture", "real-yolo"])
def test_training_browser_queue_approve_and_block(tmp_path, monkeypatch, real):
    if real and os.environ.get("RUN_REAL_YOLO") != "1":
        pytest.skip("Set RUN_REAL_YOLO=1 for the separate CPU YOLO smoke.")
    from playwright import sync_api as pw

    catalog, accounts = _fixtures(tmp_path)
    runs = tmp_path / "runs"
    eligible, blocked = "Eligible smoke", "Below policy"
    if real:
        stage = Path(__file__).resolve().parents[2] / "examples/browser-training/stage.py"
        root = tmp_path / "stage"
        subprocess.run(
            [sys.executable, str(stage), "--root", str(root), "prepare"],
            check=True,
            timeout=100,
        )
        catalog = root / "catalog.yaml"
        eligible, blocked = "COCO8 – manual review", "COCO8 – quality rejection"
    else:
        monkeypatch.setattr(OrchestratorWorkflow, "run", _workflow_fixture)
    app = create_app(
        runs_dir=str(runs), training_catalog=str(catalog), training_accounts=str(accounts)
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            started = time.monotonic()
            while not server.started and time.monotonic() - started < 10:
                time.sleep(0.02)
            assert server.started
            base = f"http://127.0.0.1:{port}"
            queue = TrainingQueue(runs)
            with pw.sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path=os.environ.get("E2E_BROWSER_EXECUTABLE"), headless=True
                )

                def page_for(role):
                    return browser.new_context(
                        http_credentials={"username": role, "password": PASSWORD}
                    ).new_page()

                viewer = page_for("viewer")
                viewer.goto(base + "/training")
                pw.expect(viewer.get_by_role("button", name="Start real training")).to_have_count(0)
                operator = page_for("operator")
                operator.goto(base + "/training")
                operator.get_by_label("Dataset and training profile").select_option(eligible)
                # Submit the exact same button/form request twice, concurrently.
                job_urls = operator.evaluate(
                    """async () => {
                      const data = new FormData(document.querySelector('form[action="/training"]'));
                      return await Promise.all([0, 1].map(async () => {
                        let r = await fetch('/training', {method: 'POST', body: data});
                        return r.url;
                      }));
                    }"""
                )
                assert job_urls[0] == job_urls[1]
                assert len(queue.recent()) == 1
                operator.goto(job_urls[0])
                pw.expect(
                    operator.get_by_text("Waiting for the local training worker.", exact=False)
                ).to_be_visible()
                queue.run_worker(once=True)
                operator.reload()
                pw.expect(operator.get_by_role("button", name="Approve model")).to_have_count(0)
                approver = page_for("approver")
                approver.goto(job_urls[0])
                pw.expect(approver.get_by_text("Evaluation metrics", exact=True)).to_be_visible()
                pw.expect(approver.get_by_role("button", name="Approve model")).to_be_visible()
                approver.get_by_role("button", name="Approve model").click()
                queue.run_worker(once=True)
                approver.reload()
                pw.expect(approver.get_by_text("approved", exact=True)).to_be_visible()
                workflow_id = job_urls[0].rsplit("/", 1)[-1]
                assert any(
                    entry["actor"] == "approver" and entry["action"] == "approve_model"
                    for entry in queue.progress(workflow_id)["actions"]
                )
                if real:
                    state = json.loads((runs / workflow_id / "state.json").read_text())
                    assert state["step_outputs"]["approval"]["approved"] is True
                    assert (runs / workflow_id / "artifacts/training/best.pt").is_file()

                operator.goto(base + "/training")
                operator.get_by_label("Dataset and training profile").select_option(blocked)
                operator.get_by_role("button", name="Start real training").click()
                operator.wait_for_url("**/training/web-*")
                queue.run_worker(once=True)
                approver.goto(operator.url)
                pw.expect(approver.get_by_text("Evaluation metrics", exact=True)).to_be_visible()
                if not real:
                    pw.expect(approver.get_by_text("mAP below configured limit")).to_be_visible()
                rejected_id = operator.url.rsplit("/", 1)[-1]
                assert queue.get(rejected_id)["status"] in {"failed", "blocked"}
                pw.expect(approver.get_by_role("button", name="Approve model")).to_have_count(0)
                browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=10)
