"""Release filtering across the real policy, approval, registry and persistence layers."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentic_mlops.agents.evaluation import EvaluationAgent
from agentic_mlops.contracts.approvals import ApprovalAction
from agentic_mlops.contracts.evaluation import EvaluationOutput
from agentic_mlops.contracts.orchestrator import OrchestratorStatus
from agentic_mlops.integrations.github_actions_client import FakeGithubActionsClient
from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow, _StepOutcome
from agentic_mlops.workflows.release import evidence_digest
from tests.integration.test_orchestrator_e2e import _base_input


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Stand-in compute with actual named approval/registration and orchestration."""
    client = FakeGithubActionsClient()
    runner = OrchestratorWorkflow(github_actions_client=client)

    def train(_inp, root, *_):
        folder = root / "training"
        folder.mkdir(parents=True)
        weight = folder / "best.pt"
        weight.write_bytes(b"approved candidate bytes")
        result = {"job_status": "completed", "best_weights_path": str(weight)}
        output = folder / "training_output.json"
        output.write_text(json.dumps(result))
        return _StepOutcome(
            True, "COMPLETED", key_outputs={**result, "training_output_path": str(output)}
        )

    def evaluate(self, _):
        report = self.artifacts_dir / "evaluation_report.json"
        metrics = {"map50": 0.9, "map50_95": 0.8, "precision": 0.9, "recall": 0.9}
        report.write_text(
            json.dumps({"success": True, "metrics": metrics, "recommendation": "promote_candidate"})
        )
        return EvaluationOutput(success=True, message="fixture", recommendation="promote_candidate")

    monkeypatch.setattr(runner, "_step_training", train)
    monkeypatch.setattr(EvaluationAgent, "run_traced", evaluate)
    inp = _base_input(
        tmp_path,
        dry_run=False,
        steps=["training", "evaluation", "model_decision", "approval", "model_registry"],
        approver="release-reviewer",
        approval_action=None,
    )
    return runner, inp, client


def test_verified_computed_candidate_dispatches_once_and_verifies_on_clean_runner(run, tmp_path):
    runner, inp, client = run
    assert runner.run(inp).status == OrchestratorStatus.PENDING_APPROVAL
    assert not client.calls
    approved = inp.model_copy(
        update={"resume": True, "approval_action": ApprovalAction.APPROVE_MODEL}
    )
    outcome = runner.run(approved)
    assert outcome.status == OrchestratorStatus.COMPLETED, outcome.message
    candidate = outcome.release_candidate
    assert candidate and candidate.model_version == 1
    assert client.calls == [("release_ready", candidate.model_dump())]
    assert runner.run(approved).release_candidate == candidate
    assert len(client.calls) == 1

    state = json.loads(Path(outcome.state_path).read_text())
    assert state["release_candidate"] == candidate.model_dump()
    step = state["step_outputs"]
    bundle = tmp_path / "clean-runner"
    bundle.mkdir()
    for path, name in (
        (step["model_registry"]["weights_path"], "best.pt"),
        (step["evaluation"]["report_path"], "evaluation_report.json"),
        (step["model_decision"]["evidence_path"], "release_decision.json"),
        (step["approval"]["release_approval_path"], "release_approval.json"),
    ):
        shutil.copyfile(path, bundle / name)
    assert evidence_digest(bundle / "best.pt") == candidate.weights_sha256
    env = {
        **os.environ,
        "RELEASE_INPUTS_JSON": json.dumps(
            {
                **{k: str(v) for k, v in candidate.model_dump(exclude={"workflow_id"}).items()},
                "mlops_workflow_id": candidate.workflow_id,
            }
        ),
    }
    script = Path(__file__).parents[2] / ".github/scripts/verify_release_bundle.py"
    command = [sys.executable, str(script), str(bundle)]
    ok = subprocess.run(command, env=env, capture_output=True, check=False)
    assert ok.returncode == 0, ok.stderr
    (bundle / "best.pt").write_bytes(b"wrong model version")
    bad = subprocess.run(command, env=env, capture_output=True, check=False)
    assert bad.returncode != 0
    assert b"checksum mismatch" in bad.stderr


@pytest.mark.parametrize(
    "change", ["reject", "dry", "force", "unverified-weights", "no-policy", "changed-policy"]
)
def test_non_release_workflow_never_dispatches(run, change):
    runner, inp, client = run
    if change == "dry":
        inp = inp.model_copy(update={"dry_run": True})
    if change == "no-policy":
        inp = inp.model_copy(update={"steps": [v for v in inp.steps if v != "model_decision"]})
    assert runner.run(inp).status == OrchestratorStatus.PENDING_APPROVAL
    if change == "changed-policy":
        path = Path(inp.promotion_policy_path)
        path.write_text(path.read_text() + "# changed after evaluation\n")
    if change == "unverified-weights":
        best = Path(inp.runs_dir) / inp.workflow_id / "artifacts/training/best.pt"
        best.write_bytes(b"unapproved replacement")
    outcome = runner.run(
        inp.model_copy(
            update={
                "resume": True,
                "force_approve": change == "force",
                "approval_action": ApprovalAction.REJECT_MODEL
                if change == "reject"
                else (ApprovalAction.APPROVE_MODEL),
            }
        )
    )
    assert outcome.status == OrchestratorStatus.COMPLETED
    assert not outcome.release_candidate
    assert not client.calls
