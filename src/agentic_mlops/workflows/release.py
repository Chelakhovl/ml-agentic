"""Fail-closed release evidence verification for a locally registered candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from agentic_mlops.contracts.release import ReleaseCandidate


def evidence_digest(value: str | Path | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    try:
        if not path.is_file() or not path.stat().st_size:
            return None
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return None


def evidence_matches(record: dict, key: str) -> bool:
    expected = record.get(f"{key}_sha256")
    return bool(expected and expected == evidence_digest(record.get(f"{key}_path")))


def frozen_inputs(paths: dict[str, str | None]) -> dict[str, str | None] | None:
    digests = {name: evidence_digest(path) for name, path in paths.items()}
    return digests if all(not path or digests[name] for name, path in paths.items()) else None


def decision_matches_policy(decision: dict, policy_paths: dict[str, str | None]) -> bool:
    if not evidence_matches(decision, "evidence"):
        return False
    try:
        report = json.loads(Path(decision["evidence_path"]).read_text(encoding="utf-8"))
        return report["policy_inputs_sha256"] == frozen_inputs(policy_paths)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def build_release_candidate(state: dict) -> ReleaseCandidate | None:
    if state.get("dry_run") is not False:
        return None
    stages = state.get("step_outputs", {})
    statuses = state.get("step_status", {})
    evaluation, decision, approval, registry = (
        stages.get(key, {})
        for key in ("evaluation", "model_decision", "approval", "model_registry")
    )
    if not (
        statuses.get("evaluation") == "COMPLETED"
        and statuses.get("model_decision") == "COMPLETED"
        and statuses.get("approval") == "APPROVED"
        and statuses.get("model_registry") == "REGISTERED"
        and decision.get("decision") == "promote"
        and approval.get("approved") is True
        and approval.get("action") == "approve_model"
        and str(approval.get("approver") or "").strip()
        and not approval.get("forced", True)
        and registry.get("registry_backend") == "local"
    ):
        return None
    if not (
        evidence_matches(evaluation, "report")
        and evidence_matches(decision, "evidence")
        and evidence_matches(approval, "decision")
        and evidence_matches(approval, "release_approval")
        and evidence_matches(registry, "weights")
        and evaluation.get("weights_sha256")
        == decision.get("weights_sha256")
        == approval.get("approved_weights_sha256")
        == registry.get("weights_sha256")
        and evaluation["report_sha256"]
        == decision.get("evaluation_sha256")
        == approval.get("approved_report_sha256")
        and decision["evidence_sha256"] == approval.get("approved_decision_sha256")
    ):
        return None
    try:
        return ReleaseCandidate(
            workflow_id=state["workflow_id"],
            model_name=registry["model_name"],
            model_version=registry["version"],
            weights_sha256=registry["weights_sha256"],
            evaluation_sha256=evaluation["report_sha256"],
            decision_sha256=decision["evidence_sha256"],
            approval_sha256=approval["release_approval_sha256"],
        )
    except (KeyError, ValidationError):
        return None


def evidence_record(path: Path, evidence: dict) -> dict[str, str | None]:
    path.write_text(json.dumps(evidence, sort_keys=True, indent=2), encoding="utf-8")
    return {"evidence_path": str(path), "evidence_sha256": evidence_digest(path)}
