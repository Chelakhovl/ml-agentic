"""Verify a downloaded staging bundle before any scoring or deployment."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

FILES = {
    "weights_sha256": "best.pt",
    "evaluation_sha256": "evaluation_report.json",
    "decision_sha256": "release_decision.json",
    "approval_sha256": "release_approval.json",
}


def verify(bundle: Path, inputs: dict) -> None:
    if (
        inputs.get("target") != "staging"
        or inputs.get("registry_backend") != "local"
        or not re.fullmatch(r"[1-9][0-9]*", inputs.get("model_version", ""))
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", inputs.get("model_name", ""))
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", inputs.get("mlops_workflow_id", "")
        )
    ):
        raise ValueError("not a pinned staging release identity")
    for key, filename in FILES.items():
        expected = inputs.get(key, "")
        path = bundle / filename
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or not path.is_file() or path.is_symlink():
            raise ValueError(f"invalid or missing {filename}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"checksum mismatch for {filename}")
    decision = json.loads((bundle / FILES["decision_sha256"]).read_text(encoding="utf-8"))
    approval = json.loads((bundle / FILES["approval_sha256"]).read_text(encoding="utf-8"))
    if (
        decision["decision"] != "promote"
        or decision["weights_sha256"] != inputs["weights_sha256"]
        or decision["policy_inputs_sha256"]["evaluation"] != inputs["evaluation_sha256"]
        or approval["action"] != "approve_model"
        or approval["status"] != "approved"
        or approval["weights_sha256"] != inputs["weights_sha256"]
        or approval["evaluation_sha256"] != inputs["evaluation_sha256"]
        or approval["decision_sha256"] != inputs["decision_sha256"]
        or not str(approval.get("approver") or "").strip()
    ):
        raise ValueError("mismatched decision, evaluation or human approval")


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]), json.loads(os.environ["RELEASE_INPUTS_JSON"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Release verification failed: {exc}") from exc
    print("Staging bundle verified. No model was executed or deployed.")
