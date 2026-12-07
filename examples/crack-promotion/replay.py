"""Replay a real EvaluationAgent artifact through decision/approval, not training."""

import argparse
import json
from pathlib import Path

from agentic_mlops.contracts.orchestrator import OrchestratorInput
from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow, _StepOutcome


class ReplayEvaluation(OrchestratorWorkflow):
    def __init__(self, report: Path):
        super().__init__()
        self.report = report

    def _step_evaluation(self, inp, output_root, step_outputs, azure_config):
        report = json.loads(self.report.read_text())
        eligible = report["success"] is True
        return _StepOutcome(
            success=eligible,
            status_label="COMPLETED" if eligible else "FAILED",
            errors=report.get("failed_checks", []) if not eligible else [],
            key_outputs={"report_path": str(self.report)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("evaluation_config", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("workflow_id")
    parser.add_argument("--latency", type=float)
    parser.add_argument("--operating-point-report", type=Path)
    args = parser.parse_args()
    result = ReplayEvaluation(args.report.resolve()).run(
        OrchestratorInput(
            workflow_id=args.workflow_id,
            runs_dir=str(args.runs.resolve()),
            steps=["evaluation", "model_decision", "approval"],
            promotion_policy_path=str(args.policy.resolve()),
            evaluation_config_path=str(args.evaluation_config.resolve()),
            baseline_report_path=str(args.baseline.resolve()),
            measured_latency_ms=args.latency,
            operating_point_report_path=(
                str(args.operating_point_report.resolve()) if args.operating_point_report else None
            ),
            interactive_approval=False,
        )
    )
    data = result.model_dump(mode="json")
    path = args.runs / f"{args.workflow_id}-outcome.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"{args.workflow_id}: {result.status}; approval={result.pending_approval_id}")


if __name__ == "__main__":
    main()
