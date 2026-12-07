"""Model decider — the core tool used by the Model Decision Agent.

Reads an already-computed evaluation_report.json (EvaluationAgent already ran the
threshold checks via workflows.policies.evaluate_metrics_against_policy — this tool
does not recompute them) and maps its 7-way EvaluationRecommendation onto the spec's
5-way ModelDecision. It then adds two checks that exist nowhere else in this
codebase: baseline comparison and runtime (model size / latency) budgets — both
promote a candidate only if it also beats its baseline and fits its deployment
budget. A failed check can downgrade PROMOTE to RETRAIN; missing evidence
results in NEED_MORE_DATA. Never approves anything itself —
that stays HumanApprovalAgent's job.
"""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

from pydantic import ValidationError

from agentic_mlops.contracts.evaluation import EvaluationConfig, EvaluationMetrics
from agentic_mlops.contracts.model_decision import (
    ModelDecision,
    ModelDecisionInput,
    ModelDecisionOutput,
)
from agentic_mlops.observability.logging import get_logger
from agentic_mlops.tools.operating_point import assess_operating_point
from agentic_mlops.workflows.policies import PromotionPolicy

logger = get_logger(__name__)

_METRIC_FIELDS = ("map50", "map50_95", "precision", "recall")

_RECOMMENDATION_TO_DECISION: dict[str, ModelDecision] = {
    "promote_candidate": ModelDecision.PROMOTE,
    "retrain": ModelDecision.RETRAIN,
    "need_label_review": ModelDecision.NEED_LABEL_REVIEW,
    "collect_more_data": ModelDecision.NEED_MORE_DATA,
    "review_labels": ModelDecision.NEED_LABEL_REVIEW,
    "needs_human_review": ModelDecision.RETRAIN,
    "reject_candidate": ModelDecision.REJECT,
}


class ModelDecider:
    """Turns an evaluation report into an explainable, 5-way promotion decision."""

    def decide(self, inp: ModelDecisionInput) -> ModelDecisionOutput:
        try:
            eval_data = _load_json(inp.evaluation_report_path)
        except (OSError, ValueError) as exc:
            return _failed(f"Cannot read evaluation_report_path: {exc}")

        eval_success = eval_data.get("success") is True
        eval_recommendation = eval_data.get("recommendation")
        metrics = _parse_metrics(eval_data.get("metrics"))
        passed_checks: list[str] = list(eval_data.get("passed_checks", []))
        failed_checks: list[str] = list(eval_data.get("failed_checks", []))

        if not eval_success or eval_recommendation is None:
            reason = eval_data.get("message") or "Evaluation did not succeed."
            return ModelDecisionOutput(
                success=True,
                message="Decision: REJECT — evaluation did not succeed.",
                decision=ModelDecision.REJECT,
                reasons=[reason],
                passed_checks=passed_checks,
                failed_checks=failed_checks,
                metrics=metrics,
            )

        decision = _RECOMMENDATION_TO_DECISION.get(eval_recommendation, ModelDecision.RETRAIN)
        reasons: list[str] = list(failed_checks)
        missing_checks: list[str] = []
        if not _has_metrics(metrics, *_METRIC_FIELDS):
            missing_checks.append("Evaluation report is missing valid candidate metrics.")

        policy: PromotionPolicy | None = None
        if inp.promotion_policy_path:
            policy = PromotionPolicy.from_yaml(inp.promotion_policy_path)

        baseline_required = policy is not None and policy.require_improvement_over_baseline
        baseline_metrics: EvaluationMetrics | None = None
        map50_improvement: float | None = None
        baseline_issue = "Baseline report was not supplied."
        if inp.baseline_report_path:
            try:
                baseline_data = _load_json(inp.baseline_report_path)
                baseline_metrics = _parse_metrics(baseline_data.get("metrics"))
                if baseline_data.get("success") is False:
                    baseline_issue = "Baseline evaluation did not succeed."
                    baseline_metrics = None
                elif not _has_metrics(baseline_metrics, "map50"):
                    baseline_issue = "Baseline report is missing valid mAP50."
                    baseline_metrics = None
            except (OSError, ValueError) as exc:
                baseline_issue = f"Cannot read baseline_report_path: {exc}"

        if baseline_metrics is None:
            if baseline_required:
                missing_checks.append(baseline_issue)
            elif inp.baseline_report_path:
                reasons.append(baseline_issue)
        elif _has_metrics(metrics, "map50"):
            assert metrics is not None
            map50_improvement = metrics.map50 - baseline_metrics.map50
            if policy is not None and baseline_required:
                minimum = policy.baseline_improvement_min_map50
                if map50_improvement < minimum:
                    reasons.append(
                        f"mAP50 improvement over baseline {map50_improvement:+.4f} "
                        f"is below required {minimum:.4f}"
                    )
                    decision = _downgrade_promote(decision)
                else:
                    passed_checks.append(
                        f"mAP50 improved {map50_improvement:+.4f} over baseline "
                        f"(required >= {minimum:.4f})"
                    )

        cfg = (
            EvaluationConfig.from_yaml(inp.evaluation_config_path)
            if inp.evaluation_config_path
            else None
        )
        runtime_cfg = cfg.runtime if cfg else None

        model_size_mb: float | None = None
        if runtime_cfg and runtime_cfg.max_model_size_mb is not None:
            max_size = runtime_cfg.max_model_size_mb
            model_path = eval_data.get("model_path")
            if not isinstance(model_path, str) or not model_path:
                missing_checks.append("Model path is required to check model size.")
            else:
                try:
                    path = Path(model_path)
                    if path.is_file() and (size := path.stat().st_size) > 0:
                        model_size_mb = size / (1024 * 1024)
                except (OSError, ValueError):
                    pass
                if model_size_mb is None:
                    missing_checks.append(f"Model file not found or unusable: {model_path}")
                elif model_size_mb > max_size:
                    reasons.append(f"Model size {model_size_mb:.1f}MB exceeds max {max_size:.1f}MB")
                    decision = _downgrade_promote(decision)
                else:
                    passed_checks.append(f"Model size {model_size_mb:.1f}MB <= {max_size:.1f}MB")

        if runtime_cfg and runtime_cfg.max_latency_ms is not None:
            max_latency = runtime_cfg.max_latency_ms
            latency = inp.measured_latency_ms
            if latency is None or not isfinite(latency) or latency <= 0:
                missing_checks.append("A valid measured latency is required to check the budget.")
            elif latency > max_latency:
                reasons.append(f"Measured latency {latency:.1f}ms exceeds max {max_latency:.1f}ms")
                decision = _downgrade_promote(decision)
            else:
                passed_checks.append(f"Latency {latency:.1f}ms <= {max_latency:.1f}ms")

        operating_point = None
        if cfg is not None and cfg.operating_point is not None:
            assessment = assess_operating_point(
                cfg.operating_point, inp.operating_point_report_path, eval_data.get("model_path")
            )
            operating_point = assessment.report
            missing_checks.extend(assessment.missing)
            passed_checks.extend(assessment.passed)
            failed_checks.extend(assessment.failed)
            reasons.extend(assessment.failed)
            if assessment.failed:
                decision = _downgrade_promote(decision)

        if missing_checks:
            reasons.extend(missing_checks)
            failed_checks.extend(missing_checks)
            if decision == ModelDecision.PROMOTE:
                decision = ModelDecision.NEED_MORE_DATA

        if not reasons:
            reasons.append("All promotion checks passed.")

        logger.info(
            "Model decision made",
            extra={"decision": decision, "map50_improvement": map50_improvement},
        )

        return ModelDecisionOutput(
            success=True,
            message=f"Decision: {decision.value.upper()}",
            decision=decision,
            reasons=reasons,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            metrics=metrics,
            baseline_metrics=baseline_metrics,
            map50_improvement=map50_improvement,
            model_size_mb=model_size_mb,
            operating_point=operating_point,
            operating_point_policy=cfg.operating_point if cfg else None,
        )


def _downgrade_promote(decision: ModelDecision) -> ModelDecision:
    """A PROMOTE that fails baseline/runtime budget checks becomes RETRAIN.

    Non-PROMOTE decisions are left as-is — those checks only ever make a candidate
    *less* promotable, never more.
    """
    return ModelDecision.RETRAIN if decision == ModelDecision.PROMOTE else decision


def _parse_metrics(raw: object) -> EvaluationMetrics | None:
    if not isinstance(raw, dict) or not raw:
        return None
    try:
        return EvaluationMetrics.model_validate(raw)
    except ValidationError:
        return None


def _has_metrics(metrics: EvaluationMetrics | None, *names: str) -> bool:
    # EvaluationMetrics has zero defaults. They cannot stand in for missing evidence.
    return metrics is not None and all(
        name in metrics.model_fields_set and 0 <= getattr(metrics, name) <= 1
        for name in names
    )


def _load_json(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data


def _failed(message: str) -> ModelDecisionOutput:
    return ModelDecisionOutput(success=False, message=message, errors=[message])
