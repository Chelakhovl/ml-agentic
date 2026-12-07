"""Assess an external fixed-confidence report for a specific checkpoint."""

from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path

from agentic_mlops.contracts.operating_point import OperatingPointPolicy, OperatingPointReport


@dataclass
class OperatingPointAssessment:
    report: OperatingPointReport | None = None
    missing: list[str] = field(default_factory=list)
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def assess_operating_point(
    policy: OperatingPointPolicy, report_path: str | None, model_path: object
) -> OperatingPointAssessment:
    if not report_path:
        return OperatingPointAssessment(missing=["Operating-point report is required."])
    try:
        path = Path(report_path)
        if not path.is_file():
            raise ValueError("Expected a regular report file.")
        with path.open("rb") as report_file:
            raw = report_file.read(65537)
        if len(raw) > 65536:
            raise ValueError("Operating-point report is too large.")
        report = OperatingPointReport.model_validate_json(raw)
    except (OSError, ValueError):
        return OperatingPointAssessment(
            missing=["Operating-point report is unreadable or invalid."]
        )

    if (
        report.dataset_id != policy.dataset_id
        or report.confidence != policy.confidence
        or report.match_iou != policy.match_iou
    ):
        return OperatingPointAssessment(
            missing=["Operating-point dataset, confidence or IoU does not match policy."]
        )
    if not isinstance(model_path, str) or not model_path:
        return OperatingPointAssessment(
            missing=["Model file is required to verify the operating-point report."]
        )
    try:
        path = Path(model_path)
        if not path.is_file():
            raise ValueError("Expected a regular model file.")
        with path.open("rb") as weights:
            actual_sha256 = file_digest(weights, "sha256").hexdigest()
    except (OSError, ValueError):
        return OperatingPointAssessment(
            missing=["Cannot read model file to verify the operating-point report."]
        )
    if actual_sha256 != report.model_sha256:
        return OperatingPointAssessment(
            missing=["Operating-point report was measured on different model weights."]
        )

    outcome = OperatingPointAssessment(report=report)
    if report.labeled_defects < policy.min_labeled_defects:
        outcome.missing.append(
            f"Operating-point report needs at least {policy.min_labeled_defects} labeled defects."
        )
    if report.negative_images < policy.min_negative_images:
        outcome.missing.append(
            f"Operating-point report needs at least {policy.min_negative_images} negative images."
        )
    if outcome.missing:
        return outcome

    checks = [
        ("Miss rate", report.missed_defects / report.labeled_defects, policy.max_miss_rate),
        (
            "False positives per image",
            report.false_positives / report.images,
            policy.max_false_positives_per_image,
        ),
        (
            "Negative-image alert rate",
            report.negative_images_with_detections / report.negative_images,
            policy.max_negative_alert_rate,
        ),
    ]
    for label, value, limit in checks:
        if value <= limit:
            outcome.passed.append(f"{label} {value:.4f} <= {limit:.4f}")
        else:
            outcome.failed.append(f"{label} {value:.4f} exceeds {limit:.4f}")
    return outcome
