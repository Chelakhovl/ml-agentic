"""Measure fixed-confidence defect evidence on a held-out YOLO detection split."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

from agentic_mlops.contracts.operating_point import OperatingPointPolicy, OperatingPointReport
from agentic_mlops.tools.browser_training_snapshot import sha256

Box = tuple[float, float, float, float]
Detection = tuple[int, Box]


def _iou(a: Box, b: Box) -> float:
    def area(box: Box) -> float:
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    intersect = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersect
    return intersect / union if union else 0


def match_count(targets: list[Detection], predicted: list[Detection], threshold: float) -> int:
    """Greedy, one-to-one, same-class matching in descending confidence order."""
    unmatched = list(targets)
    count = 0
    for category, bbox in predicted:
        candidates = [
            (_iou(bbox, box), i) for i, (cls, box) in enumerate(unmatched) if cls == category
        ]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= threshold:
                unmatched.pop(index)
                count += 1
    return count


def _targets(path: Path) -> list[Detection]:
    targets: list[Detection] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category, x, y, w, h = map(float, line.split())
        if (
            not math.isfinite(category)
            or category < 0
            or not category.is_integer()
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in (x, y, w, h))
            or w == 0
            or h == 0
            or x - w / 2 < -1e-6
            or y - h / 2 < -1e-6
            or x + w / 2 > 1 + 1e-6
            or y + h / 2 > 1 + 1e-6
        ):
            raise ValueError("Operating-point holdout has an invalid YOLO label.")
        targets.append((int(category), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return targets


def measure_holdout(
    holdout: Path,
    training: Path,
    weights: Path,
    policy: OperatingPointPolicy,
    *,
    imgsz: int,
    expected_classes: list[str] | None = None,
) -> tuple[OperatingPointReport, float]:
    """Produce model-bound evidence and observed warm CPU p95 for a trusted holdout."""
    from ultralytics import YOLO

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images_root = holdout / "images" / "test"
    images = sorted(p for p in images_root.rglob("*") if p.suffix.lower() in extensions)
    if not images:
        raise ValueError("Holdout images/test is empty.")
    existing = {
        sha256(p) for p in training.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    }
    prepared: list[tuple[Path, list[Detection]]] = []
    for image in images:
        digest = sha256(image)
        if digest in existing:
            raise ValueError("A holdout image duplicates training or another holdout image.")
        existing.add(digest)
        label = (holdout / "labels" / "test" / image.relative_to(images_root)).with_suffix(".txt")
        # An explicit, empty label distinguishes verified clean images from missing annotations.
        prepared.append((image, _targets(label)))

    model_hash = sha256(weights)
    model = YOLO(str(weights))
    if expected_classes is not None:
        index_to_class = model.names
        if isinstance(index_to_class, dict):
            model_classes = [index_to_class.get(i) for i in range(len(index_to_class))]
        else:
            model_classes = index_to_class
        if model_classes != expected_classes:
            raise ValueError(f"Checkpoint class ordering differs from the holdout: {weights.name}")
    kwargs = {
        "imgsz": imgsz,
        "conf": policy.confidence,
        "iou": 0.7,
        "max_det": 300,
        "device": "cpu",
        "verbose": False,
    }
    for _ in range(4):
        model.predict(str(images[0]), **kwargs)
    labeled = missed = false_positives = negatives = alerts = 0
    timings: list[float] = []
    for image, expected in prepared:
        start = perf_counter()
        boxes = model.predict(str(image), **kwargs)[0].boxes
        timings.append((perf_counter() - start) * 1000)
        values = zip(boxes.conf.tolist(), boxes.cls.tolist(), boxes.xyxyn.tolist(), strict=True)
        predictions: list[Detection] = [
            (int(cls), (coords[0], coords[1], coords[2], coords[3]))
            for _, cls, coords in sorted(values, key=lambda detection: -detection[0])
        ]
        hits = match_count(expected, predictions, policy.match_iou)
        labeled += len(expected)
        missed += len(expected) - hits
        false_positives += len(predictions) - hits
        negatives += not expected
        alerts += not expected and bool(predictions)
    if sha256(weights) != model_hash:
        raise ValueError("Model weights changed during the operating-point benchmark.")
    p95 = sorted(timings)[math.ceil(0.95 * len(timings)) - 1]
    return OperatingPointReport(
        schema_version=1,
        dataset_id=policy.dataset_id,
        model_sha256=model_hash,
        confidence=policy.confidence,
        match_iou=policy.match_iou,
        images=len(images),
        labeled_defects=labeled,
        missed_defects=missed,
        false_positives=false_positives,
        negative_images=negatives,
        negative_images_with_detections=alerts,
    ), p95
