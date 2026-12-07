"""Measure fixed confidence thresholds without rerunning detections for every threshold."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np
import torch
from measure import boxes, match_count
from ultralytics import YOLO


def measure(dataset, split, checkpoint, thresholds, dataset_id):
    paths = sorted((dataset / "images" / split).glob("*.jpg"))
    if not paths:
        raise ValueError(f"No images in {split}")
    model = YOLO(str(checkpoint))
    with checkpoint.open("rb") as weights:
        model_sha = file_digest(weights, "sha256").hexdigest()
    rows = [
        {
            "schema_version": 1,
            "dataset_id": dataset_id,
            "model_sha256": model_sha,
            "confidence": threshold,
            "match_iou": 0.5,
            "images": len(paths),
            "negative_images": 0,
            "negative_images_with_detections": 0,
            "labeled_defects": 0,
            "missed_defects": 0,
            "false_positives": 0,
        }
        for threshold in thresholds
    ]
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read {path.name}")
        height, width = img.shape[:2]
        target = boxes(dataset / "labels" / split / f"{path.stem}.txt", width, height)
        result = model.predict(
            img, imgsz=256, conf=min(thresholds) - 1e-6, iou=0.7, device="cpu", verbose=False
        )[0]
        scores = result.boxes.conf.numpy()
        order = np.argsort(-scores, kind="stable")
        scores = scores[order]
        all_predicted = result.boxes.xyxy.numpy()[order]
        for row in rows:
            predicted = all_predicted[scores >= row["confidence"]]
            hits = match_count(target, predicted)
            row["labeled_defects"] += len(target)
            row["missed_defects"] += len(target) - hits
            row["false_positives"] += len(predicted) - hits
            if not len(target):
                row["negative_images"] += 1
                row["negative_images_with_detections"] += bool(len(predicted))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("split")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--confidence", nargs="+", type=float, required=True)
    args = parser.parse_args()
    if len(set(args.confidence)) != len(args.confidence) or not all(
        0.001 <= confidence <= 1 for confidence in args.confidence
    ):
        parser.error("Confidence values must be unique and in [0.001, 1].")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows = measure(args.dataset, args.split, args.checkpoint, args.confidence, args.dataset_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows[0] if len(rows) == 1 else rows, indent=2) + "\n")
    for row in rows:
        total = row["labeled_defects"]
        negs = row["negative_images"]
        misses = row["missed_defects"]
        fp = row["false_positives"]
        alarms = row["negative_images_with_detections"]
        print(
            f"conf={row['confidence']:.3f}, misses={misses}/{total}, "
            f"FP/image={fp / row['images']:.3f}, negative alerts={alarms}/{negs}"
        )


if __name__ == "__main__":
    main()
