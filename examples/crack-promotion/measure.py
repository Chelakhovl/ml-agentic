"""Fixed operating-point defect recall and warm CPU latency on the held-out split."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def match_count(targets, predictions, iou_min=0.5):
    if not len(targets) or not len(predictions):
        return 0
    pred = predictions[:, None, :]
    truth = targets[None, :, :]
    inter = np.maximum(
        0, np.minimum(pred[..., 2:], truth[..., 2:]) - np.maximum(pred[..., :2], truth[..., :2])
    ).prod(axis=-1)
    pred_area = (pred[..., 2:] - pred[..., :2]).prod(axis=-1)
    gt_area = (truth[..., 2:] - truth[..., :2]).prod(axis=-1)
    iou = inter / np.maximum(pred_area + gt_area - inter, 1e-9)
    matched = set()
    for row in iou:
        candidates = [(float(value), i) for i, value in enumerate(row) if i not in matched]
        if candidates:
            value, index = max(candidates)
            if value >= iou_min:
                matched.add(index)
    return len(matched)


def boxes(path, width, height):
    labels = [list(map(float, line.split())) for line in path.read_text().splitlines() if line]
    return np.asarray(
        [
            [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]
            for _, x, y, w, h in labels
        ]
    ).reshape(-1, 4)


def benchmark(dataset, weights, repeats=3, split="test", confidence=0.25):
    model = YOLO(str(weights))
    paths = sorted((dataset / "images" / split).glob("*.jpg"))
    if not paths:
        raise ValueError("No held-out images found")
    kwargs = dict(imgsz=256, conf=confidence, iou=0.7, device="cpu", verbose=False)
    first = cv2.imread(str(paths[0]))
    for _ in range(12):
        model.predict(first, **kwargs)
    latencies = []
    gt, tp, pred_count = 0, 0, 0
    for run in range(repeats):
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Invalid image: {path.name}")
            h, w = image.shape[:2]
            start = perf_counter_ns()
            result = model.predict(image, **kwargs)[0]
            latencies.append((perf_counter_ns() - start) / 1e6)
            if run == 0:
                actual = boxes(dataset / "labels" / split / f"{path.stem}.txt", w, h)
                order = np.argsort(-result.boxes.conf.numpy(), kind="stable")
                predicted = result.boxes.xyxy.numpy()[order]
                gt += len(actual)
                pred_count += len(predicted)
                tp += match_count(actual, predicted)
    if gt == 0:
        raise ValueError("No labeled defects found")
    return {
        "weights": weights.name,
        "images": len(paths),
        "boxes": gt,
        "true_positives": tp,
        "missed_defects": gt - tp,
        "miss_rate": (gt - tp) / gt,
        "false_positives": pred_count - tp,
        "confidence": confidence,
        "match_iou": 0.5,
        "nms_iou": 0.7,
        "imgsz": 256,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "latency_samples": len(latencies),
        "warmup_images": 12,
        "cpu_threads": 2,
        "platform": platform.machine(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error("Confidence must be in (0, 1].")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    result = benchmark(args.dataset, args.weights, split=args.split, confidence=args.confidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
