"""Create a synthetic fixture for the reviewed active-learning walkthrough.

Runs the real monitoring command and builds a review queue. It marks labels as
reviewed only because this script generates the pictures and their ground truth
itself. Never substitute monitoring output for a human review of real images.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from agentic_mlops.tools.browser_training_snapshot import sha256


def _sample(root: Path, split: str, name: str, tone: int, x: int | None) -> None:
    image = Image.new("RGB", (96, 96), (tone, tone, tone))
    label = ""
    if x is not None:
        ImageDraw.Draw(image).rectangle((x, 32, x + 12, 62), fill=(25, 25, 25))
        label = f"0 {(x + 6) / 96:g} {47 / 96:g} {12 / 96:g} {30 / 96:g}\n"
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    image.save(image_dir / f"{name}.png")
    (label_dir / f"{name}.txt").write_text(label)


def make_fixture(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    for i in range(6):
        split = "train" if i < 4 else "val"
        _sample(out / "base", split, f"base-{i}", 135 + i, 14 + i if i % 2 else None)
    base_config = {"path": ".", "train": "images/train", "val": "images/val", "names": ["crack"]}
    (out / "base/data.yaml").write_text(yaml.safe_dump(base_config))
    (out / "base-training-data.yaml").write_text(
        yaml.safe_dump({**base_config, "path": str(out / "base")})
    )
    _sample(out / "new", "", "annotated", 165, 44)
    _sample(out / "new", "", "reviewed-clean", 169, None)
    _sample(out / "new", "", "out-of-scope", 173, None)
    _sample(out / "holdout", "test", "test-positive", 175, 67)
    _sample(out / "holdout", "test", "test-clean", 180, None)
    (out / "holdout/data.yaml").write_text(yaml.safe_dump({"names": ["crack"]}))
    (out / "training.yaml").write_text("model: yolo11n.pt\nepochs: 1\nimgsz: 96\nbatch: 2\n")
    (out / "policy.yaml").write_text(
        "dataset_id: synthetic-feedback-fixture\nconfidence: 0.20\nmatch_iou: 0.50\n"
        "max_miss_rate: 0.30\nmax_false_positives_per_image: 0.50\n"
        "max_negative_alert_rate: 0.10\n"
    )
    ids = ("annotated.png", "reviewed-clean.png", "out-of-scope.png")
    (out / "predictions.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "image_id": name,
                    "timestamp": "2026-12-08T10:00:00Z",
                    "latency_ms": 10,
                    "error": False,
                    "detections": [],
                }
            )
            + "\n"
            for name in ids
        )
    )
    monitor = out / "monitor"
    subprocess.run(
        [
            "agentic-mlops",
            "monitor",
            str(out / "predictions.jsonl"),
            "--endpoint-name",
            "synthetic-fixture",
            "--output-dir",
            str(monitor),
        ],
        check=True,
    )
    pending = out / "pending.json"
    images, labels = out / "new/images", out / "new/labels"
    subprocess.run(
        [
            "agentic-mlops",
            "feedback",
            "queue",
            str(monitor),
            str(images),
            str(pending),
        ],
        check=True,
    )
    review = json.loads(pending.read_text())
    review["reviewer"] = "synthetic-fixture-author"
    choices = dict(zip(ids, ("positive", "negative", "exclude"), strict=True))
    for entry in review["entries"]:
        entry["decision"] = choices[entry["image_id"]]
        if entry["decision"] != "exclude":
            label = (labels / entry["image_id"]).with_suffix(".txt")
            entry["label_sha256"] = sha256(label)
    completed = out / "reviewed-fixture.json"
    completed.write_text(json.dumps(review, indent=2) + "\n")
    subprocess.run(
        [
            "agentic-mlops",
            "feedback",
            "version",
            str(monitor),
            str(images),
            str(labels),
            str(completed),
            str(out / "base"),
            str(out / "version"),
        ],
        check=True,
    )
    print(f"Synthetic dataset version written to {out / 'version'}; nothing trained or deployed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for generated fixture materials")
    args = parser.parse_args()
    make_fixture(args.output.resolve())
