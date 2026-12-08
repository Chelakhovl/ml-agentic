"""Small real CPU proof: same seed/initial weights twice and a fresh holdout diagnostic."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from experiment import _POLICY, _digest, _measure, _read, _tensor_digest, _write

_ARCHITECTURE = """nc: 1
backbone:
  - [-1, 1, Conv, [8, 3, 2]]
  - [-1, 1, Conv, [16, 3, 2]]
  - [-1, 1, Conv, [16, 3, 2]]
head:
  - [[2], 1, Detect, [nc]]
"""


def train(data: Path, work: Path) -> None:
    import torch
    from ultralytics import YOLO

    work.mkdir(parents=True, exist_ok=True)
    architecture = work / "tiny.yaml"
    architecture.write_text(_ARCHITECTURE, encoding="utf-8")
    torch.manual_seed(42)
    initial = work / "initial.pt"
    YOLO(str(architecture)).save(str(initial))

    for split, number in (("train", 8), ("val", 4)):
        for kind in ("images", "labels"):
            (work / kind / split).mkdir(parents=True, exist_ok=True)
        images = sorted((data / "images" / split).glob("*.jpg"))
        positive = [
            p for p in images if (data / "labels" / split / (p.stem + ".txt")).stat().st_size
        ]
        negative = [p for p in images if p not in positive]
        if min(len(positive), len(negative)) < number:
            raise ValueError(
                f"Insufficient positive or negative samples for the smoke {split} split."
            )
        for image in positive[:number] + negative[:number]:
            shutil.copyfile(image, work / "images" / split / image.name)
            label = image.stem + ".txt"
            shutil.copyfile(data / "labels" / split / label, work / "labels" / split / label)
    (work / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(work),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "crack"},
            }
        ),
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "PYTHONHASHSEED": "42",
        "OMP_NUM_THREADS": "1",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_CONFIG_DIR": str(work / "yolo-settings"),
    }
    for name in ("a", "b"):
        profile = work / f"{name}.yaml"
        profile.write_text(
            yaml.safe_dump(
                {
                    "model": str(initial),
                    "imgsz": 96,
                    "epochs": 1,
                    "batch": 4,
                    "optimizer": "SGD",
                    "project": "run",
                    "name": name,
                    "local_reproducibility": {
                        "seed": 42,
                        "deterministic": True,
                        "workers": 0,
                        "cpu_threads": 1,
                        "mosaic": 0.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        with (work / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "agentic_mlops.cli.main",
                    "train",
                    "--runner",
                    "local-yolo",
                    "--dataset-path",
                    str(work),
                    "--data-yaml",
                    str(work / "data.yaml"),
                    "--training-config",
                    str(profile),
                    "--output-dir",
                    str(work / name),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def verify(work: Path) -> None:
    tensor_digests = [_tensor_digest(work / run / "best.pt") for run in ("a", "b")]
    raw_digests = [_digest(work / run / "best.pt") for run in ("a", "b")]
    metrics = []
    inputs = []
    for run in ("a", "b"):
        report = _read(work / run / "reproducibility.json")
        inputs.append(
            {
                key: report[key]
                for key in (
                    "device",
                    "python",
                    "platform",
                    "packages",
                    "initial_checkpoint_sha256",
                    "dataset_yaml_sha256",
                )
            }
        )
        inputs[-1]["training_config"] = {
            key: value
            for key, value in report["training_config"].items()
            if key not in {"name", "project", "model"}
        }
        with (work / run / "results.csv").open(encoding="utf-8") as file:
            metrics.append(
                [
                    {k.strip(): v for k, v in row.items() if k.strip() != "time"}
                    for row in csv.DictReader(file, skipinitialspace=True)
                ]
            )
    _write(
        work / "paired-proof.json",
        {
            "training_images": 16,
            "train_positive": 8,
            "validation_images": 8,
            "same_recorded_inputs": inputs[0] == inputs[1],
            "equal_checkpoint_tensors": tensor_digests[0] == tensor_digests[1],
            "equal_checkpoint_archive": raw_digests[0] == raw_digests[1],
            "equal_epoch_metrics_excluding_time": metrics[0] == metrics[1],
            "checkpoint_tensor_sha256": tensor_digests,
            "checkpoint_archive_sha256": raw_digests,
            "recorded_inputs": inputs[0],
            "epoch_metrics": metrics,
        },
    )


def score(work: Path, dev: Path, holdout: Path) -> None:
    development_policy = _POLICY.model_copy(update={"dataset_id": "nccd-development-seed42-blocks"})
    training_inputs = work / "images" / "train"
    sizes = (96, 192)
    dev_rows = [
        _measure(work, "a", size, dev, development_policy, training_inputs=training_inputs)
        for size in sizes
    ]
    eligible = [row for row in dev_rows if row["diagnostic_point_budgets_met"]]
    chosen = min(eligible, key=lambda row: (row["miss_rate"], row["imgsz"]), default=None)
    frozen = work / "smoke-selection.json"
    _write(frozen, {"rows": dev_rows, "selected_imgsz": chosen["imgsz"] if chosen else None})
    external = [
        _measure(work, "a", size, holdout, _POLICY, training_inputs=training_inputs)
        for size in sizes
    ]
    _write(
        work / "smoke-external.json",
        {
            "policy": _POLICY.model_dump(),
            "selection_sha256": _digest(frozen),
            "manifest_sha256": _digest(holdout / "manifest.json"),
            "selected_imgsz": chosen["imgsz"] if chosen else None,
            "issue": "diagnostic only; independent photo sample is smaller than release minimum",
            "rows": external,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    stage = parser.add_subparsers(dest="stage", required=True)
    stage.add_parser("train").add_argument("data", type=Path)
    stage.add_parser("verify")
    scoring = stage.add_parser("score")
    scoring.add_argument("development", type=Path)
    scoring.add_argument("holdout", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.stage == "train":
        train(args.data.resolve(), work)
    elif args.stage == "verify":
        verify(work)
    else:
        score(work, args.development.resolve(), args.holdout.resolve())


if __name__ == "__main__":
    main()
