"""Run seeded detector training and a separate frozen operating-point comparison."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path

import yaml

from agentic_mlops.contracts.operating_point import OperatingPointPolicy
from agentic_mlops.tools.browser_operating_point import measure_holdout
from agentic_mlops.tools.operating_point import assess_operating_point

_CHOICES = {"reference": 256, "repeat": 256, "high-res": 512}
_POLICY = OperatingPointPolicy(
    dataset_id="uk-masonry-18458458-seed91-20x2",
    confidence=0.20,
    match_iou=0.50,
    max_miss_rate=0.30,
    max_false_positives_per_image=1.0,
    max_negative_alert_rate=0.15,
    min_labeled_defects=100,
    min_negative_images=100,
)
_LATENCY_LIMIT_MS = 200.0


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def train(work: Path, name: str, device: str = "cpu") -> None:
    weights = work / "yolo11n.pt"
    if _digest(weights) != "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1":
        raise ValueError("Expected the reviewed Ultralytics v8.3.0 YOLO11n checkpoint.")
    config = work / f"{name}.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": str(weights),
                "imgsz": _CHOICES[name],
                "epochs": 3,
                "batch": 8,
                "optimizer": "SGD",
                "patience": 20,
                "project": "train",
                "name": name,
                "local_reproducibility": {
                    "device": device,
                    "seed": 42,
                    "deterministic": True,
                    "workers": 0,
                    "cpu_threads": 2,
                    "mosaic": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    data = work / "train"
    env = {
        **os.environ,
        "PYTHONHASHSEED": "42",
        "OMP_NUM_THREADS": "2",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_CONFIG_DIR": str(work / f"yolo-settings-{name}"),
    }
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
                str(data),
                "--data-yaml",
                str(data / "data.yaml"),
                "--training-config",
                str(config),
                "--output-dir",
                str(work / name),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def _tensor_digest(path: Path) -> str:
    """Omit timestamps/container metadata; compare the state-dict tensors exactly."""
    from ultralytics import YOLO

    digest = sha256()
    state = YOLO(str(path)).model.state_dict()
    for name, tensor in sorted(state.items()):
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def repeatability(work: Path) -> None:
    runs = ("reference", "repeat")
    weights = [_tensor_digest(work / name / "best.pt") for name in runs]
    raw_archives = [_digest(work / name / "best.pt") for name in runs]
    rows = []
    manifests = [_read(work / name / "reproducibility.json") for name in runs]
    for name in runs:
        with (work / name / "results.csv").open(encoding="utf-8") as handle:
            rows.append(
                [
                    {key.strip(): value for key, value in row.items() if key.strip() != "time"}
                    for row in csv.DictReader(handle, skipinitialspace=True)
                ]
            )
    inputs = [
        {
            key: item.get(key)
            for key in (
                "device",
                "platform",
                "cuda_runtime",
                "gpu_name",
                "gpu_compute_capability",
                "gpu_memory_bytes",
                "python",
                "packages",
                "dataset_yaml_sha256",
                "initial_checkpoint_sha256",
            )
        }
        for item in manifests
    ]
    configurations = [
        {
            key: value
            for key, value in manifest["training_config"].items()
            if key not in {"project", "name"}
        }
        for manifest in manifests
    ]
    _write(
        work / "repeatability.json",
        {
            "runs": list(runs),
            "same_recorded_inputs": inputs[0] == inputs[1]
            and configurations[0] == configurations[1],
            "equal_training_csv_excluding_time": rows[0] == rows[1],
            "equal_state_dict_tensors": weights[0] == weights[1],
            "equal_weight_archives": raw_archives[0] == raw_archives[1],
            "checkpoint_tensor_sha256": weights,
            "checkpoint_archive_sha256": raw_archives,
            "recorded_inputs": inputs[0],
            "training_manifest_sha256": _digest(work / "train" / "manifest.json"),
            "hardware": manifests[0]["platform"],
        },
    )


def _measure(
    work: Path,
    name: str,
    size: int,
    holdout: Path,
    policy: OperatingPointPolicy,
    *,
    training_inputs: Path | None = None,
) -> dict:
    import cv2
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    weights = work / name / "best.pt"
    if training_inputs is None:
        training_inputs = work / ("train/images/train" if holdout.name == "dev" else "train")
    report, p95 = measure_holdout(holdout, training_inputs, weights, policy, imgsz=size)
    output = work / f"{holdout.name}-{name}-{size}.json"
    output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    assessment = assess_operating_point(policy, str(output), str(weights))
    miss_rate = report.missed_defects / report.labeled_defects
    return {
        "run": name,
        "imgsz": size,
        "report": report.model_dump(),
        "miss_rate": miss_rate,
        "false_positives_per_image": report.false_positives / report.images,
        "negative_alert_rate": report.negative_images_with_detections / report.negative_images,
        "cpu_warm_p95_ms": round(p95, 3),
        "diagnostic_point_budgets_met": (
            report.false_positives / report.images <= policy.max_false_positives_per_image
            and report.negative_images_with_detections / report.negative_images
            <= policy.max_negative_alert_rate
            and p95 <= _LATENCY_LIMIT_MS
        ),
        "passes_release_operating_point": not (assessment.failed or assessment.missing)
        and p95 <= _LATENCY_LIMIT_MS,
        "passed": assessment.passed,
        "failed": assessment.failed,
        "missing": assessment.missing,
    }


def development(work: Path) -> None:
    ref = ("reference", 256)
    alternatives = [("reference", 512), ("high-res", 512)]
    policy = _POLICY.model_copy(update={"dataset_id": "nccd-development-seed42-blocks"})
    rows = [_measure(work, name, size, work / "dev", policy) for name, size in [ref, *alternatives]]
    # Declare eligibility using the same false-alert and latency budgets, then
    # compare misses, preferring lower resolution for equivalent scores.
    eligible = [row for row in rows if row["diagnostic_point_budgets_met"]]
    best = min(
        eligible,
        key=lambda row: (row["miss_rate"], row["imgsz"], row["run"] != "reference"),
        default=None,
    )
    _write(work / "selection.json", {"rows": rows, "selected": best, "source": "development only"})


def external(work: Path) -> None:
    freeze = _read(work / "selection.json")
    choice = freeze["selected"]
    for run in freeze["rows"]:
        if run["report"]["model_sha256"] != _digest(work / run["run"] / "best.pt"):
            raise ValueError("A checkpoint changed after the development results were frozen.")
    if choice is None:
        preferences = [("reference", 256)]
    else:
        name = choice["run"]
        size = choice["imgsz"]
        preferences = list(dict.fromkeys([("reference", 256), (name, size)]))
    # Evaluate the preregistered resolution alternatives side-by-side for diagnosis,
    # even if the development-selected config was the original reference. They
    # cannot become eligible post hoc and do not drive tuning on this test set.
    variants = list(dict.fromkeys([*preferences, ("reference", 512), ("high-res", 512)]))
    rows = [_measure(work, name, size, work / "masonry", _POLICY) for name, size in variants]
    _write(
        work / "external.json",
        {
            "policy": _POLICY.model_dump(),
            "latency_limit_ms": _LATENCY_LIMIT_MS,
            "selected": {"run": choice["run"], "imgsz": choice["imgsz"]} if choice else None,
            "selection_sha256": _digest(work / "selection.json"),
            "manifest_sha256": _digest(work / "masonry" / "manifest.json"),
            "rows": rows,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("train", "repeatability", "development", "external"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.device == "cuda" and args.stage != "train":
        parser.error("--device cuda only applies to training; assessment stays on CPU")
    if args.stage == "train":
        if args.device == "cuda":
            if args.jobs != 1:
                parser.error("CUDA training uses one job at a time")
            try:
                import torch
            except ImportError:
                parser.error("Install a CUDA-capable PyTorch build on the training machine")
            if (
                not torch.version.cuda
                or not torch.cuda.is_available()
                or torch.cuda.device_count() != 1
            ):
                parser.error("CUDA requires exactly one visible GPU; refusing CPU fallback")
        if any((work / name).exists() for name in _CHOICES):
            parser.error("Use a fresh work directory; refusing to overwrite existing trials")
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda name: train(work, name, args.device), _CHOICES))
    elif args.stage == "repeatability":
        repeatability(work)
    elif args.stage == "development":
        development(work)
    elif args.stage == "external":
        external(work)


if __name__ == "__main__":
    main()
