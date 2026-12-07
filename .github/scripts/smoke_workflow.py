"""Run the installed CLI on a synthetic dataset without network or model training."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import yaml
from PIL import Image


def main() -> None:
    target = Path(sys.argv[1]).resolve()
    target.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix="run-", dir=target))
    repo = Path(__file__).resolve().parents[2]
    dataset = workspace / "dataset"
    for split_index, split in enumerate(("train", "val")):
        for index in range(3):
            image = dataset / "images" / split / f"sample-{index}.png"
            label = dataset / "labels" / split / f"sample-{index}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (50 * (index + 1), 100 * split_index, 0)).save(image)
            label.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")

    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "defect"},
            }
        ),
        encoding="utf-8",
    )
    config = workspace / "orchestrator.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                # Dry-run training does not produce weights for model registration.
                "steps": [
                    "dataset_validation",
                    "training",
                    "evaluation",
                    "approval",
                ],
                "dry_run": True,
                "dataset_path": str(dataset),
                "data_yaml_path": str(data_yaml),
                "training_config_path": str(repo / "configs/training.example.yaml"),
                "promotion_policy_path": str(repo / "configs/promotion_policy_smoke.yaml"),
                "interactive_approval": False,
                "approval_action": "approve_model",
            }
        ),
        encoding="utf-8",
    )
    workflow_id = "ci_smoke"
    runs_dir = workspace / "runs"
    subprocess.run(["agentic-mlops", "lint-config", str(config), "--strict"], check=True)
    result = subprocess.run(
        [
            "agentic-mlops",
            "run-workflow",
            "--config",
            str(config),
            "--workflow-id",
            workflow_id,
            "--runs-dir",
            str(runs_dir),
            "--format",
            "json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    payload = json.loads(result.stdout)
    if not payload.get("success") or payload.get("status") != "completed":
        raise SystemExit(f"Unexpected JSON result: {payload}")
    state = json.loads((runs_dir / workflow_id / "state.json").read_text(encoding="utf-8"))
    if state["status"] != "completed":
        raise SystemExit(f"Smoke workflow did not complete: {state['status']}")


if __name__ == "__main__":
    main()
