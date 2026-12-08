"""Azure ML job entry script — runs on Azure compute.

Invoked by AzureMLTrainingRunner via CommandJob:
  python train_yolo.py
    --dataset-path ${{inputs.dataset}}
    --data-yaml    ${{inputs.data_yaml}}
    --model        yolo11n.pt
    --epochs       1
    --imgsz        320
    --batch        4
    --device       cpu
    --patience     20
    --output-dir   ${{outputs.model_output}}

The dataset-path comes from the Azure-mounted input URI, not a Windows local path.
A runtime data.yaml is generated pointing at that mount path so no local paths leak in.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

if __package__:
    from .azure_job_runtime import (
        hash_file,
        runtime_data_yaml,
        runtime_device,
        verify_actual_device,
        verify_data,
        write_runtime_receipt,
    )
else:
    from azure_job_runtime import (
        hash_file,
        runtime_data_yaml,
        runtime_device,
        verify_actual_device,
        verify_data,
        write_runtime_receipt,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO training entry script for Azure ML")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--data-yaml", required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--dataset-sha256")
    parser.add_argument("--data-yaml-sha256")
    parser.add_argument("--weights-sha256")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    verified = verify_data(
        args.dataset_path, args.data_yaml, args.dataset_sha256, args.data_yaml_sha256
    )
    runtime_yaml = runtime_data_yaml(args.dataset_path, args.data_yaml, output_dir)
    selected_device = runtime_device(args.device)

    try:
        from ultralytics import YOLO, settings  # noqa: PLC0415

        settings.update({"mlflow": False})

        if args.weights_sha256 and hash_file(Path(args.model)) != args.weights_sha256:
            raise ValueError("Training seed differs from submitted checkpoint.")
        model = YOLO(args.model)

        def check_trainer(trainer) -> None:
            verify_actual_device(args.device, trainer.device)

        model.add_callback("on_train_start", check_trainer)
        model.train(
            data=str(runtime_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=selected_device,
            patience=args.patience,
            optimizer=args.optimizer,
            project=str(output_dir),
            name="run",
        )
        actual_device = verify_actual_device(args.device, model.trainer.device)
        save_dir = Path(model.trainer.save_dir)
    except Exception as exc:
        print(f"ERROR: YOLO training failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if not (save_dir / "weights" / "best.pt").is_file():
        raise RuntimeError("Training did not produce a best.pt checkpoint.")

    for weight_name in ("best.pt", "last.pt"):
        src = save_dir / "weights" / weight_name
        if src.exists():
            shutil.copy2(src, output_dir / weight_name)

    for fname in ("results.csv", "args.yaml"):
        src = save_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    for plot in save_dir.glob("*.png"):
        shutil.copy2(plot, output_dir / plot.name)

    write_runtime_receipt(output_dir, args.device, actual_device, output_dir / "best.pt", verified)
    print(f"Training complete. Artifacts written to {output_dir}")
    sys.exit(0)


if __name__ == "__main__":
    main()
