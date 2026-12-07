from pathlib import Path
import os
import sys

import torch
from ultralytics import YOLO

def main() -> None:
    data, weights, output = map(lambda x: Path(x).resolve(), sys.argv[1:4])
    torch.set_num_threads(4)
    YOLO(str(weights)).train(
        data=str(data), epochs=8, imgsz=256, batch=16, device="cpu", workers=0,
        seed=42, deterministic=True, save_period=1, cache=False, amp=False,
        project=str(output.parent), name=output.name, plots=False, mosaic=0.0,
    )

if __name__ == "__main__":
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    main()
