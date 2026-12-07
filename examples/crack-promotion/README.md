# Crack detection: model promotion demo

This example uses real photos and real model evaluation to demonstrate release
checks. It is not a building-safety assessment or a production detector.
[Machine-readable results and decisions](results.json).

## Reproduce on Linux x86_64 / Python 3.12

Run from the repository root. The original measurements used project commit
[31f5d43](https://github.com/Chelakhovl/ml-agentic/tree/31f5d433ab7244778b7c100586bae91f3042614b).
Download the public inputs into a scratch directory; images and model weights are
not committed here.

```bash
repo="$PWD"
demo="$repo/examples/crack-promotion"
work="$(mktemp -d)"
cd "$work"
python3.12 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.8.0+cpu torchvision==0.23.0+cpu
.venv/bin/pip install ultralytics==8.3.228 -e "$repo"

mkdir -p inputs
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip \
  -o inputs/crack-seg.zip
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt \
  -o inputs/yolo11n.pt
sha256sum -c "$demo/checksums.txt"
.venv/bin/python "$demo/prepare.py" inputs/crack-seg.zip dataset

export YOLO_CONFIG_DIR="$work/yolo-config"
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python "$demo/train.py" dataset/train.yaml inputs/yolo11n.pt training/checkpoints
bash "$demo/run_evaluation.sh" .venv/bin dataset training/checkpoints/weights/epoch0.pt \
  training/checkpoints/weights/last.pt output
```

The scripts write evaluation, benchmark, decision, and workflow artifacts to
output/. Versions, hardware and timing conditions can change the numbers.

## What is measured

- [Crack-Seg](https://docs.ultralytics.com/datasets/segment/crack-seg) annotations are
  polygons; the script converts them to tight bounding boxes. The [original dataset
  page](https://universe.roboflow.com/university-bswxt/crack-bphdr) lists Public Domain.
- Seed 42, official splits, 448 train / 128 validation / 111 held-out images.
  Exact duplicates and filename variants are excluded across splits; near-duplicate
  scenes and site-level overlap were not independently ruled out.
- Misses are unmatched target boxes at confidence 0.25 and box IoU ≥ 0.50.
  Unmatched predictions are counted separately. There are no crack-free images
  in this holdout, so this does not establish a background-only false-alarm rate.
- CPU p95 uses the in-memory prediction call (preprocessing, inference and
  postprocessing), excluding file decoding. Batch size 1, input size 256,
  two PyTorch CPU threads, 12 warmups and 333 timed predictions per checkpoint.
- The evaluate and model-decision commands are the actual project CLI.
  The replay script feeds a saved, real evaluation report into the orchestrator's
  decision and approval stages without retraining. The early checkpoint failed
  evaluation, the final checkpoint reached pending human approval, and the same
  final checkpoint without latency evidence was blocked. No approval,
  registration, or deployment took place.
- The numerical limits are illustrative and fixed before held-out evaluation.
  eval.yaml sets the quality floors and latency budget; demo_policy.yaml
  requires improvement over baseline. reference_eval.yaml measures the old
  baseline with permissive thresholds, not as a candidate for release.
