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

## Operating-point validation on a separate source

The 8-epoch checkpoint was reproduced with the same validation metrics as the
original run. Calibration used only the 128 Crack-Seg validation images:
select the threshold with the fewest missed boxes among options with at most
one unmatched box per image. At 0.20, misses fell from 78/164 to 69/164 versus
0.25; unmatched detections rose from 0.656 to 1.000 per image. Only one validation
image had no labels, so that split is not suitable for estimating false alarms
on clean surfaces.

The frozen 0.20 threshold was then evaluated once on a separately sourced
[NCCD-PF](https://zenodo.org/records/8215100) sample (CC BY 4.0): 120 images
with nonempty masks and 120 with empty masks. Each nonempty mask produced one
bounding region enclosing all its positive pixels. Sampling used seed 42 and
excluded exact encoded-image duplicates from the original Crack-Seg archive.
This is a balanced stress test, not an estimate of real-world defect prevalence.

The model missed **68 of 120 annotated regions (56.7%)**, produced 56 unmatched
detections across 240 images (0.233 per image), and alerted on **7 of 120 clean**
images (5.8%). Warm CPU p95 was **40.1 ms** over 720 timed predictions.
The detector failed the illustrative **30% maximum miss rate**; the orchestrator
blocked the workflow before approval. Missing operating-point evidence also
blocked the workflow. See [the measured decision](operating_point_results.json).

### Reproduce the operating-point check

Continue in the same scratch directory after the earlier run. The new
evaluation config defines the dataset ID, frozen threshold, matching IoU,
coverage minima, and budgets. The report binds the measured counts to the
weights SHA-256. Configure these values for your own use case; the example
limits are not production requirements.

```bash
curl -fL https://zenodo.org/records/8215100/files/NCCD-PF_Dataset.zip -o inputs/nccd.zip
printf '718ca0c784db48aae62fc2fbc6c98680e9dcfe3c19c174279ec73a57138c5352  inputs/nccd.zip\n' | sha256sum -c
.venv/bin/python "$demo/prepare_external.py" inputs/nccd.zip inputs/crack-seg.zip external
weights=training/checkpoints/weights/last.pt
.venv/bin/python "$demo/sweep.py" dataset val "$weights" crack-seg-val-128 calibration.json \
  --confidence .03 .05 .075 .10 .125 .15 .175 .20 .25 .30 .40 .50
.venv/bin/python "$demo/select_threshold.py" calibration.json
.venv/bin/python "$demo/sweep.py" external test "$weights" nccd-pf-8215100-seed42-120x2 external.json \
  --confidence .20
.venv/bin/python "$demo/measure.py" external "$weights" latency.json --confidence .20
ms="$(.venv/bin/python -c 'import json; print(json.load(open("latency.json"))["p95_ms"])')"
.venv/bin/agentic-mlops model-decision output/candidate/evaluation_report.json \
  --baseline-report output/reference/evaluation_report.json \
  --evaluation-config "$demo/operating_point_eval.yaml" --promotion-policy "$demo/demo_policy.yaml" \
  --operating-point-report external.json --measured-latency-ms "$ms" --output-dir output/external-decision
.venv/bin/python "$demo/replay.py" output/candidate/evaluation_report.json \
  output/reference/evaluation_report.json "$demo/demo_policy.yaml" "$demo/operating_point_eval.yaml" \
  output/runs external_policy --latency "$ms" --operating-point-report external.json
```

For your own workflow, set the optional operating-point config plus the
operating_point_report_path in orchestrator YAML and include the model_decision
step. Runs without this config are unchanged.
