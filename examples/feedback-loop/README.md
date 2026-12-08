# Reviewed feedback loop (local, offline comparison)

Monitoring points to ambiguous images; it cannot tell a real missed defect from a clean
image. This pipeline does not turn unreviewed or missing labels into negatives or promote
a model. It needs trusted local YOLO checkpoints and authorized images/labels.

```bash
pip install -e ".[vision]"
agentic-mlops monitor predictions.jsonl --endpoint-name inspection --model-version v1 \
  --output-dir feedback/monitor
agentic-mlops feedback queue feedback/monitor original-images feedback/pending.json
```

The queue hashes the monitor report, hard-sample manifest and each source image.
Review the actual pictures, save a **separate copy** of the JSON, set `reviewer` to the
reviewer's name/ID, and complete every entry exactly once:

- `positive`: write the human-corrected YOLO box labels; set `label_sha256` to the SHA-256
  of that file (e.g. `sha256sum reviewed-labels/site/inspection-32.txt`).
- `negative`: create an explicitly empty YOLO label after confirming the picture is clean
  and record its SHA-256. Missing labels are not clean samples.
- `exclude`: leave `label_sha256` null. Use this for unusable or questionable pictures.

Label paths mirror image IDs, with their extension replaced by `.txt`. Identity is an operator
attestation, not an authenticated signature. Restrict and protect these artifacts like your
source training data. Only include images you have permission to retain and train on.

```bash
agentic-mlops feedback version feedback/monitor original-images reviewed-labels \
  feedback/reviewed.json base-dataset feedback/v2
pip install ultralytics  # install a trusted project-approved version
agentic-mlops feedback train feedback/v2 train-config.yaml released-best.pt released-v1 \
  feedback/train-v2
agentic-mlops feedback compare feedback/v2 feedback/train-v2 released-best.pt \
  independent-holdout fixed-operating-point.yaml feedback/comparison-v2 --imgsz 640
```

- Versioning copies the base. It adds accepted, byte-matched images **only to train**.
  Repeated image content or changes to approved files are blocked. Use a self-contained YOLO
  dataset with relative `train: images/train`, `val: images/val`, and ordered `names` in
  `data.yaml`. Keep val/test frozen. To build the next version, use the prior version's
  `dataset/` as the base; its prior identity is verified and recorded.
- Training starts from the supplied trusted baseline weights, uses an isolated copy without stale label caches, and records
  the exact dataset version, run ID, config, baseline and candidate SHA-256s.
- Comparison uses identical confidence, box-matching IoU, image size and holdout for both
  models. The independent holdout needs `images/test`, explicit `labels/test` (including empty
  labels for verified-clean images), and its own `data.yaml` with the same class order as both checkpoints and the training dataset. Exact
  train/holdout duplicates are blocked; still keep holdout sites/sessions independent, since
  hashing cannot detect resized images, near-duplicates or shared capture conditions.
- Keep limits fixed in an `OperatingPointPolicy` YAML (for an example see the
  [crack-promotion demo](../crack-promotion/README.md)). Read sample counts, miss rate,
  false positives per image, clean-image alert rate and measured CPU p95 from
  `comparison.json`. Missing evidence and policy failures preserve the report but return nonzero. A policy pass means
  `needs_human_review`, not approval. No registration, deployment or configuration change
  happens here.
- Output directories/records are never overwritten. SHA-256 detects ordinary changes
  and binds the dataset, baseline, checkpoint, holdout and policy used for comparison;
  this is not a signed or write-once external audit store. For audits, archive records
  and protect them from edits with your artifact-store permissions.

## Synthetic smoke fixture (no GPU, no cloud)

```bash
python examples/active_learning_loop.py /tmp/feedback-synthetic
# Optional: exercise real local training + benchmark with a trusted YOLO .pt.
d=/tmp/feedback-synthetic
# Start from trusted yolo11n.pt, then train a class-compatible fixture baseline.
agentic-mlops train --dataset-path "$d/base" --data-yaml "$d/base-training-data.yaml" \
  --training-config "$d/training.yaml" --runner local-yolo --output-dir "$d/baseline"
agentic-mlops feedback train "$d/version" "$d/training.yaml" "$d/baseline/best.pt" \
  fixture-baseline "$d/run"
agentic-mlops feedback compare "$d/version" "$d/run" "$d/baseline/best.pt" "$d/holdout" \
  "$d/policy.yaml" "$d/benchmark" --imgsz 96
```

The synthetic fixture illustrates the mechanics. Two holdout images cannot establish production
quality; use a representative independent holdout and document why your minimum sample counts
and operating limits are suitable before bringing a real candidate to review.

Recorded local smoke: the reviewed snapshot was versioned, both checkpoints were
trained with CPU YOLO, and both made predictions on the same two independent
synthetic fixture images. Each missed the only positive and produced no alert on
the clean image. The comparison wrote the measurement and exited 1 with
`policy_failed`; nothing was registered or released. This verifies the rejection
path, not field accuracy.
