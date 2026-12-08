# Crack detector repeatability and resolution experiment

The project can now pass explicit, opt-in CPU settings to the actual
`agentic-mlops train --runner local-yolo` entry point, also used by browser-managed
local runs. Use this block in the existing training YAML:

```yaml
local_reproducibility:
  seed: 42
  deterministic: true
  workers: 0
  cpu_threads: 2
  mosaic: 0.0
```

This selects CPU, disables mixed precision, dataset image caching, and training plots, and writes
`reproducibility.json` in training artifacts with the requested settings,
Python and package versions, and SHA-256 of the local starting checkpoint,
dataset YAML, and emitted model files. An automatically fetched model resolves
to a null starting hash in this report; choose absolute, content-verified local
weights for a repeatability test. Browser jobs additionally pin the dataset and
configuration bytes in their run snapshot. These controls do not promise the
same results on another operating system, machine, package version or device.

## What was verified

See [RESULTS.md](RESULTS.md) for the completed small CPU repeatability proof and
unseen holdout. The larger YOLO11n 256/512 study below is a runnable protocol,
not a benchmark that completed.

After the archive preparation commands below, use this shorter run to repeat the
verified smoke experiment. It generates its own tiny YOLO architecture and
initial checkpoint; the official YOLO11n weights are only needed by the larger
protocol.

```sh
PYTHONHASHSEED=42 OMP_NUM_THREADS=1 YOLO_AUTOINSTALL=false \
  python examples/crack-repeatability/smoke.py "$WORK/smoke" train "$WORK/train"
python examples/crack-repeatability/smoke.py "$WORK/smoke" verify
python examples/crack-repeatability/smoke.py "$WORK/smoke" score "$WORK/dev" "$WORK/masonry"
```

## Larger YOLO11n protocol

- Training and development: [NCCD-PF v1.0](https://zenodo.org/records/8215100),
  Karolina Tomaszkiewicz and Tomasz Owerko, CC BY 4.0. Choose 24 positive and 24
  clean examples for training and 12 of each for development; split by contiguous
  filename blocks to reduce adjacent-patch leakage. Exact duplicates are
  excluded. The release has no source-scene IDs, so development is not evidence
  of site independence. A nonempty mask yields one union box and an empty mask
  yields an explicit empty YOLO label.
- Independent stress set: [Annotated Image Dataset of Masonry Building Cracks](https://zenodo.org/records/18458458),
  Katherine A. Storey and Andrew L. Snowball, CC BY 4.0. No image from this
  source is used in training, development or variant selection. A fixed seed
  chooses up to one 384-pixel tile per original photo, 20 nonempty and 20 empty
  tiles from 40 distinct photos. Each source photo and mask is resized to
  768×768 before cropping. Positive tiles must have at least 16 foreground
  mask pixels. This probes generalization from narrow concrete defects to UK
  residential masonry; the balanced sample does not estimate real-world
  prevalence or represent a validated structural inspection.
- Two separate 256-pixel, three-epoch training runs start from the same pinned YOLO11n
  checkpoint. Compare state-dict tensor bytes and per-epoch metrics; timing and
  archive metadata are intentionally not part of that equality. One additional
  512-pixel model tests whether training at higher resolution helps. The
  development comparison also tests 512-pixel inference on the unchanged
  256-pixel model. Choose by lowest miss rate under the same false-positive,
  clean-alert and latency budgets, preferring lower resolution on ties. Freeze
  the development decision before accessing external predictions.
- Frozen operating point: confidence 0.20, class-aware one-to-one match at box
  IoU 0.50, NMS IoU 0.70 and warm CPU inference with two PyTorch threads.
  The release limits remain **30%** maximum miss rate, **1** extra box/image,
  **15%** maximum alerts on clean images, **200 ms** maximum p95, and at least
  **100** labeled boxes and **100** clean images. The 40-photo stress test
  cannot satisfy these minimum evidence counts; it is diagnostic only.
- No parameter or confidence tuning uses the external tiles. All comparisons
  use the same tile labels and class-aware evaluator already reused in the
  web policy. A missed box is not a structural diagnosis.

## Reproduce

On a CPU environment with Python 3.12, install the repository and the reviewed
Torch CPU wheel plus the other versions recorded in the result:

```sh
python -m pip install "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[vision]" "ultralytics==8.3.228"
```

Download archives from the dataset publishers into `$WORK` (outside the repo).
Use the files and publisher digests below. No photos, labels, downloaded
checkpoints or newly trained weights are included in the repository. Ultralytics
and its checkpoints have separate licensing terms.

| File | Source | Digest |
| --- | --- | --- |
| `nccd.zip` | [NCCD-PF_Dataset.zip](https://zenodo.org/records/8215100/files/NCCD-PF_Dataset.zip) | MD5 `ca7bf252351bfb191b20d0a13ee9cedf` |
| `masonry_images.zip` | [masonry_crack_images.zip](https://zenodo.org/records/18458458/files/masonry_crack_images.zip) | MD5 `434dd20461bc9ea5332beca8750e538e` |
| `masonry_masks.zip` | [masonry_crack_masks.zip](https://zenodo.org/records/18458458/files/masonry_crack_masks.zip) | MD5 `55e28405cd2d716f79da0b5bf1dcea7c` |
| `yolo11n.pt` | [Ultralytics v8.3.0 release](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

```sh
python examples/crack-repeatability/prepare.py nccd "$WORK/nccd.zip" "$WORK/train" "$WORK/dev"
python examples/crack-repeatability/experiment.py "$WORK" train
python examples/crack-repeatability/experiment.py "$WORK" repeatability
python examples/crack-repeatability/experiment.py "$WORK" development
python examples/crack-repeatability/prepare.py masonry "$WORK/masonry_masks.zip" "$WORK/plan.json" \
  --images "$WORK/masonry_images.zip" --output "$WORK/masonry"
python examples/crack-repeatability/experiment.py "$WORK" external
```

### Run the larger study on a GPU

Use a fresh working directory with `train/`, `dev/` and the verified
`yolo11n.pt` prepared as above. Install a CUDA-enabled PyTorch build compatible
with the runner and keep the Ultralytics release used by this protocol.

```sh
# Select one GPU on a multi-GPU host (index 0 here is an example).
CUDA_VISIBLE_DEVICES=0 python examples/crack-repeatability/experiment.py "$WORK" train --device cuda
python examples/crack-repeatability/experiment.py "$WORK" repeatability
python examples/crack-repeatability/experiment.py "$WORK" development
```

A CUDA request fails when no GPU or multiple GPUs are visible, or if the trainer
reports a different device. The recorded training evidence gives the PyTorch
CUDA version, GPU model and compute capability; it does not promise numerical
identity across GPU models or driver stacks. Only training uses CUDA here.
Operating-point comparisons still measure CPU latency so the existing 200 ms
budget remains meaningful. Run external assessment only after the development
choice is frozen, and use a new independent release-sized sample for a release
decision. The 40-photo stress set already used in the smoke run remains a
diagnostic set only.

For the recorded smoke holdout, only required photo entry byte ranges were
downloaded because the complete photo archive was large. HTTP response ranges
and each selected member's normal ZIP CRC were verified. The full photo archive
MD5 was not verified on that partial copy. The complete mask and NCCD-PF
archives and initial checkpoint were verified. Runtime, I/O and concurrent CPU
load affect latency; compare p95 only under matching conditions.
