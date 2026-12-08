# Browser training: pinned dataset versions and release evidence

Add an optional `dataset_version` (a human-readable release label) to a
server-owned training catalog profile. The dashboard independently records the
dataset's SHA-256 identity and configuration file checksums at submission.
Without a label it displays the digest prefix as the version. The worker rejects
changed inputs before execution or resuming for approval. Use an immutable
local copy of each dataset; do not edit it while a job is running.

The dataset follows YOLO's directory layout. When `data_yaml` specifies a
`path`, give the absolute root matching `dataset_path`; train, val and test
entries must name directories contained by that root (no external file lists or
symlinks). If `path` is omitted, place the YAML at the dataset root. YOLO's
regenerated label caches are excluded from the identity.

**Replay this version** is available on finished jobs whose training YAML
points to an absolute local model checkpoint. It submits the original pinned
dataset, configuration and checkpoint as a new job, not the catalog's latest
settings. If anything changed, replay is rejected. Approval is never inherited.
Replay does not claim deterministic outputs across changed hardware, dependency
versions or random seeds.

## Fixed operating-point evidence

A profile with `evaluation_config` defining the existing `operating_point`
policy must also specify exactly one evidence source:

- `operating_point_dataset`: a separate held-out YOLO directory, with images
  under `images/test` and corresponding YOLO box labels under `labels/test`.
  Provide an explicit empty label file for each verified clean image. Class IDs
  must match the model's training vocabulary. The configured dataset ID is the
  operator's identifier for that holdout; use a new ID for a changed holdout.
- `operating_point_report`: an existing audited JSON report conforming to
  `OperatingPointReport`. This is useful only if it matches the exact candidate
  checkpoint bytes and the configured dataset, confidence and matching IoU.
  A report from an earlier model will not carry approval forward.

For a holdout profile, the worker measures the candidate at the fixed confidence,
class-aware box IoU and evaluation image size from the evaluation policy. It
rejects exact image duplicates across training and holdout or within the holdout.
The calculation uses score-ordered one-to-one matches, CPU inference with NMS
IoU fixed at 0.70, one image per request, and an observed warm CPU p95 after four
warm-up predictions. This is not a guarantee that similar photos are independent
or that production latency will match the local result.

The decision consumes evidence bound to the candidate SHA-256 and enforces the
same core miss-rate, false-positive and negative-image limits. Missing/mismatched
evidence, too few labels or clean images, and budget failures cannot expose
the manual approval form. Passing the measurements still requires a human.
