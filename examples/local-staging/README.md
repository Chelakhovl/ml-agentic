# Local staging scoring and rollback rehearsal

This is an end-to-end check of local release packaging and real inference,
not a production release or proof of a cloud deployment. The endpoint is
bound to the host's loopback address on an ephemeral port, serves a single
pinned public fixture, and stops when the rehearsal exits. It calls this
repository's managed endpoint scoring entry points (`azure_jobs.score.init`
and `run`), but uses a local HTTP adapter with telemetry disabled. It does
not contact Azure ML, register a model, or route any outside traffic.

Install the project and a supported CPU PyTorch build. The following
combination is suitable on Linux:

```shell
python -m pip install .
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics==8.3.228
python examples/local-staging/rehearse.py \
  --fixtures /tmp/mlops-golden-assets --work-dir /tmp/mlops-stage-check-01 --download-fixtures
```

`--work-dir` must be a new directory. Omit `--download-fixtures` to reuse the
already downloaded fixtures without a network fetch. Fixture filenames,
source URLs and exact SHA-256 digests are pinned in the script. The public
Ultralytics files are downloaded only into the selected directory, not
bundled in this repository; retain their upstream usage terms and do not
substitute unrelated weights.

The acceptance contract is:

1. The local deployment backend copies the pinned YOLO11n detector as
   release 1. Verify the release and checkpoint digest over HTTP and score
   the pinned bus image. A bus (COCO class 5) must be detected with confidence
   at least 0.65.
2. Attach the pinned YOLO11n classifier as release 2. This deliberately
   represents an incompatible model under the same detection endpoint:
   it is nonempty, loads and answers HTTP, but returns no detection boxes.
   A green file smoke or HTTP 200 alone is not sufficient.
3. Reject release 2 at the golden scoring gate; restore the original
   release pointer and reload release 1. Recheck its identity and confirm
   that the *same endpoint URL* scores the fixture with the original output.

Inspect `staging_report.json` in the work directory. The report stores each
live scoring response, model/fixture digests, why the candidate was blocked,
and the restored release response. The command returns nonzero if any check
fails or if the intentionally incompatible candidate unexpectedly passes.
The fast tests use a stand-in scorer to cover state transitions and failure
handling; this standalone command exercises actual YOLO inference.

This verifies one golden image, not model quality across a dataset. It also
does not verify cloud networking, managed serving environment, canary
traffic, Azure credentials, or cloud rollback.

Verified with Python 3.12.16, Ultralytics 8.3.228 and CPU PyTorch 2.8.0 on the
pinned fixture: release 1 emitted five detections including bus confidence
0.9402, release 2 emitted none and was rejected, and restored release 1
returned the same five detections and checkpoint SHA-256 as its initial response.
