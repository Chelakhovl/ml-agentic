# Verified CPU repeatability proof and unseen holdout

Two real local CLI runs trained a deliberately small YOLO detection network
for one epoch. Both used the same seeded initial artifact, 16 NCCD-PF training
patches (8 positive and 8 clean), and 8 NCCD-PF validation patches. The
[paired proof](results/paired-proof.json) captures both successful runs:

- Python 3.12.16, Torch 2.8.0+cpu, Ultralytics 8.3.228; deterministic seed 42,
  one training thread and no data-loader workers.
- Checkpoint tensors were exactly equal, including dtype, shape and bytes:
  `f8cb31981806cb5f2cc2a331b0530c38144166ad07c68ae65eb83f1b0232f759`.
  Per-epoch CSV values also matched after excluding elapsed time.
- Raw checkpoint files were **not** byte-identical. Their archive hashes differ;
  the tensor hash deliberately excludes container metadata and training args
  such as the run name. This is a repeatability result for the recorded CPU
  runtime, not a guarantee across hardware or dependency versions.

## Quality result: not ready

The same checkpoint was evaluated at 96 px and 192 px with confidence **0.20**
and class-aware box IoU **0.50**. The [development comparison](results/smoke-selection.json)
was written before running inference on the separate
[UK masonry holdout](https://zenodo.org/records/18458458).
The latter has 20 positive and 20 clean tiles from **40 distinct source photos**
that did not enter any training, validation or variant selection.

| Split | Inference size | Labeled boxes missed | False boxes/image | Clean images alerted | Warm CPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NCCD-PF development | 96 px | 12/12 (100%) | 0.000 | 0/12 | 4.7 ms |
| NCCD-PF development | 192 px | 12/12 (100%) | 0.000 | 0/12 | 9.5 ms |
| Unseen UK masonry | 96 px | 20/20 (100%) | 0.000 | 0/20 | 12.0 ms |
| Unseen UK masonry | 192 px | 20/20 (100%) | 0.000 | 0/20 | 12.6 ms |

**Do not promote.** This smoke detector emitted no boxes at the frozen operating
point; increasing inference size did not improve recall. The report has too
few boxes and clean images for release, and the observed miss rate also exceeds
the unchanged 30% ceiling. The `diagnostic_point_budgets_met` fields only cover
the limits on false boxes, clean alerts and latency for development tie-breaking;
they do not mean the quality or evidence requirements passed. No model was
approved, registered, distributed or deployed.

This test demonstrates exact local replay and an independent failure mode, not
a comparison against the prior full YOLO11n detector. The heavier YOLO11n
256/512 quality experiment was stopped before scoring due to this CPU budget.
The alternative full protocol remains runnable; its quality gain is unverified.

See [external results](results/smoke-external.json),
[holdout manifest](results/masonry-manifest.json), and
[NCCD-PF split manifest](results/nccd-manifest.json).
