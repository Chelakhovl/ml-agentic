# Guarded Azure serving contract

The Azure SDK rollout is **not exercised against a live subscription** by the
tests or the repository's local staging rehearsal. The GitHub release-bundle
workflow verifies bytes; it does not run this deployer or authorize production.

## Required input and safe routing

Build the serving environment with the Azure ML inference server, Pillow and a
pinned Ultralytics/PyTorch runtime that can load the registered detector. Install
the `azure` and `vision` extras in the release operator's environment.

An Azure rollout requires an exact workspace-registered model name and version
(not `latest`), its lowercase weights SHA-256 from reviewed registry evidence,
and the path to a reviewed golden probe JSON:

```json
{
  "image_base64": "<base64 JPEG or PNG, at most 2 MiB decoded>",
  "image_sha256": "<lowercase SHA-256 of the image bytes>",
  "expected_class_id": 5,
  "min_confidence": 0.65
}
```

The probe is decoded and checked before the SDK runs. Use an authorized fixture
without sensitive content: the candidate receives these bytes via the scoring
endpoint. This is only a serving regression test, not a dataset quality gate.
Keep model review and quality evidence separately.

The candidate deployment name is distinct from live versions. The deployer reads
the current endpoint rather than creating over it, rejects a candidate already
receiving live or mirrored traffic, and invokes it by deployment name before
changing routing. No canary silently turns into a full cutover: a canary requires
one identifiable 100% incumbent. After updating routing, it reads traffic back and
scores the candidate again. Failure after attempting a route update tries to
restore prior routing and verifies the Azure readback. If another operator changed
traffic independently, rollback refuses to overwrite that unknown state; inspect
the endpoint. Use a single operator per endpoint, as the SDK update is not
transactional. A stopped rollout can leave an unrouted candidate allocated; inspect
it and arrange cleanup separately. A route readback is not an availability proof
for the incumbent or a measurement of traffic proportions.

## Production approval

In addition to required staging-style evidence, Azure production must have an
existing rollback target and an independently approved, access-controlled JSON
file matching the exact rollout. Required fields:

| Field | Value |
| --- | --- |
| `status`, `backend`, `target` | `approved`, `azure_ml`, `production` |
| `subscription_id`, `resource_group`, `workspace` | Exact Azure scope |
| `endpoint_name`, `azure_model_name`, `azure_model_version` | Exact endpoint and asset identity |
| `weights_sha256` | Exact checkpoint SHA-256 |
| `golden_image_sha256`, `golden_expected_class_id`, `golden_min_confidence` | Exact reviewed probe evidence |
| `canary_percentage`, `rollback_plan` | Exact requested traffic percentage and authored rollback plan |
| `approver`, `approved_at` | Named approver and timezone-aware ISO-8601 time within the prior 24 hours |

The file is operator evidence, not a cryptographic signature. Control its
write access and keep a separate review record. A generic manual approval or
a successful local CI run is not authorization to cut production traffic.

## Scoring API

Send `{"image_base64":"…","image_id":"optional-id","conf":0.25}`.
The scorer supports JPEG/PNG only and bounds bytes and decoded pixel count; it
does not accept file paths or remote image URLs. A successful response contains
`model_sha256` and `detections` in normalized YOLO coordinates. On the Azure
inference server invalid input and prediction failures have non-success status
codes. The deployment checks both response semantics and loaded checkpoint SHA
rather than treating a successful HTTP status as proof.

When Application Insights logging has separately been configured for the serving
environment, traces tag the endpoint, deployment and model version. Do not put
telemetry connection secrets into committed configs.

SDK reference: [targeted invocation](https://learn.microsoft.com/python/api/azure-ai-ml/azure.ai.ml.operations.onlineendpointoperations)
and [safe rollout](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints).


## Optional Application Insights

Set `serving.telemetry_enabled: true` only after configuring an Application
Insights resource and installing `azure-monitor-opentelemetry` in the pinned
serving environment. Provide `APPLICATIONINSIGHTS_CONNECTION_STRING` at
deployment time, not in Git. The scorer sends named `AppTraces` records with
endpoint, deployment and model version, not raw image bytes. Use non-sensitive
image IDs. Query the linked Log Analytics workspace with the App Insights
resource ID and exact rollout identity. No telemetry is required for the first
GPU smoke.
