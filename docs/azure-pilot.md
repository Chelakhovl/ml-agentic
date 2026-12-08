# Azure ML pilot: verify first, submit only with approval

This runbook is for an **existing** non-production Azure ML workspace. The CI job
builds and tests SDK objects offline. It does not authenticate to Azure, submit
jobs, prove workspace permissions, or verify serving. Nothing in the read-only
checklist provisions compute or creates Azure assets.

## 1. Read-only readiness checks

Use a signed-in Azure CLI with the Azure ML v2 (`ml`) extension, and a principal
authorized to read this workspace and its assets. Supply your actual values in
the local shell; do not paste subscription IDs, access tokens, storage keys, or
private asset paths into an issue or commit. If your CLI is signed into the
wrong tenant or subscription, stop and fix the login before continuing.

```bash
# Local shell variables: use values from your existing pilot workspace.
SUB='your-pilot-subscription-id'
RG='your-pilot-resource-group'
WS='your-existing-workspace'
COMPUTE='your-existing-cpu-cluster'
ENV='yolo-pilot-env'
ENV_VERSION='1'
DATA='yolo-pilot-small'
DATA_VERSION='1'

az account show --subscription "$SUB"
az ml workspace show --name "$WS" --resource-group "$RG" --subscription "$SUB"
az ml compute show --name "$COMPUTE" --resource-group "$RG" --workspace-name "$WS" --subscription "$SUB"
az ml compute list-usage --resource-group "$RG" --workspace-name "$WS" --subscription "$SUB"
az ml environment show --name "$ENV" --version "$ENV_VERSION" --resource-group "$RG" --workspace-name "$WS" --subscription "$SUB"
az ml data show --name "$DATA" --version "$DATA_VERSION" --resource-group "$RG" --workspace-name "$WS" --subscription "$SUB"
```

- **Workspace and identity:** Confirm subscription, tenant, region, workspace,
  and compute match what the operator intended. Workspace read permissions do
  not imply a job can be submitted or that its identity can read the data.
- **Compute and quota:** Use a provisioned **AmlCompute** CPU cluster, not a
  permanently running Compute Instance. For this pilot use
  `min_instances: 0` and `max_instances: 1`. Check remaining total regional
  quota and quota for the cluster's VM family (dedicated vs. low priority must
  match). If compute is in another region, use `--location` on the usage query.
  Confirm cluster idle scale-down settings and no other workload competing for
  the node. Scaling to zero when idle is not a spending cap; allocated nodes,
  storage, environment builds and transfer can still cost money. If the
  cluster, quota, environment, or asset is missing, record the blocker; do
  not create one as part of this check.
- **Environment and assets:** Use exact versions, for example
  `azureml:yolo-pilot-env:1` and `azureml:yolo-pilot-small:1`. Use a
  non-sensitive small YOLO dataset. Verify the data asset is a folder with
  relative `train` and `val` splits matching `data.yaml`. Verify the job
  environment already has the intended pinned Python, PyTorch, Ultralytics
  and PyYAML versions. Use a trusted YOLO model initialization that is
  available inside the environment; do not rely on network downloads during
  the smoke. For immutable inputs, version the underlying storage contents as
  well as the asset reference; a mutable blob behind a pinned asset is still
  mutable.
- **Workspace data access:** Check the job's identity has read access to the
  registered dataset and the necessary write access for job outputs. Prefer
  existing identity-based datastores over embedding credentials in any YAML.
  Do not grant roles or fetch access keys as part of the read-only check.

For the repository's own read-only connectivity checks, install the local
extras, copy `configs/azure_ml.example.yaml` to a private location, complete its
workspace and compute fields, and run:

```bash
python -m pip install -e ".[dev,azure]"
pytest tests/integration/test_azure_ml_live.py -m azure_integration \
  --azure-config /path/to/private/azure_ml.yaml
```

The example uses `authentication.credential: azure_cli`; use it after signing
in to the intended account. An approved workload can instead use
`managed_identity` with an optional user-assigned identity client ID, or the
SDK's `default` credential chain. Verify which identity actually got access;
do not paste credential material into the config.

The repository test checks workspace and compute connectivity; it does not
substitute for checking quota and pinned assets above. CI excludes the live
tests and does not pass `--azure-config`.

## 2. One-job smoke boundary (requires explicit approval)

The first live validation, if the operator authorizes it separately, is **one
short CPU CommandJob**. Agree the subscription, workspace, cluster, spending
limit, inputs, and who can cancel before submitting. Create a local training
config from `configs/training.example.yaml` with one epoch, a small image
size (e.g. 320), a small batch (e.g. 4), and the trusted pinned model
initialization. Set a short Azure job timeout (e.g. 20 minutes), set
`job.training_device: cpu`, keep `job.stream_logs: false` for bounded polling,
and keep artifact sync disabled. Use `agentic-mlops train --runner azure-ml`
for the one job. Check the local dataset manifest and paths before submitting.
The Azure folder asset and the local manifest must describe the same dataset.
Run `agentic-mlops validate-dataset` and optionally a `--runner fake` training
plan locally first; neither is evidence of a working Azure job. Do not
use an orchestrator profile that includes model registration, automatic
dispatch, deployment, or an endpoint.

Capture the Azure job ID and verify the job's terminal state, logs, expected
output artifact(s), and compute scaling back to zero. Do not treat a timeout,
interrupted terminal, or local CLI exit as confirmation the cloud job stopped:
verify its Azure status. If still running and cancellation is authorized,
cancel the exact smoke job from Azure ML Studio, confirm a terminal state,
and hand back the result. A model artifact from this smoke is not evidence of
promotion eligibility or production readiness.

Keep `storage.enabled: false` and `storage.required: false` in this smoke.
If a later approved test needs Azure Blob state or artifact sync, use the
existing storage account URL and intended Entra identity with least-privilege
data access. Do not put storage keys or connection strings in YAML or Git.

**Not in scope:** creating resources, training at production scale, running
a second evaluation job without approval, registering models, deploying or
changing traffic on endpoints, and creating any production release.

Microsoft references: [CLI workspace](https://learn.microsoft.com/en-us/cli/azure/ml/workspace),
[CLI compute usage](https://learn.microsoft.com/en-us/cli/azure/ml/compute#az-ml-compute-list-usage),
[AmlCompute scale settings](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-compute-aml),
[environment assets](https://learn.microsoft.com/en-us/cli/azure/ml/environment#az-ml-environment-show),
[data assets](https://learn.microsoft.com/en-us/cli/azure/ml/data#az-ml-data-show).


### Existing Blob state and later GPU smoke

New Blob-backed runs protect state and append-only audit with renewable Azure
leases. A container needs Blob Data Contributor permission. A legacy audit
stored as a BlockBlob is intentionally not rewritten: preserve it and start a
new workflow ID, or arrange a reviewed migration before resuming. The local
Dashboard and Model Hub are not readers for a remote state container.

After the small CPU path is proven, repeat only with explicit authorization for
one short GPU run: set `job.training_device: cuda`, use a one-node,
scale-to-zero GPU pool and a pinned CUDA-compatible Azure environment. The
runtime receipt must show actual CUDA and the downloaded SHA-256 must match.
Run the quality evaluation on a separate CPU target or locally; a successful
smoke does not imply that the detector passed its release metrics.
