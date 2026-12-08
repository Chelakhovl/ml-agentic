# A completed workflow is not a release

`COMPLETED` means the workflow finished, including a valid human rejection.
A separate `release_candidate` in the report and state, and a `release_ready`
audit event, require real local evaluation, policy promotion, a named non-forced
approval and a real registered copy with matching SHA-256. Changes to recorded
weights, evaluation, decision or approval invalidate the candidate. A plain
resume of an already-completed run never dispatches. Older runs lacking the
new evidence must be evaluated again. Simulations, missing steps, rejected
candidates, and registry backends whose bytes have not been verified cannot
dispatch. Normal completion notifications stay unchanged.

For remote registration, verify the exact remote bytes before extending this
contract. Do not point a consumer at a mutable tag like `latest`. Release
readiness is neither production approval nor proof of deployment.

## Optional GitHub staging bundle verification

The bundled workflow now **only verifies** a supplied bundle in a fresh runner:
no Azure credentials, no model loading and no deployment. A trusted producer
must upload these four files to the **same** repository as one Actions artifact
named `release-bundle`, with the files at its root:

- the registered `best.pt` from the exact numeric version;
- `evaluation_report.json`, `release_decision.json`, and `release_approval.json`
  from the corresponding pipeline steps.

Pass the exact producer Actions run ID in
`github_actions.extra_inputs.bundle_run_id`, or use the bundled workflow
manually with the exact identity in `release_candidate`. Set `github_actions.ref`
to the branch with the new receiver and `trigger_on: [release_ready]` (the
default). A previous explicit `workflow_completed` setting no longer dispatches.
A trusted publisher and protected Actions permissions are required; hashes are
not signatures or authorization. Bundle publishing is not automated by this
workflow. Never upload confidential models or datasets to a public repository.

Use the [local golden-scoring rehearsal](../examples/local-staging/README.md) separately to verify a running model and
rollback. Real hosted deployment, remote artifact delivery and production
approval are separate operational steps.
