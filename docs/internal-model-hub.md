# Internal Model Hub (single-host pilot)

The hub is a separate, opt-in web application. It does not mount or expose the
legacy dashboard, its accounts, training queue, or local registry. Do not point
the new state directory at a pre-existing dashboard directory.

## Start locally

```bash
python -m pip install '.[web]'
# Use a private, random invitation code (16 characters or more).
read -rsp 'Internal hub invitation code: ' MLOPS_HUB_INVITE_CODE; echo
export MLOPS_HUB_INVITE_CODE
agentic-mlops serve-hub --state-dir ./hub-data
```

Visit `http://127.0.0.1:8080`. Share the invite code with trusted participants
through your team's approved secret-sharing channel. Each person picks a unique
username and password. Changing the code for the next startup changes who can
register; it does not invalidate existing accounts. No email or account recovery
service is configured in this pilot.

## Try two accounts

1. Alice registers and opens **My models**, then uploads an exported model as a
   private draft. View the fingerprint and download it as the owner.
2. In a different browser profile, Bob registers. Alice's draft is absent from
   the marketplace and the direct details and download links return not found.
3. Alice adds a description, evaluation results, and usage terms; then chooses
   **Publish to hub**. Bob can now find and download that version, rate it and
   post a comment. The hub does not verify the uploader's results.
4. Alice can unpublish to revoke new downloads or delete an unpublished model.
   Unpublishing cannot revoke files already downloaded. Once a version has been
   shared, changes to its name, version, or results require a new upload.
   Authors can remove their own comments. A second rating from the same person
   updates their previous score.

The hub accepts opaque `.onnx`, `.safetensors`, and `.pt` attachments. The
default per-file limit is 100 MiB (`--max-model-mib`), and each account gets
a 1 GiB storage quota. Uploaded files are never opened by a model loader,
trusted for inference, or rendered inline. Download and open only files
you trust. Export an approved model from the existing workflow before
uploading; the workflow is not automatically assigned to a hub account.

## Operating limits

This implementation is a loopback-only single-host pilot using
SQLite and local files, not a public or hosted marketplace. A production
rollout requires private HTTPS access, onboarding and password recovery
(usually managed organization identity), abuse/moderation policy, and backup
and monitoring appropriate for the team. Don't proxy this pilot to the
public Internet. For a trusted offline backup, stop the process and protect the
entire state directory as both account and model data. No files or accounts
from the legacy dashboard are migrated.

## Optional: import an approved Dashboard run

The Dashboard and the Hub still have separate accounts. To enable an explicit
transfer, start both services under the **same OS account on the same host** and
set the same `MLOPS_HUB_BRIDGE_DIR` (or `--hub-bridge-dir`) for each. Use a
dedicated private directory outside both applications' data:

```bash
mkdir -m 700 "$HOME/.local/share/ml-agentic/handoff"
export MLOPS_HUB_BRIDGE_DIR="$HOME/.local/share/ml-agentic/handoff"
```

The Dashboard must have named training accounts and its training catalog enabled
(see the main README). Keep both applications loopback-only. Do not share the
handoff directory over a network filesystem, through a web server, or with
other applications. The bridge holds short-lived copies of candidate files and
requires the service account to own the directory with no group/other access.

1. In **My models → Import from Dashboard**, sign in to the Hub account that will
   own the draft and generate a pairing code. The code is valid for 15 minutes.
   Keep it private, and do not send it to another person.
2. In the Dashboard, open your approved browser training run while signed in as
   the named approver who recorded the decision. Choose **Send to Model Hub**
   and paste the code. Matching usernames alone are not proof of account control.
3. Return to the same Hub account, refresh incoming runs, and review the run
   identifiers and fingerprint before choosing **Import as private draft**.

Only the fixed evaluated candidate artifact can be transferred. The Dashboard
requires recorded hashes for the evaluated weights, approved weights and
evaluation report; the receiving Hub checks the staged weights again. Older
runs without this evidence are not importable; use a new browser training run.
The Hub stores workflow ID, dataset version (if available), report fingerprint and
source approver as owner-only provenance. It never opens the binary, does not
rerun the evaluation, and does not publish a model automatically. The Hub upload
limit still applies, and the transfer itself has a 100 MiB cap. Expired copies
are removed during the next pairing request; completed copies are removed after
import. Keep the normal upload flow for models that are not Dashboard runs.
