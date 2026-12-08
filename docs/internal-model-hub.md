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
