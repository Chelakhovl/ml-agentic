# Local browser training pilot

Bring up the actual dashboard and worker on one Linux/macOS host. On Windows,
run the commands in WSL2. Nothing is made public or deployed. The first load
downloads public fixtures and CPU packages; later runs keep their state on
disk and reuse the fixture.

## First launch on a clean checkout

Use Python 3.11 or 3.12. On Linux/WSL2, create an isolated CPU environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[web,vision]'
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics==8.3.228
python examples/browser-training/stage.py prepare
```

On macOS install the same Torch and TorchVision versions from PyPI instead of
passing the CPU index. If your host architecture cannot install those wheels,
use a pinned PyTorch/Ultralytics combination supported on that host and record
the versions in the pilot results. Dependencies should be installed before
starting the stage. The launcher defaults to two CPU threads; place the stage
root on local storage, not NFS.

Fixture preparation downloads the official
[COCO8 sample](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip)
and [YOLO11n checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt),
verifies both SHA-256 hashes, and writes the catalog under `~/mlops-pilot`.
Use `--root /absolute/local/path` **before** the subcommand to choose another
location. `prepare` will not replace an existing directory. Dataset/model
attribution and license files are retained in the original distribution.

Set a password in the current shell (it is not written to a file):

```bash
read -rsp 'Local dashboard password: ' DASHBOARD_PASSWORD; echo
export DASHBOARD_PASSWORD
python examples/browser-training/stage.py serve
```

Open [the local training page](http://127.0.0.1:8000/training), sign in as
`admin`, and choose **COCO8 – manual review**. This runs actual CPU training
for one epoch, not a mock. The tiny dataset may generate nonblocking validation
warnings. After evaluation, note the metrics, then record an approve or reject
decision. Run **COCO8 – quality rejection** next; deliberately unattainable
demo limits should show failed checks and prevent approval. This only exercises
the workflow: neither profile establishes real-world model quality.

## Local staging for a team walkthrough

Use named accounts when validating team responsibilities. In a private file
**outside** the stage directory, create distinct accounts and assign roles:
`viewer` (read only), `operator` (submit/manage runs), and `approver` (record
model decisions). Generate each password hash interactively with
`agentic-mlops training-password-hash`. Insert only the hashes into YAML:

```yaml
review-observer:
  role: viewer
  password_hash: <paste hash>
pilot-operator:
  role: operator
  password_hash: <paste hash>
pilot-approver:
  role: approver
  password_hash: <paste hash>
```

Restrict the file to the operator account (`chmod 600`). Back it up separately
using the team's approved secrets storage. Unset the single-user password and
point the launcher at the absolute path:

```bash
unset DASHBOARD_PASSWORD
export DASHBOARD_TRAINING_ACCOUNTS=/absolute/private/accounts.yaml
python examples/browser-training/stage.py serve
```

The stage binds only to `127.0.0.1` and keeps the dashboard and worker as
separate processes. Use independent browser profiles to switch accounts
because browsers cache Basic credentials. Each operator needs access on the
host; do not expose this service outside the host. This setup does not provide
HTTPS, organization identity, cloud deployment, or a production SLA.

### Health and backups

In a second terminal, activate the same environment and run:

```bash
python examples/browser-training/stage.py health
```

The probe checks the local supervisor lock and dashboard's protected health
endpoint. It accepts the Basic challenge if no credentials are available; for
a full authentication check set `MLOPS_HEALTH_USER` and
`MLOPS_HEALTH_PASSWORD` using a dedicated viewer account. If either managed
process exits, the supervisor reports which one and stops the pair. See
`~/mlops-pilot/dashboard.log` or `~/mlops-pilot/worker.log`; add `--port 8001`
to `serve` and `health` if the default port is occupied.

Wait until the worker is idle, stop the supervisor with Ctrl+C, then run:

```bash
python examples/browser-training/stage.py backup --out ~/mlops-backups
tar -tzf ~/mlops-backups/<archive>.tar.gz
```

Backups are only supported when the stage is stopped and no separately launched
dashboard or worker is accessing its directory. The archive contains the
SQLite queue, run artifacts, logs, configs and fixture, not the external
account file. Treat it like the stage's underlying data. To restore, stop the
stage, move the old root aside and extract a **trusted copy of your own backup**
into the original root's parent so the absolute paths still match. Start
`serve` and verify a known run and its decision are present before resuming work.

See [pilot checklist and results](PILOT.md) for how to run the independent review.
