#!/usr/bin/env python3
"""Prepare and run the ml-agentic single-host browser-training pilot."""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import signal
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib import error, request
from zipfile import ZipFile

DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"
DATASET_SHA = "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
WEIGHTS_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
LOCK_NAME = ".stage.lock"
READY_NAME = ".stage-ready"


class StageBusy(RuntimeError):
    """A supervisor or backup already owns this stage."""


def checked_download(url: str, expected: str, path: Path) -> None:
    with request.urlopen(url, timeout=30) as response:
        payload = response.read(20 * 1024 * 1024 + 1)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"SHA-256 check failed for {url}")
    path.write_bytes(payload)


def prepare(root: Path) -> None:
    """Only publish a verified, fully prepared fixture; don't overwrite existing data."""
    import yaml

    if root.exists():
        raise FileExistsError(f"Stage already exists: {root}; choose a new directory.")
    coco_config = distribution("ultralytics").locate_file("ultralytics/cfg/datasets/coco8.yaml")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mlops-stage-", dir=root.parent) as dirname:
        scratch = Path(dirname)
        built = scratch / "stage"
        built.mkdir()
        checked_download(DATASET_URL, DATASET_SHA, scratch / "coco8.zip")
        checked_download(WEIGHTS_URL, WEIGHTS_SHA, built / "yolo11n.pt")
        with ZipFile(scratch / "coco8.zip") as archive:
            # Bytes were verified against the release; also constrain extracted paths.
            for member in archive.infolist():
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("coco8",):
                    raise ValueError("Unexpected archive path")
                if not member.is_dir():
                    target = built / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))

        def write_yaml(path: Path, data: dict) -> None:
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

        names = yaml.safe_load(coco_config.read_text(encoding="utf-8"))
        write_yaml(
            built / "coco8/data.yaml",
            {
                "path": str(root / "coco8"),
                "train": "images/train",
                "val": "images/val",
                "names": names["names"],
            },
        )
        write_yaml(
            built / "training.yaml",
            {
                "model": str(root / "yolo11n.pt"),
                "epochs": 1,
                "imgsz": 320,
                "batch": 8,
                "project": "runs",
                "name": "pilot",
            },
        )
        profiles = {}
        for label, filename, limits in (
            ("COCO8 – manual review", "review.yaml", (0.01, 0.005, 0.01, 0.01)),
            ("COCO8 – quality rejection", "reject.yaml", (1.0, 1.0, 1.0, 1.0)),
        ):
            thresholds = dict(
                zip(
                    ("map50_min", "map50_95_min", "precision_min", "recall_min"),
                    limits,
                    strict=True,
                )
            )
            write_yaml(
                built / filename,
                {
                    "thresholds": thresholds,
                    "critical_classes": [],
                    "require_improvement_over_baseline": False,
                },
            )
            profiles[label] = {
                "dataset_path": "coco8",
                "data_yaml": "coco8/data.yaml",
                "training_config": "training.yaml",
                "promotion_policy": filename,
            }
        write_yaml(built / "catalog.yaml", profiles)
        # rename must not replace another process's already populated stage.
        built.rename(root)
    print(f"Prepared {root / 'catalog.yaml'} (COCO8, YOLO11n; verified SHA-256).")


@contextmanager
def stage_lock(root: Path):
    """Serialize supervisor and backups of the same stage."""
    import fcntl

    with (root / LOCK_NAME).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise StageBusy("Stage is active; stop it before taking a backup.") from exc
        yield


def health_probe(port: int, *, authorize: bool = True) -> None:
    opener = request.build_opener(request.ProxyHandler({}))
    req = request.Request(f"http://127.0.0.1:{port}/health")
    password = os.getenv("MLOPS_HEALTH_PASSWORD") or os.getenv("DASHBOARD_PASSWORD")
    actor = os.getenv("MLOPS_HEALTH_USER") or os.getenv("DASHBOARD_USER", "admin")
    if authorize and password:
        credential = base64.b64encode(f"{actor}:{password}".encode()).decode("ascii")
        req.add_header("Authorization", f"Basic {credential}")
    try:
        with opener.open(req, timeout=2) as response:
            if response.status != 200 or not (authorize and password):
                raise RuntimeError("Stage health did not require authentication.")
    except error.HTTPError as exc:
        # Named-account mode can check readiness with no extra secret: expect Basic challenge.
        if (
            (not authorize or not password)
            and exc.code == 401
            and (exc.headers.get("WWW-Authenticate", "").lower().startswith("basic"))
        ):
            return
        raise


def serve(root: Path, port: int) -> None:
    if not (root / "catalog.yaml").is_file():
        raise FileNotFoundError("catalog.yaml is missing; run prepare first.")
    env = os.environ.copy()
    password = env.get("DASHBOARD_PASSWORD")
    accounts = env.get("DASHBOARD_TRAINING_ACCOUNTS")
    if bool(password) == bool(accounts):
        raise ValueError("Set exactly one of DASHBOARD_PASSWORD or DASHBOARD_TRAINING_ACCOUNTS.")
    for name, value in {
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }.items():
        env.setdefault(name, value)
    if accounts:
        accounts_path = Path(accounts).resolve(strict=True)
        if accounts_path.is_relative_to(root):
            raise ValueError("Keep named accounts outside the stage directory and its backups.")
        env["DASHBOARD_TRAINING_ACCOUNTS"] = str(accounts_path)
    local_yolo = root / "yolo-config"
    local_yolo.mkdir(exist_ok=True)
    env.update(YOLO_CONFIG_DIR=str(local_yolo), YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    worker_env = {
        key: value
        for key, value in env.items()
        if key not in {"DASHBOARD_PASSWORD", "DASHBOARD_TRAINING_ACCOUNTS", "MLOPS_HEALTH_PASSWORD"}
    }
    cli = [sys.executable, "-m", "agentic_mlops.cli.main"]
    runs = str(root / "runs")

    def shutdown(_signum, _frame):
        raise KeyboardInterrupt

    with (
        stage_lock(root),
        (root / "dashboard.log").open("ab") as dashboard_log,
        (root / "worker.log").open("ab") as worker_log,
    ):
        original = signal.signal(signal.SIGTERM, shutdown)
        processes = []
        ready = root / READY_NAME
        ready.unlink(missing_ok=True)
        try:
            dashboard = subprocess.Popen(
                [
                    *cli,
                    "serve",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--runs-dir",
                    runs,
                    "--registry-dir",
                    str(root / "model-registry"),
                    "--dataset-registry-dir",
                    str(root / "dataset-registry"),
                    "--require-auth",
                    "--training-catalog",
                    str(root / "catalog.yaml"),
                ],
                cwd=root,
                env=env,
                stdout=dashboard_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(("dashboard", dashboard))
            for _ in range(80):
                if dashboard.poll() is not None:
                    raise RuntimeError("Dashboard exited; inspect dashboard.log.")
                try:
                    health_probe(port, authorize=False)
                    break
                except (OSError, RuntimeError):
                    time.sleep(0.25)
            else:
                raise RuntimeError("Dashboard did not answer; inspect dashboard.log.")
            worker = subprocess.Popen(
                [*cli, "training-worker", "--runs-dir", runs],
                cwd=root,
                env=worker_env,
                stdout=worker_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(("worker", worker))
            ready.write_text(str(port), encoding="ascii")
            print(f"Stage: http://127.0.0.1:{port}/training (Ctrl+C stops both)", flush=True)
            while True:
                for name, process in processes:
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"{name} exited ({process.returncode}); inspect its log."
                        )
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            ready.unlink(missing_ok=True)
            for _, process in processes:
                # Only ever signal groups started by this supervisor.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
            for _, process in processes:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            signal.signal(signal.SIGTERM, original)


def backup(root: Path, out: Path) -> None:
    """Create an offline snapshot of queue, artifacts and exact fixture on the same host."""
    out = out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Put backups outside the stage directory.")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    destination = out / f"{root.name}-{stamp}.tar.gz"
    if not (root / "catalog.yaml").is_file():
        raise FileNotFoundError("catalog.yaml is missing; backup requires an existing stage.")
    with stage_lock(root), TemporaryDirectory(dir=out, prefix=".stage-backup-") as scratch:
        tmp = Path(scratch) / destination.name
        with tarfile.open(tmp, "w:gz") as archive:
            archive.add(
                root,
                arcname=root.name,
                filter=lambda entry: (
                    None
                    if entry.name in {f"{root.name}/{LOCK_NAME}", f"{root.name}/{READY_NAME}"}
                    else entry
                ),
            )
        tmp.chmod(0o600)
        tmp.rename(destination)
    print(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "mlops-pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    for name in ("serve", "health"):
        sub.add_parser(name).add_argument("--port", type=int, default=8000)
    sub.add_parser("backup").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.command == "prepare":
            prepare(root)
        elif args.command == "serve":
            serve(root, args.port)
        elif args.command == "health":
            health_probe(args.port)
            try:
                with stage_lock(root):
                    raise RuntimeError("The stage supervisor is not running for this directory.")
            except StageBusy:
                if (root / READY_NAME).read_text(encoding="ascii") != str(args.port):
                    raise RuntimeError("That port does not match this stage's listening port.")
                print(f"Stage supervisor and dashboard responded on port {args.port}.")
        else:
            backup(root, args.out)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
