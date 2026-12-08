"""Opt-in, same-host handoff of an evaluated dashboard artifact to a private Hub draft."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import stat
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

MAX_BYTES = 100 * 1024 * 1024
TTL_SECONDS = 15 * 60
MAX_IN_FLIGHT = 12
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
HEX = re.compile(r"[a-f0-9]{64}")
RUN_ID = re.compile(r"web-[a-f0-9]{32}")


class BridgeError(ValueError):
    """Safe handoff guidance suitable for rendering in either browser app."""


def _token_key(token: str) -> str:
    if not TOKEN.fullmatch(token):
        raise BridgeError("That pairing code is invalid or expired.")
    return hashlib.sha256(token.encode()).hexdigest()


@contextmanager
def regular_file(path: Path):
    """Never resolve a final-link or read special files from the transfer directory."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise BridgeError("The expected artifact is not a regular file.")
        yield handle


def fixed_artifact(run: Path, relative: str) -> Path:
    path = run / relative
    if path.resolve() != path:
        raise BridgeError("The workflow artifact path is not canonical.")
    return path


def approved_artifact(runs_dir: Path, queue, run_id: str, actor: str) -> tuple[Path, dict]:
    """Use one fixed candidate/report pair from the approved managed run."""
    if not RUN_ID.fullmatch(run_id):
        raise BridgeError("This workflow is not available for handoff.")
    job = queue.get(run_id)
    inp = queue.get_input(run_id)
    if not job or job["status"] != "approved" or not inp or inp.approver != actor:
        raise BridgeError("Only the approver who approved this browser run can send it.")
    run = runs_dir.resolve() / run_id
    try:
        with regular_file(fixed_artifact(run, "state.json")) as handle:
            state = json.loads(handle.read(2 * 1024 * 1024 + 1))
        steps = state["step_outputs"]
        approval = steps["approval"]
        evaluation = steps["evaluation"]
        digest = evaluation.get("weights_sha256", "")
        report_digest = evaluation.get("report_sha256", "")
        if (
            state["status"] != "completed"
            or approval.get("approved") is not True
            or approval.get("approved_weights_sha256") != digest
            or approval.get("approved_report_sha256") != report_digest
            or approval.get("action") != "approve_model"
            or approval.get("forced") is not False
            or approval.get("approver") != actor
            or steps["model_decision"].get("decision") != "promote"
            or not HEX.fullmatch(digest)
            or not HEX.fullmatch(report_digest)
        ):
            raise BridgeError("Rerun this workflow with evaluated and approved fingerprints.")
        report_path = fixed_artifact(run, "artifacts/evaluation/evaluation_report.json")
        with regular_file(report_path) as handle:
            raw_report = handle.read(2 * 1024 * 1024 + 1)
        if (
            len(raw_report) > 2 * 1024 * 1024
            or hashlib.sha256(raw_report).hexdigest() != report_digest
        ):
            raise BridgeError("The evaluation report changed after evaluation.")
        report = json.loads(raw_report)
        if report.get("success") is not True:
            raise BridgeError("This workflow has no successful verified evaluation.")
        raw_metrics = report.get("metrics", {})
        metrics = {}
        for key in ("map50", "map50_95", "precision", "recall"):
            value = raw_metrics.get(key)
            if type(value) in {float, int} and math.isfinite(value) and 0 <= value <= 1:
                metrics[key] = round(value, 6)
        artifact = fixed_artifact(run, "artifacts/training/best.pt")
        snapshot = inp.browser_snapshot
        return artifact, {
            "workflow_id": run_id,
            "profile": str(job["dataset"])[:120],
            "dataset_version": snapshot.dataset_version if snapshot else "",
            "dataset_sha256": snapshot.dataset_sha256 if snapshot else "",
            "approver": actor,
            "artifact_sha256": digest,
            "report_sha256": report_digest,
            "metrics": metrics,
        }
    except (OSError, KeyError, AttributeError, TypeError, ValueError) as exc:
        if isinstance(exc, BridgeError):
            raise
        raise BridgeError("This run has no usable approved model and evaluation pair.") from exc


class HubBridge:
    """Durable, bounded exchange directory shared by two services under one OS user."""

    def __init__(self, directory: str | Path):
        if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
            raise ValueError("The Hub bridge requires a POSIX host with no-follow file access.")
        self.root = Path(directory).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.stat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("The Hub bridge directory must be private to the service OS user.")
        self.db = self.root / "handoffs.sqlite3"
        if self.db.is_symlink():
            raise ValueError("The Hub bridge database must not be a symbolic link.")
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS handoffs (
                digest TEXT PRIMARY KEY, hub_id TEXT NOT NULL, user_id INTEGER NOT NULL,
                expires REAL NOT NULL, provenance TEXT, model_id TEXT
            )""")

    def connect(self):
        db = sqlite3.connect(self.db, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def _blob(self, digest: str) -> Path:
        if not HEX.fullmatch(digest):
            raise BridgeError("That handoff is unavailable.")
        return self.root / f"{digest}.pt"

    def _expire(self, db: sqlite3.Connection, now: float):
        for row in db.execute("SELECT digest FROM handoffs WHERE expires <= ?", (now,)):
            self._blob(row["digest"]).unlink(missing_ok=True)
        db.execute("DELETE FROM handoffs WHERE expires <= ?", (now,))
        # A killed process may leave a private temporary copy with no database row.
        for path in self.root.glob(".pending-*"):
            if path.lstat().st_mtime <= now - TTL_SECONDS:
                path.unlink(missing_ok=True)

    def pair(self, hub_id: str, user_id: int) -> str:
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            self._expire(db, now)
            count = db.execute("SELECT COUNT(*) FROM handoffs WHERE model_id IS NULL").fetchone()[0]
            if count >= MAX_IN_FLIGHT:
                raise BridgeError("Too many open handoffs. Try again after a code expires.")
            mine = db.execute(
                "SELECT COUNT(*) FROM handoffs WHERE hub_id=? AND user_id=? AND model_id IS NULL",
                (hub_id, user_id),
            ).fetchone()[0]
            if mine >= 2:
                raise BridgeError("You already have two open handoffs. Wait for a code to expire.")
            token = secrets.token_urlsafe(32)
            db.execute(
                "INSERT INTO handoffs(digest,hub_id,user_id,expires) VALUES(?,?,?,?)",
                (_token_key(token), hub_id, user_id, now + TTL_SECONDS),
            )
        return token

    def stage(self, token: str, artifact: Path, provenance: dict) -> None:
        digest = _token_key(token)
        temp = None
        try:
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                now = time.time()
                owner = db.execute(
                    "SELECT digest FROM handoffs WHERE digest=? AND expires>? "
                    "AND model_id IS NULL AND provenance IS NULL",
                    (digest, now),
                ).fetchone()
                if owner is None:
                    raise BridgeError("That pairing code is invalid, used, or expired.")
                sha = hashlib.sha256()
                size = 0
                with (
                    regular_file(artifact) as source,
                    tempfile.NamedTemporaryFile(
                        dir=self.root, prefix=".pending-", delete=False
                    ) as out,
                ):
                    temp = Path(out.name)
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        size += len(block)
                        if size > MAX_BYTES:
                            raise BridgeError("The approved artifact is larger than 100 MiB.")
                        sha.update(block)
                        out.write(block)
                if not size or sha.hexdigest() != provenance["artifact_sha256"]:
                    raise BridgeError("The model artifact changed after evaluation or approval.")
                if (
                    time.time()
                    >= db.execute(
                        "SELECT expires FROM handoffs WHERE digest=?", (digest,)
                    ).fetchone()[0]
                ):
                    raise BridgeError("That pairing code expired while preparing the artifact.")
                os.replace(temp, self._blob(digest))
                db.execute(
                    "UPDATE handoffs SET provenance=? WHERE digest=?",
                    (json.dumps(provenance, allow_nan=False), digest),
                )
        except OSError as exc:
            raise BridgeError("The approved model could not be read.") from exc
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def incoming(self, hub_id: str, user_id: int) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT digest, provenance FROM handoffs WHERE hub_id=? AND user_id=? "
                "AND expires>? AND provenance IS NOT NULL AND model_id IS NULL",
                (hub_id, user_id, time.time()),
            )
            return [{"id": row["digest"], **json.loads(row["provenance"])} for row in rows]

    def import_draft(self, digest: str, hub_id: str, user: dict, models) -> str:
        if not HEX.fullmatch(digest):
            raise BridgeError("That handoff is unavailable.")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT provenance, model_id FROM handoffs WHERE digest=? AND hub_id=? "
                "AND user_id=? AND expires>? AND provenance IS NOT NULL",
                (digest, hub_id, user["id"], time.time()),
            ).fetchone()
            if row is None:
                raise BridgeError("That handoff is unavailable.")
            if row["model_id"]:
                return row["model_id"]
            provenance = json.loads(row["provenance"])
            blob = self._blob(digest)
            try:
                with regular_file(blob) as artifact:
                    metrics = "\n".join(f"{k}: {v:.4f}" for k, v in provenance["metrics"].items())
                    model = models.add_model(
                        user["id"],
                        user["name"],
                        name=provenance["profile"],
                        version=provenance["workflow_id"],
                        description="Private draft imported from an approved Dashboard run.",
                        results=metrics,
                        license="",
                        artifact=artifact,
                        original_name="best.pt",
                        bridge_id=digest,
                        provenance=provenance,
                        expected_sha256=provenance["artifact_sha256"],
                    )
            except OSError as exc:
                raise BridgeError("The staged artifact is unavailable.") from exc
            db.execute("UPDATE handoffs SET model_id=? WHERE digest=?", (model["id"], digest))
        blob.unlink(missing_ok=True)
        return model["id"]
