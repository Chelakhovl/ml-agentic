"""Single-host durable queue for the opt-in dashboard training pilot."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from agentic_mlops.contracts.orchestrator import OrchestratorInput

LOG = logging.getLogger(__name__)
STEPS = ["dataset_validation", "training", "evaluation", "model_decision", "approval"]
QUEUE_BASENAME = ".browser-training.sqlite3"
RETRYABLE = frozenset({"failed", "interrupted", "cancelled"})


class TrainingQueue:
    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir.resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.runs_dir / QUEUE_BASENAME
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs ("
                "id TEXT PRIMARY KEY, dataset TEXT NOT NULL, "
                "status TEXT NOT NULL, payload TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '')"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS actions ("
                "job_id TEXT NOT NULL, action TEXT NOT NULL, actor TEXT NOT NULL, "
                "created_at TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS actions_job ON actions(job_id)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS retries ("
                "parent_id TEXT PRIMARY KEY, child_id TEXT UNIQUE NOT NULL)"
            )

    @staticmethod
    def _action(db: sqlite3.Connection, job_id: str, action: str, actor: str) -> None:
        db.execute(
            "INSERT INTO actions(job_id, action, actor, created_at) VALUES(?,?,?,?)",
            (job_id, action, actor, datetime.now(UTC).isoformat()),
        )

    def get_input(self, workflow_id: str) -> OrchestratorInput | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (workflow_id,)).fetchone()
        return OrchestratorInput.model_validate_json(row["payload"]) if row else None

    def progress(self, workflow_id: str) -> dict:
        """Queue facts and operator actions; never includes catalog paths or credentials."""
        with closing(self._connect()) as db:
            position = db.execute(
                "SELECT (SELECT count(*) FROM jobs p WHERE p.status='queued' "
                "AND p.rowid <= j.rowid) AS position FROM jobs j "
                "WHERE j.id=? AND j.status='queued'",
                (workflow_id,),
            ).fetchone()
            retry = db.execute(
                "SELECT child_id FROM retries WHERE parent_id=?", (workflow_id,)
            ).fetchone()
            parent = db.execute(
                "SELECT parent_id FROM retries WHERE child_id=?", (workflow_id,)
            ).fetchone()
            actions = db.execute(
                "SELECT action, actor, created_at FROM actions "
                "WHERE job_id=? ORDER BY rowid DESC LIMIT 20",
                (workflow_id,),
            ).fetchall()
            job = db.execute(
                "SELECT status, payload FROM jobs WHERE id=?", (workflow_id,)
            ).fetchone()
        return {
            "position": position["position"] if position else None,
            "retry": retry["child_id"] if retry else None,
            "parent": parent["parent_id"] if parent else None,
            "actions": [dict(action) for action in actions],
            "can_cancel": bool(
                job
                and job["status"] in {"queued", "running", "pending_approval"}
                and not json.loads(job["payload"]).get("resume")
            ),
        }

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def get(self, workflow_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, dataset, status, detail FROM jobs WHERE id=?", (workflow_id,)
            ).fetchone()
        return dict(row) if row else None

    def recent(self) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, dataset, status, detail FROM jobs ORDER BY rowid DESC LIMIT 30"
            ).fetchall()
        return [dict(row) for row in rows]

    def submit(self, dataset: str, inp: OrchestratorInput, *, actor: str = "") -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO jobs(id,dataset,status,payload) VALUES(?,?,'queued',?)",
                (inp.workflow_id, dataset, inp.model_dump_json()),
            )
            if actor:
                self._action(db, inp.workflow_id, "submitted", actor)

    def cancel(self, workflow_id: str, actor: str) -> bool:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT payload,status FROM jobs WHERE id=? "
                "AND status IN ('queued','running','pending_approval')",
                (workflow_id,),
            ).fetchone()
            # Do not cancel a decision already submitted by the approver.
            if not row or json.loads(row["payload"]).get("resume"):
                return False
            status = "cancel_requested" if row["status"] == "running" else "cancelled"
            detail = (
                "The worker will stop before the next pipeline step. "
                "The current step may finish first."
                if status == "cancel_requested"
                else "Cancelled by the operator."
            )
            db.execute(
                "UPDATE jobs SET status=?, detail=? WHERE id=?", (status, detail, workflow_id)
            )
            self._action(db, workflow_id, status, actor)
            return True

    def retry(self, workflow_id: str, actor: str) -> str | None:
        """Create one linked fresh attempt; duplicate requests return the same child."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            linked = db.execute(
                "SELECT child_id FROM retries WHERE parent_id=?", (workflow_id,)
            ).fetchone()
            if linked:
                return linked["child_id"]
            row = db.execute(
                "SELECT dataset,status,payload FROM jobs WHERE id=?", (workflow_id,)
            ).fetchone()
            if not row or row["status"] not in RETRYABLE:
                return None
            new_id = f"web-{uuid4().hex}"
            source = OrchestratorInput.model_validate_json(row["payload"])
            # Intentionally begin with new state and no past approval; preserve the
            # exact profile inputs (including the original browser provenance pin).
            inp = source.model_copy(
                update={
                    "workflow_id": new_id,
                    "resume": False,
                    "resume_from_step": None,
                    "output_dir": None,
                    "approval_action": None,
                    "approver": None,
                    "force_approve": False,
                    "training_approval_action": None,
                    "training_approver": None,
                    "force_training_approval": False,
                }
            )
            db.execute(
                "INSERT INTO jobs(id,dataset,status,payload) VALUES(?,?,'queued',?)",
                (new_id, row["dataset"], inp.model_dump_json()),
            )
            db.execute(
                "INSERT INTO retries(parent_id, child_id) VALUES(?,?)", (workflow_id, new_id)
            )
            self._action(db, workflow_id, "retry_requested", actor)
            self._action(db, new_id, "submitted_retry", actor)
            return new_id

    def decide(self, workflow_id: str, action: str, actor: str) -> bool:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT payload FROM jobs WHERE id=? AND status='pending_approval'", (workflow_id,)
            ).fetchone()
            if not row:
                return False
            data = json.loads(row["payload"])
            data.update(resume=True, approval_action=action, approver=actor)
            payload = OrchestratorInput.model_validate(data).model_dump_json()
            db.execute(
                "UPDATE jobs SET status='queued', payload=? WHERE id=?",
                (payload, workflow_id),
            )
            self._action(db, workflow_id, action, actor)
            return True

    def _claim(self) -> OrchestratorInput | None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id, payload FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='running' WHERE id=?", (row["id"],))
        return OrchestratorInput.model_validate_json(row["payload"])

    def _set_outcome(self, workflow_id: str, status: str, detail: str = "") -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT status FROM jobs WHERE id=?", (workflow_id,)).fetchone()
            if (
                previous
                and previous["status"] == "cancel_requested"
                and status
                in {
                    "pending_approval",
                    "completed",
                }
            ):
                status, detail = "cancelled", "Cancelled after the active step finished."
            db.execute(
                "UPDATE jobs SET status=?, detail=? WHERE id=?", (status, detail, workflow_id)
            )

    def run_worker(self, *, once: bool = False) -> None:
        """Own the worker lock; never auto-retry a run interrupted mid-training."""
        import fcntl  # POSIX worker (Linux/macOS)

        from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow

        with (self.runs_dir / ".browser-training.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A browser training worker is already active.") from exc
            with closing(self._connect()) as db, db:
                db.execute(
                    "UPDATE jobs SET status='interrupted', "
                    "detail='Worker stopped before completion. Inspect the run before retrying.' "
                    "WHERE status IN ('running','cancel_requested')"
                )
            while True:
                inp = self._claim()
                if inp is not None:
                    try:

                        def wants_cancel() -> bool:
                            job = self.get(inp.workflow_id)
                            return bool(job and job["status"] == "cancel_requested")

                        result = OrchestratorWorkflow(should_cancel=wants_cancel).run(inp)
                    except Exception:
                        LOG.exception("Browser training failed for %s", inp.workflow_id)
                        self._set_outcome(inp.workflow_id, "failed", "See worker logs for details.")
                    else:
                        status = result.status.value
                        if status == "completed" and inp.approval_action is not None:
                            status = (
                                "approved"
                                if inp.approval_action.value == "approve_model"
                                else "rejected"
                            )
                        detail = ""
                        if status in {"failed", "blocked", "cancelled"}:
                            explanation = getattr(result, "errors", ()) or ()
                            if explanation:
                                detail = " ".join(str(explanation[0]).split())[:500]
                            else:
                                detail = getattr(result, "message", "")
                        self._set_outcome(inp.workflow_id, status, detail)
                if once:
                    return
                if inp is None:
                    time.sleep(1)


def managed_run(runs_dir: Path, workflow_id: str) -> bool:
    return (runs_dir / QUEUE_BASENAME).is_file() and (
        TrainingQueue(runs_dir).get(workflow_id) is not None
    )
