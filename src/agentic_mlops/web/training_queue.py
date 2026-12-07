"""Single-host durable queue for the opt-in dashboard training pilot."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from agentic_mlops.contracts.orchestrator import OrchestratorInput

LOG = logging.getLogger(__name__)
STEPS = ["dataset_validation", "training", "evaluation", "model_decision", "approval"]
QUEUE_BASENAME = ".browser-training.sqlite3"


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

    def submit(self, dataset: str, inp: OrchestratorInput) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO jobs(id,dataset,status,payload) VALUES(?,?,'queued',?)",
                (inp.workflow_id, dataset, inp.model_dump_json()),
            )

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
                    "WHERE status='running'"
                )
            while True:
                inp = self._claim()
                if inp is not None:
                    try:
                        result = OrchestratorWorkflow().run(inp)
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
                        self._set_outcome(inp.workflow_id, status)
                if once:
                    return
                if inp is None:
                    time.sleep(1)


def managed_run(runs_dir: Path, workflow_id: str) -> bool:
    return (runs_dir / QUEUE_BASENAME).is_file() and (
        TrainingQueue(runs_dir).get(workflow_id) is not None
    )
