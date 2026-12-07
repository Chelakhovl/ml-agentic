"""Opt-in browser entry point for operator-approved local training profiles."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from agentic_mlops.contracts.orchestrator import OrchestratorInput
from agentic_mlops.tools.browser_training_snapshot import verify_snapshot

from . import reader
from .training_catalog import load_catalog as load_catalog
from .training_queue import RETRYABLE, STEPS, TrainingQueue

router = APIRouter()
_RUN_ID = re.compile(r"web-[0-9a-f]{32}")


def _queue(request: Request) -> TrainingQueue:
    queue = request.app.state.training_queue
    if queue is None:
        raise HTTPException(status_code=404)
    return queue


def _check_origin(request: Request) -> None:
    """Browser form writes require an authenticated same-origin request."""
    origin = request.headers.get("origin")
    if (
        origin != str(request.base_url).rstrip("/")
        or request.headers.get("sec-fetch-site") == "cross-site"
    ):
        raise HTTPException(status_code=403, detail="Training forms require same-origin requests.")


def _job(request: Request, workflow_id: str) -> dict:
    queue = _queue(request)
    job = queue.get(workflow_id)
    if job is None:
        raise HTTPException(status_code=404)
    return job


@router.get("/training", response_class=HTMLResponse)
def training_index(request: Request):
    queue = _queue(request)
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="training_jobs.html",
        context={
            "catalog": request.app.state.training_catalog,
            "workflow_id": f"web-{uuid4().hex}",
            "jobs": queue.recent(),
        },
    )


@router.post("/training")
def training_start(
    request: Request,
    workflow_id: Annotated[str, Form()],
    profile: Annotated[str, Form()],
):
    queue = _queue(request)
    _check_origin(request)
    if not _RUN_ID.fullmatch(workflow_id):
        raise HTTPException(status_code=422, detail="Invalid training run ID.")
    preset = request.app.state.training_catalog.get(profile)
    if preset is None:
        raise HTTPException(status_code=422, detail="Select a configured training profile.")
    existing = queue.get(workflow_id)
    if not existing:
        if (queue.runs_dir / workflow_id).exists():
            raise HTTPException(status_code=409, detail="A run already exists with this ID.")
        try:
            snapshot = preset.snapshot(profile)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=409, detail=f"Cannot pin training inputs: {exc}"
            ) from exc
        inp = OrchestratorInput(
            workflow_id=workflow_id,
            trigger="browser",
            runs_dir=str(queue.runs_dir),
            steps=STEPS,
            dry_run=False,
            dataset_path=str(preset.dataset_path),
            data_yaml_path=str(preset.data_yaml),
            training_config_path=str(preset.training_config),
            promotion_policy_path=str(preset.promotion_policy),
            evaluation_config_path=str(preset.evaluation_config)
            if preset.evaluation_config
            else None,
            operating_point_report_path=(
                str(preset.operating_point_report) if preset.operating_point_report else None
            ),
            browser_snapshot=snapshot,
            training_runner="local-yolo",
            evaluation_runner="local-yolo",
            interactive_approval=False,
            interactive_training_approval=False,
        )
        try:
            queue.submit(profile, inp, actor=request.state.actor)
        except sqlite3.IntegrityError:
            existing = queue.get(workflow_id)
            if not existing:
                raise
    if existing and existing["dataset"] != profile:
        raise HTTPException(status_code=409, detail="This run ID belongs to another profile.")
    return RedirectResponse(f"/training/{workflow_id}", status_code=303)


@router.get("/training/{workflow_id}", response_class=HTMLResponse)
def training_detail(request: Request, workflow_id: str):
    job = _job(request, workflow_id)
    inp = _queue(request).get_input(workflow_id)
    runs_dir = request.app.state.runs_dir
    state = reader.get_workflow(runs_dir, workflow_id)
    report = None
    if state and "evaluation" in state.get("step_status", {}):
        try:
            report = json.loads(
                (runs_dir / workflow_id / "artifacts/evaluation/evaluation_report.json").read_text(
                    encoding="utf-8"
                )
            )
            if not isinstance(report, dict):
                report = None
        except (OSError, ValueError):
            pass
    epoch = None
    try:
        snapshot = json.loads(
            (runs_dir / workflow_id / "artifacts/training/epoch_progress.json").read_text(
                encoding="utf-8"
            )
        )
        if (
            isinstance(snapshot, dict)
            and type(snapshot.get("epoch")) is int
            and type(snapshot.get("epochs")) is int
            and 1 <= snapshot["epoch"] <= snapshot["epochs"]
        ):
            epoch = snapshot
    except (OSError, ValueError):
        pass
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="training_job.html",
        context={
            "job": job,
            "workflow": state,
            "report": report,
            "epoch": epoch,
            "progress": _queue(request).progress(workflow_id),
            "retryable": job["status"] in RETRYABLE,
            "snapshot": inp.browser_snapshot if inp else None,
            "replay_id": f"web-{uuid4().hex}",
        },
    )


@router.post("/training/{workflow_id}/decision")
def training_decide(request: Request, workflow_id: str, action: Annotated[str, Form()]):
    _job(request, workflow_id)
    _check_origin(request)
    if action not in {"approve_model", "reject_model"}:
        raise HTTPException(status_code=422, detail="Choose approve or reject.")
    if not _queue(request).decide(workflow_id, action, request.state.actor):
        raise HTTPException(status_code=409, detail="This run is not waiting for a decision.")
    return RedirectResponse(f"/training/{workflow_id}", status_code=303)


@router.post("/training/{workflow_id}/cancel")
def training_cancel(request: Request, workflow_id: str):
    _job(request, workflow_id)
    _check_origin(request)
    if not _queue(request).cancel(workflow_id, request.state.actor):
        raise HTTPException(status_code=409, detail="This job can no longer be cancelled.")
    return RedirectResponse(f"/training/{workflow_id}", status_code=303)


@router.post("/training/{workflow_id}/retry")
def training_retry(request: Request, workflow_id: str):
    _job(request, workflow_id)
    _check_origin(request)
    new_id = _queue(request).retry(workflow_id, request.state.actor)
    if not new_id:
        raise HTTPException(
            status_code=409, detail="Only failed, interrupted or cancelled jobs retry."
        )
    return RedirectResponse(f"/training/{new_id}", status_code=303)
@router.post("/training/{workflow_id}/replay")
def training_replay(
    request: Request,
    workflow_id: str,
    replay_id: Annotated[str, Form()],
):
    job = _job(request, workflow_id)
    _check_origin(request)
    if job["status"] in {"queued", "running", "pending_approval", "cancel_requested"}:
        raise HTTPException(status_code=409, detail="Replay is only available for finished jobs.")
    queue = _queue(request)
    if not _RUN_ID.fullmatch(replay_id):
        raise HTTPException(status_code=422, detail="Invalid replay run ID.")
    original = queue.get_input(workflow_id)
    snapshot = original.browser_snapshot if original else None
    if snapshot is None or not snapshot.checkpoint_is_pinned:
        raise HTTPException(
            status_code=409, detail="This job does not pin a local starting checkpoint."
        )
    try:
        verify_snapshot(snapshot)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=f"Cannot replay frozen inputs: {exc}") from exc
    assert original is not None
    fresh = original.model_copy(
        update={
            "workflow_id": replay_id,
            "trigger": "browser",
            "resume": False,
            "resume_from_step": None,
            "browser_snapshot": snapshot.model_copy(update={"replay_of": workflow_id}),
            "approval_action": None,
            "approver": None,
            "force_approve": False,
            "training_approval_action": None,
            "training_approver": None,
            "force_training_approval": False,
            "output_dir": None,
        }
    )
    try:
        queue.submit(job["dataset"], fresh, actor=request.state.actor)
    except sqlite3.IntegrityError as exc:
        previous = queue.get_input(replay_id)
        lineage = previous.browser_snapshot if previous else None
        if not lineage or lineage.replay_of != workflow_id:
            raise HTTPException(status_code=409, detail="Replay ID already in use.") from exc
    return RedirectResponse(f"/training/{replay_id}", status_code=303)
