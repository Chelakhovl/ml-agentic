"""Opt-in browser entry point for operator-approved local training profiles."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import yaml
from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, TypeAdapter

from agentic_mlops.contracts.orchestrator import OrchestratorInput
from agentic_mlops.contracts.training import TrainingConfig

from . import reader
from .training_queue import STEPS, TrainingQueue

router = APIRouter()
_RUN_ID = re.compile(r"web-[0-9a-f]{32}")


class TrainingProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_path: Path
    data_yaml: Path
    training_config: Path
    promotion_policy: Path


def load_catalog(path: Path) -> dict[str, TrainingProfile]:
    path = path.resolve()
    catalog = TypeAdapter(dict[str, TrainingProfile]).validate_python(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )
    if not catalog:
        raise ValueError("Training catalog must contain at least one profile.")
    for name, profile in catalog.items():
        files = {
            key: (path.parent / value).resolve() for key, value in profile.model_dump().items()
        }
        profile = TrainingProfile.model_validate(files)
        if not profile.dataset_path.is_dir() or not all(
            p.is_file()
            for p in (profile.data_yaml, profile.training_config, profile.promotion_policy)
        ):
            raise ValueError(f"Training profile {name!r} references missing local files.")
        TrainingConfig.from_yaml(profile.training_config)
        catalog[name] = profile
    return catalog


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
            training_runner="local-yolo",
            evaluation_runner="local-yolo",
            interactive_approval=False,
            interactive_training_approval=False,
        )
        try:
            queue.submit(profile, inp)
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
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="training_job.html",
        context={"job": job, "workflow": state, "report": report},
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
