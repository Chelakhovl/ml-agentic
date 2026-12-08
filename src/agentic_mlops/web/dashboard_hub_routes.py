"""Dashboard side of the explicit Dashboard-to-Hub handoff."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse

from .hub_bridge import BridgeError, approved_artifact
from .training_routes import _check_origin

router = APIRouter()


def _render(request: Request, run_id: str, *, status: int = 200, error: str = "", sent=False):
    response = request.app.state.templates.TemplateResponse(
        request=request,
        name="dashboard_hub_handoff.html",
        status_code=status,
        context={"workflow_id": run_id, "error": error, "sent": sent},
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def _require_bridge(request: Request):
    bridge = request.app.state.hub_bridge
    queue = request.app.state.training_queue
    if bridge is None or queue is None:
        raise HTTPException(404)
    if getattr(request.state, "training_role", None) != "approver":
        raise HTTPException(403)
    return bridge, queue, request.state.actor


@router.get("/training/{workflow_id}/hub", response_class=HTMLResponse)
def handoff_form(request: Request, workflow_id: str):
    _, queue, actor = _require_bridge(request)
    try:
        approved_artifact(queue.runs_dir, queue, workflow_id, actor)
    except BridgeError as exc:
        return _render(request, workflow_id, status=409, error=str(exc))
    return _render(request, workflow_id)


@router.post("/training/{workflow_id}/hub", response_class=HTMLResponse)
def handoff_submit(
    request: Request,
    workflow_id: str,
    pairing_code: Annotated[str, Form(max_length=64)],
):
    bridge, queue, actor = _require_bridge(request)
    _check_origin(request)
    try:
        artifact, provenance = approved_artifact(queue.runs_dir, queue, workflow_id, actor)
        bridge.stage(pairing_code.strip(), artifact, provenance)
    except BridgeError as exc:
        return _render(request, workflow_id, status=409, error=str(exc))
    return _render(request, workflow_id, sent=True)
