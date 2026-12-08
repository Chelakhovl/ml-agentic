"""Standalone, opt-in team model hub. It never loads submitted model files."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .hub_auth import SESSION_COOKIE, HubAuth
from .hub_auth_routes import router as auth_router
from .hub_bridge import BridgeError, HubBridge
from .hub_store import HubStore, HubValidationError

LOG = logging.getLogger(__name__)
CSRF_COOKIE = "ml_agentic_hub_csrf"
MIB = 1024 * 1024
CHUNK_OVERHEAD = MIB
PAGE_SIZE = 24
MODEL_ID = re.compile(r"[a-f0-9]{32}")
COOKIE_NONCE = re.compile(r"[A-Za-z0-9_-]{32,64}")
CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; object-src 'none'; "
    "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
)

Field = Annotated[str, Form(max_length=8000)]
Token = Annotated[str, Form(max_length=160)]
Page = Annotated[int, Query(ge=1, le=10000)]


def _render(request: Request, template: str, *, status: int = 200, **context):
    return request.app.state.templates.TemplateResponse(
        request=request, name=template, context=context, status_code=status
    )


def _error(request: Request, status: int, message: str = "") -> HTMLResponse:
    title, guidance = {
        400: ("Check the form", "Review your information and try again."),
        403: ("Action not allowed", "Refresh the page and submit the form again."),
        404: ("Page not found", "The model may be private, removed, or the link is out of date."),
        405: ("Action not allowed", "Open the page and use its available actions."),
        409: ("Cannot finish this action", "Refresh the model page and check its latest state."),
        411: ("Request length required", "Submit the form from this website."),
        413: ("File too large", "Choose a smaller model file and try again."),
        422: ("Check the form", "Some required information is missing or invalid."),
        429: ("Too many attempts", "Wait before trying again."),
        500: ("Something went wrong", "Try again later or ask your hub administrator."),
    }.get(status, ("Could not finish the request", "Go back to the marketplace."))
    return _render(
        request,
        "error.html",
        status=status,
        title=title,
        guidance=guidance,
        detail=message if status < 500 else "",
        training_enabled=False,
    )


def _csrf_checked(request: Request, token: str) -> None:
    known = request.state.hub_csrf
    if not known or not hmac.compare_digest(known.encode(), token.encode()):
        raise HTTPException(403, "This form expired. Refresh the page, then try again.")


def _models(request: Request) -> HubStore:
    return request.app.state.hub_models


def _user(request: Request) -> dict:
    # Hub middleware admits only signed-in users outside sign-in and registration.
    return request.state.hub_user


def _model(request: Request, model_id: str) -> dict:
    item = (
        _models(request).get_model(model_id, _user(request)["id"])
        if MODEL_ID.fullmatch(model_id)
        else None
    )
    if item is None:
        raise HTTPException(404)
    return item


def _own(item: dict, request: Request) -> bool:
    return str(item["owner_id"]) == str(_user(request)["id"])


def _owned_model(request: Request, model_id: str) -> dict:
    item = _model(request, model_id)
    if not _own(item, request):
        raise HTTPException(404)
    return item


def _details(request: Request, item: dict, *, error: str = "", status: int = 200):
    store = _models(request)
    user_id = _user(request)["id"]
    own = _own(item, request)
    return _render(
        request,
        "hub_model.html",
        status=status,
        model=item,
        own=own,
        comments=store.comments(item["id"], user_id) if item["published"] else [],
        my_rating=store.my_rating(item["id"], user_id) if item["published"] and not own else None,
        error=error,
        notice="",
        provenance=store.import_provenance(item["id"], user_id) if own else None,
    )


def _editor(
    request: Request,
    *,
    form: dict | None = None,
    error: str = "",
    edit_id: str = "",
    status: int = 200,
):
    return _render(
        request,
        "hub_upload.html",
        status=status,
        form=form or {},
        error=error,
        edit_id=edit_id,
        max_model_mib=request.app.state.hub_max_bytes // MIB,
    )


def create_hub_app(
    state_dir: str | Path,
    invite_code: str,
    *,
    secure_cookie: bool = False,
    max_model_bytes: int = 100 * MIB,
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost"),
    bridge_dir: str | Path | None = None,
) -> FastAPI:
    """Build the separate single-host hub; legacy dashboard assets are never mounted."""
    if not 16 <= len(invite_code) <= 256:
        raise ValueError("Set MLOPS_HUB_INVITE_CODE to a private code of 16–256 characters.")
    if not 1 <= max_model_bytes <= 1024 * MIB:
        raise ValueError("The model size limit must be between 1 byte and 1024 MiB.")
    root = Path(state_dir).resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    app = FastAPI(title="MLOps Model Hub", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.hub_mode = True
    app.state.hub_secure = secure_cookie
    app.state.hub_max_bytes = max_model_bytes
    app.state.hub_auth = HubAuth(root / "accounts.sqlite3", invite_code)
    app.state.hub_models = HubStore(root / "models", max_model_bytes)
    app.state.hub_bridge = HubBridge(bridge_dir) if bridge_dir else None
    app.state.templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
    app.state.training_queue = None
    csrf_key = secrets.token_bytes(32)

    def sign(nonce: str, session: str | None) -> str:
        signature = hmac.new(
            csrf_key, f"{nonce}:{session or ''}".encode(), hashlib.sha256
        ).hexdigest()
        return f"{nonce}.{signature}"

    def validated_cookie(value: str, session: str | None) -> str:
        nonce, dot, _ = value.partition(".")
        if dot and COOKIE_NONCE.fullmatch(nonce) and len(value) < 160:
            if hmac.compare_digest(value.encode(), sign(nonce, session).encode()):
                return value
        return ""

    @app.middleware("http")
    async def hub_request(request: Request, call_next):
        session = request.cookies.get(SESSION_COOKIE)
        user = await run_in_threadpool(app.state.hub_auth.get_user, session)
        request.state.hub_user = user
        saved = validated_cookie(request.cookies.get(CSRF_COOKIE, ""), session)
        request.state.hub_csrf = saved
        path = request.url.path
        post = request.method == "POST"
        issue_token = request.method == "GET" and not saved
        if issue_token:
            request.state.hub_csrf = sign(secrets.token_urlsafe(32), session)

        if user is None and path not in {"/sign-in", "/register"}:
            response = RedirectResponse("/sign-in", status_code=303)
        elif post and request.headers.get("origin") not in {
            None,
            f"{request.url.scheme}://{request.url.netloc}",
        }:
            response = _error(request, 403)
        elif post and not saved:
            response = _error(request, 403, "Open the page again before submitting the form.")
        elif post:
            value = request.headers.get("content-length", "")
            try:
                length = int(value)
            except ValueError:
                length = -1
            limit = (max_model_bytes + CHUNK_OVERHEAD) if path == "/models/new" else CHUNK_OVERHEAD
            if request.headers.get("transfer-encoding") or length < 0:
                response = _error(request, 411)
            elif length > limit:
                response = _error(request, 413)
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)

        if issue_token:
            response.set_cookie(
                CSRF_COOKIE,
                request.state.hub_csrf,
                httponly=True,
                samesite="lax",
                secure=secure_cookie,
                path="/",
            )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = CSP
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        detail = exc.detail if isinstance(exc.detail, str) else ""
        response = _error(request, exc.status_code, detail)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_form(request: Request, exc: RequestValidationError):
        return _error(request, 422)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        LOG.error("Hub request failed", exc_info=exc)
        response = _error(request, 500)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    # Name dashboard is reused by the shared browser error template.
    @app.get("/", response_class=HTMLResponse, name="dashboard")
    def market(request: Request, page: Page = 1, q: Annotated[str, Query(max_length=120)] = ""):
        q = q.strip()
        rows = _models(request).visible_models(
            _user(request)["id"],
            query=q,
            offset=(page - 1) * PAGE_SIZE,
            limit=PAGE_SIZE + 1,
        )
        return _render(
            request,
            "hub_market.html",
            models=rows[:PAGE_SIZE],
            q=q,
            page=page,
            has_next=len(rows) > PAGE_SIZE,
        )

    @app.get("/me", response_class=HTMLResponse)
    def mine(request: Request, page: Page = 1):
        rows = _models(request).visible_models(
            _user(request)["id"],
            mine=True,
            offset=(page - 1) * PAGE_SIZE,
            limit=PAGE_SIZE + 1,
        )
        return _render(
            request,
            "hub_models.html",
            models=rows[:PAGE_SIZE],
            page=page,
            has_next=len(rows) > PAGE_SIZE,
        )

    def handoff_page(request: Request, *, code: str = "", error: str = "", status: int = 200):
        bridge = app.state.hub_bridge
        if bridge is None:
            raise HTTPException(404)
        return _render(
            request,
            "hub_handoff.html",
            status=status,
            code=code,
            error=error,
            incoming=bridge.incoming(_models(request).installation_id, _user(request)["id"]),
        )

    @app.get("/me/handoff", response_class=HTMLResponse)
    def handoff(request: Request):
        return handoff_page(request)

    @app.post("/me/handoff/pair")
    def handoff_pair(request: Request, csrf_token: Token):
        _csrf_checked(request, csrf_token)
        if app.state.hub_bridge is None:
            raise HTTPException(404)
        try:
            code = app.state.hub_bridge.pair(_models(request).installation_id, _user(request)["id"])
        except BridgeError as exc:
            return handoff_page(request, error=str(exc), status=409)
        return handoff_page(request, code=code)

    @app.post("/me/handoff/{handoff_id}/import")
    def handoff_import(request: Request, handoff_id: str, csrf_token: Token):
        _csrf_checked(request, csrf_token)
        if app.state.hub_bridge is None:
            raise HTTPException(404)
        try:
            store = _models(request)
            model_id = app.state.hub_bridge.import_draft(
                handoff_id, store.installation_id, _user(request), store
            )
        except (BridgeError, HubValidationError) as exc:
            return handoff_page(request, error=str(exc), status=409)
        return RedirectResponse(f"/models/{model_id}", status_code=303)

    @app.get("/models/new", response_class=HTMLResponse)
    def upload_form(request: Request):
        return _editor(request)

    @app.post("/models/new")
    def upload(
        request: Request,
        csrf_token: Token,
        name: Field,
        version: Field,
        file: Annotated[UploadFile, File()],
        description: Field = "",
        results: Field = "",
        license: Field = "",
    ):
        _csrf_checked(request, csrf_token)
        user = _user(request)
        form = dict(
            name=name, version=version, description=description, results=results, license=license
        )
        try:
            model = _models(request).add_model(
                user["id"],
                user["name"],
                **form,
                artifact=file.file,
                original_name=file.filename or "",
            )
        except HubValidationError as exc:
            return _editor(request, form=form, error=str(exc), status=422)
        return RedirectResponse(f"/models/{model['id']}", status_code=303)

    @app.get("/models/{model_id}", response_class=HTMLResponse)
    def model_page(request: Request, model_id: str):
        return _details(request, _model(request, model_id))

    @app.get("/models/{model_id}/edit", response_class=HTMLResponse)
    def edit_form(request: Request, model_id: str):
        item = _owned_model(request, model_id)
        if not item["can_edit"]:
            raise HTTPException(409, "Published versions cannot be edited.")
        return _editor(request, form=item, edit_id=model_id)

    @app.post("/models/{model_id}/edit")
    def edit(
        request: Request,
        model_id: str,
        csrf_token: Token,
        name: Field,
        version: Field,
        description: Field = "",
        results: Field = "",
        license: Field = "",
    ):
        _csrf_checked(request, csrf_token)
        item = _owned_model(request, model_id)
        if not item["can_edit"]:
            raise HTTPException(409, "Published versions cannot be edited.")
        form = dict(
            name=name, version=version, description=description, results=results, license=license
        )
        try:
            changed = _models(request).update_metadata(_user(request)["id"], model_id, **form)
        except HubValidationError as exc:
            return _editor(request, form=form, edit_id=model_id, error=str(exc), status=422)
        if not changed:
            raise HTTPException(409, "Published versions cannot be edited.")
        return RedirectResponse(f"/models/{model_id}", status_code=303)

    @app.post("/models/{model_id}/publish")
    def publish(request: Request, model_id: str, csrf_token: Token):
        _csrf_checked(request, csrf_token)
        item = _owned_model(request, model_id)
        try:
            changed = _models(request).set_published(_user(request)["id"], model_id, True)
        except HubValidationError as exc:
            return _details(request, item, error=str(exc), status=422)
        if not changed:
            raise HTTPException(409)
        return RedirectResponse(f"/models/{model_id}", status_code=303)

    @app.post("/models/{model_id}/unpublish")
    def unpublish(request: Request, model_id: str, csrf_token: Token):
        _csrf_checked(request, csrf_token)
        _owned_model(request, model_id)
        if not _models(request).set_published(_user(request)["id"], model_id, False):
            raise HTTPException(409)
        return RedirectResponse(f"/models/{model_id}", status_code=303)

    @app.post("/models/{model_id}/delete")
    def delete_model(request: Request, model_id: str, csrf_token: Token, confirm: Field = ""):
        _csrf_checked(request, csrf_token)
        item = _owned_model(request, model_id)
        if confirm != "yes":
            return _details(
                request, item, error="Confirm deletion before removing a file.", status=422
            )
        if not _models(request).delete_model(_user(request)["id"], model_id):
            raise HTTPException(409, "Unpublish this model before deleting it.")
        return RedirectResponse("/me", status_code=303)

    @app.get("/models/{model_id}/download")
    def download(request: Request, model_id: str):
        item = _model(request, model_id)
        path = _models(request).artifact_path(item)
        if not path.is_file():
            raise HTTPException(404, "This model's download is unavailable.")
        return FileResponse(
            path,
            filename=item["filename"],
            media_type="application/octet-stream",
            content_disposition_type="attachment",
        )

    @app.post("/models/{model_id}/rate")
    def rate(request: Request, model_id: str, csrf_token: Token, score: Annotated[int, Form()]):
        _csrf_checked(request, csrf_token)
        item = _model(request, model_id)
        try:
            changed = _models(request).rate(model_id, _user(request)["id"], score)
        except HubValidationError as exc:
            return _details(request, item, error=str(exc), status=422)
        if not changed:
            raise HTTPException(403, "Only other members can rate a published model.")
        return RedirectResponse(f"/models/{model_id}#model-rating-title", status_code=303)

    @app.post("/models/{model_id}/comment")
    def comment(request: Request, model_id: str, csrf_token: Token, body: Field):
        _csrf_checked(request, csrf_token)
        item = _model(request, model_id)
        user = _user(request)
        try:
            changed = _models(request).add_comment(model_id, user["id"], user["name"], body)
        except HubValidationError as exc:
            return _details(request, item, error=str(exc), status=422)
        if not changed:
            raise HTTPException(403, "Only published models accept comments.")
        return RedirectResponse(f"/models/{model_id}#model-comments-title", status_code=303)

    @app.post("/models/{model_id}/comments/{comment_id}/delete")
    def delete_comment(request: Request, model_id: str, comment_id: str, csrf_token: Token):
        _csrf_checked(request, csrf_token)
        _model(request, model_id)
        if not _models(request).delete_comment(model_id, comment_id, _user(request)["id"]):
            raise HTTPException(404)
        return RedirectResponse(f"/models/{model_id}#model-comments-title", status_code=303)

    app.include_router(auth_router)
    return app
