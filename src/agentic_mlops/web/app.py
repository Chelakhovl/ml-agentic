"""FastAPI application factory for the MLOps web dashboard."""

from __future__ import annotations

import base64
import secrets
from collections.abc import Mapping
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import PlainTextResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .dashboard_hub_routes import router as dashboard_hub_router
from .hub_bridge import HubBridge
from .routes import router
from .training_accounts import authenticate, load_accounts, permits
from .training_queue import TrainingQueue
from .training_routes import load_catalog
from .training_routes import router as training_router

_ERROR_COPY = {
    400: ("Request not understood", "Check the request or return to the dashboard."),
    401: ("Sign-in required", "Open the dashboard and enter your dashboard credentials."),
    403: ("You don’t have access", "Return to the dashboard or ask an administrator for access."),
    404: ("Page not found", "The page or item may have moved. Find it from the dashboard."),
    405: ("Action not supported", "Open the dashboard and use the controls there."),
    409: ("This action is no longer available", "Reopen the page to see the current status."),
    422: ("Check the form", "Check the required fields before submitting the form again."),
    500: ("Something went wrong", "Try again later. If it persists, contact your administrator."),
}
_OIDC_VIEWER_ROLE = "MLOps.Dashboard.Reader"
_OIDC_APPROVER_ROLE = "MLOps.Dashboard.Approver"
_JWKS_CACHE_SECONDS = 300
_MACHINE_PATHS = {"/health", "/healthz", "/metrics", "/openapi.json", "/docs", "/redoc"}


def _wants_html(request: Request) -> bool:
    """Negotiate display errors only for clients explicitly asking for HTML."""
    path = request.scope["path"].removeprefix(request.scope.get("root_path", "")).rstrip("/")
    if path in _MACHINE_PATHS or path.lstrip("/").split("/", 1)[0] in {"api", "webhooks"}:
        return False
    if request.headers.get("sec-fetch-mode") not in (None, "navigate"):
        return False
    qualities: dict[str, float] = {}
    for value in request.headers.get("accept", "").split(","):
        media_type, *parameters = value.lower().split(";")
        quality = 1.0
        for item in parameters:
            key, _, raw = item.strip().partition("=")
            if key == "q":
                try:
                    quality = float(raw)
                except ValueError:
                    quality = 0.0
        qualities[media_type.strip()] = quality
    html = qualities.get("text/html", 0.0)
    return html > 0 and html >= qualities.get("application/json", 0.0)


def _html_error(
    request: Request,
    status: int,
    headers: Mapping[str, str] | None = None,
    *,
    detail: str | None = None,
) -> Response:
    title, guidance = _ERROR_COPY[status]
    response_headers = {
        name.lower(): value
        for name, value in (headers or {}).items()
        if name.lower() not in {"content-type", "content-length", "content-encoding"}
    }
    vary = response_headers.get("vary")
    response_headers["vary"] = f"{vary}, Accept" if vary else "Accept"
    response_headers["cache-control"] = "no-store"
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="error.html",
        context={
            "status": status,
            "title": title,
            "guidance": guidance,
            "detail": detail,
            "training_enabled": request.app.state.training_queue is not None,
        },
        status_code=status,
        headers=response_headers,
    )


def _auth_error(
    request: Request,
    content: str,
    status_code: int,
    headers: Mapping[str, str] | None = None,
) -> Response:
    if _wants_html(request):
        return _html_error(request, status_code, headers)
    return Response(content, status_code=status_code, headers=headers)


def create_app(
    runs_dir: str = "runs",
    registry_dir: str = "outputs/model_registry",
    datasets_dir: str = "outputs/dataset_registry",
    dashboard_user: str = "admin",
    dashboard_password: str = "",
    slack_signing_secret: str = "",
    teams_signing_secret: str = "",
    api_key: str = "",
    oidc_issuer: str = "",
    oidc_client_id: str = "",
    require_auth: bool = False,
    training_catalog: str = "",
    training_accounts: str = "",
    hub_bridge_dir: str = "",
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        runs_dir: Path to the directory containing workflow run state files.
        registry_dir: Path to the local model registry root.
        datasets_dir: Path to the local dataset registry root.
        dashboard_user: HTTP Basic Auth username (default "admin").
        dashboard_password: HTTP Basic Auth password.
            When empty authentication is disabled — safe for local-only
            development.  Set via ``DASHBOARD_PASSWORD`` env var / ``--password``.
        api_key: Bearer / X-API-Key token.  When set, every request must supply
            it in ``Authorization: Bearer <token>`` or ``X-API-Key: <token>``.
            Set via ``DASHBOARD_API_KEY`` env var / ``--api-key``.
        oidc_issuer: OIDC issuer URL (e.g. ``https://login.microsoftonline.com/...``).
            When set together with ``oidc_client_id``, JWT tokens are validated
            on every request (requires the ``auth`` extra: ``python-jose`` +
            ``httpx``).  Set via ``DASHBOARD_OIDC_ISSUER`` env var.
        oidc_client_id: Expected ``aud`` claim in OIDC JWTs.  Set via
            ``DASHBOARD_OIDC_CLIENT_ID`` env var.
        require_auth: When ``True``, the app refuses to start unless at least one
            auth method (Basic password, API key, or OIDC) is configured.  Useful
            for preventing accidental unauthenticated production deploys.
    """
    accounts = {}
    if training_accounts:
        if not training_catalog or dashboard_password or api_key or oidc_issuer:
            raise RuntimeError(
                "Named training accounts require a catalog and cannot be mixed with other auth."
            )
        accounts = load_accounts(Path(training_accounts))
    _any_auth = bool(accounts or dashboard_password or api_key or (oidc_issuer and oidc_client_id))
    if require_auth and not _any_auth:
        raise RuntimeError(
            "--require-auth is set but no auth method is configured. "
            "Set at least one of: DASHBOARD_PASSWORD, DASHBOARD_API_KEY, "
            "or both DASHBOARD_OIDC_ISSUER + DASHBOARD_OIDC_CLIENT_ID."
        )

    # Startup fetch plus bounded refresh, so rotated signing keys don't require a restart.
    _oidc_keys: list[dict[str, Any]] = []
    _oidc_refresh_after = 0.0
    if oidc_issuer and oidc_client_id:
        try:
            import httpx  # noqa: PLC0415
            from jose import jwt as _jose_jwt  # noqa: F401, PLC0415
        except ImportError as exc:
            raise ImportError(
                "OIDC authentication requires the 'auth' extra: pip install -e '.[auth]'"
            ) from exc

        issuer = urlsplit(oidc_issuer)
        if issuer.scheme != "https" or not issuer.hostname:
            raise ValueError("OIDC issuer must be an HTTPS URL.")

        def _fetch_oidc_keys() -> list[dict[str, Any]]:
            discovery = oidc_issuer.rstrip("/") + "/.well-known/openid-configuration"
            with httpx.Client(timeout=5, follow_redirects=False) as client:
                meta = client.get(discovery).raise_for_status().json()
                url = urlsplit(meta["jwks_uri"])
                if url.scheme != "https" or url.netloc != issuer.netloc:
                    raise ValueError("OIDC JWKS must use the configured HTTPS issuer host.")
                keys = client.get(meta["jwks_uri"]).raise_for_status().json()["keys"]
                if not isinstance(keys, list) or not any(isinstance(k, dict) for k in keys):
                    raise ValueError("OIDC JWKS is empty or malformed.")
                return [key for key in keys if isinstance(key, dict)]

        try:
            _oidc_keys = _fetch_oidc_keys()
            _oidc_refresh_after = monotonic() + _JWKS_CACHE_SECONDS
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to fetch OIDC JWKS from {oidc_issuer}") from exc

    app = FastAPI(
        title="MLOps Dashboard",
        description="Web UI for the agentic MLOps pipeline",
        version="1.0.0",
    )

    @app.exception_handler(HTTPException)
    async def _display_http_error(request: Request, exc: HTTPException) -> Response:
        if exc.status_code in _ERROR_COPY and _wants_html(request):
            # Form messages are deliberate route guidance. Don't echo paths, auth
            # diagnostics, exception strings, or values from validation failures.
            detail = exc.detail if exc.status_code == 422 and isinstance(exc.detail, str) else None
            return _html_error(request, exc.status_code, exc.headers, detail=detail)
        return await http_exception_handler(request, exc)

    @app.exception_handler(RequestValidationError)
    async def _display_validation_error(request: Request, exc: RequestValidationError) -> Response:
        if _wants_html(request):
            return _html_error(request, 422)
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(Exception)
    async def _display_server_error(request: Request, exc: Exception) -> Response:
        if _wants_html(request):
            return _html_error(request, 500)
        return PlainTextResponse("Internal Server Error", status_code=500)

    # ── Authentication middleware ──────────────────────────────────────────────
    # Priority: OIDC JWT > API key > Basic Auth.
    # Any single matching layer grants access and sets request.state.actor.
    # The first layer that *recognises* the credential (right format) but *rejects*
    # it (wrong token) short-circuits to 401 rather than falling through.

    if accounts:

        @app.middleware("http")
        async def _training_auth(request: Request, call_next):
            login = await run_in_threadpool(
                authenticate, accounts, request.headers.get("Authorization", "")
            )
            if login is None:
                return _auth_error(
                    request,
                    "Named account required.",
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="MLOps Training", charset="UTF-8"'},
                )
            actor, role = login
            if not permits(role, request.method, request.url.path):
                return _auth_error(
                    request, "This training action requires a different role.", status_code=403
                )
            request.state.actor = actor
            request.state.training_role = role
            return await call_next(request)

    elif api_key or (oidc_issuer and oidc_client_id) or dashboard_password:
        _api_key = api_key
        _basic_user = dashboard_user
        _basic_pass = dashboard_password
        _oidc_issuer = oidc_issuer
        _oidc_client_id = oidc_client_id

        @app.middleware("http")
        async def _auth_middleware(request: Request, call_next):  # type: ignore[misc]
            actor: str | None = None

            auth_header = request.headers.get("Authorization", "")
            x_api_key = request.headers.get("X-API-Key", "")

            # 1. OIDC JWT. Login is not permission to approve or start a workflow.
            if _oidc_issuer and _oidc_client_id and auth_header.startswith("Bearer "):
                nonlocal _oidc_keys, _oidc_refresh_after
                from jose import JOSEError, jwt  # noqa: PLC0415

                if monotonic() >= _oidc_refresh_after:
                    try:
                        _oidc_keys = await run_in_threadpool(_fetch_oidc_keys)
                    except Exception:  # noqa: BLE001
                        return Response("OIDC signing keys unavailable.", status_code=503)
                    _oidc_refresh_after = monotonic() + _JWKS_CACHE_SECONDS

                token = auth_header[7:]
                claims = None
                try:
                    kid = jwt.get_unverified_header(token).get("kid")
                    if not kid:
                        raise ValueError("No key ID")
                    for jwk in _oidc_keys:
                        if jwk.get("kid") != kid:
                            continue
                        claims = jwt.decode(
                            token,
                            jwk,
                            algorithms=["RS256"],
                            audience=_oidc_client_id,
                            issuer=_oidc_issuer,
                            options={"require_exp": True, "require_sub": True},
                        )
                        break
                except (JOSEError, ValueError, TypeError):
                    pass
                if claims is None:
                    return _auth_error(
                        request,
                        "OIDC token validation failed.",
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )

                roles = claims.get("roles")
                if not isinstance(roles, list) or not any(
                    role in roles for role in (_OIDC_VIEWER_ROLE, _OIDC_APPROVER_ROLE)
                ):
                    return _auth_error(request, "Missing dashboard role.", status_code=403)
                is_read = request.method in {"GET", "HEAD", "OPTIONS"}
                is_approval = request.method == "POST" and request.url.path.startswith("/approve/")
                if not is_read and (not is_approval or _OIDC_APPROVER_ROLE not in roles):
                    return _auth_error(request, "This action is not granted.", status_code=403)
                actor = f"oidc:{claims.get('oid') or claims['sub']}"

            # 2. API key (Bearer or X-API-Key header).
            if actor is None and _api_key:
                candidate: str | None = None
                if auth_header.startswith("Bearer ") and not (_oidc_issuer and _oidc_client_id):
                    candidate = auth_header[7:]
                elif x_api_key:
                    candidate = x_api_key
                if candidate is not None:
                    if secrets.compare_digest(candidate, _api_key):
                        actor = "api-key"
                    else:
                        return _auth_error(
                            request,
                            content="Invalid API key.",
                            status_code=401,
                            headers={"WWW-Authenticate": 'Bearer realm="MLOps Dashboard"'},
                        )

            # 3. HTTP Basic Auth.
            if actor is None and _basic_pass and auth_header.startswith("Basic "):
                try:
                    decoded = base64.b64decode(auth_header[6:]).decode("utf-8")
                    req_user, _, req_pass = decoded.partition(":")
                    user_ok = secrets.compare_digest(req_user, _basic_user)
                    pass_ok = secrets.compare_digest(req_pass, _basic_pass)
                    if user_ok and pass_ok:
                        actor = req_user
                    else:
                        return _auth_error(
                            request,
                            content="Invalid credentials.",
                            status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="MLOps Dashboard"'},
                        )
                except Exception:  # noqa: BLE001
                    pass

            # 4. No matching auth layer — require credentials.
            if actor is None:
                # Determine which realm to advertise.
                if _basic_pass:
                    headers = {"WWW-Authenticate": 'Basic realm="MLOps Dashboard"'}
                else:
                    headers = {"WWW-Authenticate": 'Bearer realm="MLOps Dashboard"'}
                return _auth_error(
                    request,
                    content="Unauthorized — authentication required.",
                    status_code=401,
                    headers=headers,
                )

            request.state.actor = actor
            return await call_next(request)

    else:
        # No auth configured — set a default actor so routes never fail on AttributeError.
        @app.middleware("http")
        async def _noop_auth(request: Request, call_next):  # type: ignore[misc]
            request.state.actor = "anonymous"
            return await call_next(request)

    # ── App state ─────────────────────────────────────────────────────────────

    templates_dir = Path(__file__).parent / "templates"
    templates = Jinja2Templates(directory=str(templates_dir))

    app.state.runs_dir = Path(runs_dir).resolve()
    app.state.registry_dir = Path(registry_dir).resolve()
    app.state.datasets_dir = Path(datasets_dir).resolve()
    app.state.templates = templates
    app.state.slack_signing_secret = slack_signing_secret or ""
    app.state.teams_signing_secret = teams_signing_secret or ""

    app.state.training_catalog = {}
    app.state.training_queue = None
    if training_catalog:
        if not accounts and (not dashboard_password or api_key or oidc_issuer):
            raise RuntimeError("Browser training requires a Basic Auth operator password.")
        app.state.training_catalog = load_catalog(Path(training_catalog))
        app.state.training_queue = TrainingQueue(app.state.runs_dir)

    if hub_bridge_dir and not accounts:
        raise RuntimeError("Dashboard-to-Hub handoff requires named training accounts.")
    app.state.hub_bridge = HubBridge(hub_bridge_dir) if hub_bridge_dir else None
    app.include_router(router)
    app.include_router(training_router)
    app.include_router(dashboard_hub_router)

    return app
