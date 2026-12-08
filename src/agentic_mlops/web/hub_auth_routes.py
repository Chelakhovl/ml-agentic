"""Invite-only hub registration and browser session forms."""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from .hub_auth import SESSION_COOKIE, SESSION_SECONDS, AuthError, HubAuth

router = APIRouter()


def _auth(request: Request) -> HubAuth:
    return request.app.state.hub_auth


def _source(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _csrf(request: Request, submitted: str) -> bool:
    valid = getattr(request.state, "hub_csrf", "")
    return bool(valid and submitted) and hmac.compare_digest(
        valid.encode("utf-8"), submitted.encode("utf-8")
    )


def _page(
    request: Request, template: str, error: AuthError | None = None, *, username: str = ""
) -> Response:
    headers = {"Cache-Control": "no-store"}
    if error and error.retry_after is not None:
        headers["Retry-After"] = str(error.retry_after)
    return request.app.state.templates.TemplateResponse(
        request=request,
        name=template,
        context={
            "csrf": getattr(request.state, "hub_csrf", "") or "",
            "error": str(error) if error else None,
            "username": username[:32],
        },
        status_code=error.status if error else 200,
        headers=headers,
    )


def _finish_sign_in(request: Request, token: str) -> RedirectResponse:
    response = RedirectResponse("/me", status_code=303, headers={"Cache-Control": "no-store"})
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_SECONDS,
        httponly=True,
        secure=request.app.state.hub_secure,
        samesite="lax",
        path="/",
    )
    return response


@router.get("/sign-in", response_class=HTMLResponse)
def hub_sign_in_page(request: Request):
    if getattr(request.state, "hub_user", None):
        return RedirectResponse("/me", status_code=303)
    return _page(request, "hub_sign_in.html")


@router.post("/sign-in", response_class=HTMLResponse)
def hub_sign_in(
    request: Request,
    username: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
    csrf_token: Annotated[str, Form()] = "",
):
    if not _csrf(request, csrf_token):
        return _page(
            request, "hub_sign_in.html", AuthError(403, "Reload the sign-in page and try again.")
        )
    try:
        token = _auth(request).sign_in(username, password, _source(request))
    except AuthError as exc:
        return _page(request, "hub_sign_in.html", exc, username=username)
    # Renew session identity after re-authentication in the same browser.
    _auth(request).sign_out(request.cookies.get(SESSION_COOKIE))
    return _finish_sign_in(request, token)


@router.get("/register", response_class=HTMLResponse)
def hub_register_page(request: Request):
    if getattr(request.state, "hub_user", None):
        return RedirectResponse("/me", status_code=303)
    return _page(request, "hub_register.html")


@router.post("/register", response_class=HTMLResponse)
def hub_register(
    request: Request,
    username: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
    invite_code: Annotated[str, Form()] = "",
    csrf_token: Annotated[str, Form()] = "",
):
    if not _csrf(request, csrf_token):
        return _page(
            request,
            "hub_register.html",
            AuthError(403, "Reload the registration page and try again."),
        )
    if getattr(request.state, "hub_user", None):
        return RedirectResponse("/me", status_code=303)
    try:
        user = _auth(request).register(username, password, invite_code, _source(request))
    except AuthError as exc:
        return _page(request, "hub_register.html", exc, username=username)
    return _finish_sign_in(request, _auth(request).create_session(user["id"]))


@router.post("/sign-out")
def hub_sign_out(request: Request, csrf_token: Annotated[str, Form()] = ""):
    if not _csrf(request, csrf_token):
        return _page(
            request,
            "hub_sign_in.html",
            AuthError(403, "Return to the hub and try signing out again."),
        )
    _auth(request).sign_out(request.cookies.get(SESSION_COOKIE))
    response = RedirectResponse("/sign-in", status_code=303, headers={"Cache-Control": "no-store"})
    response.delete_cookie(
        SESSION_COOKIE, path="/", secure=request.app.state.hub_secure, httponly=True, samesite="lax"
    )
    return response
