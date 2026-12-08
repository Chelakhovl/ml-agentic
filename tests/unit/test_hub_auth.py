"""Storage and browser contract tests for standalone Model Hub auth."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.templating import Jinja2Templates  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from jinja2 import ChoiceLoader, DictLoader  # noqa: E402

from agentic_mlops.web import hub_auth  # noqa: E402
from agentic_mlops.web.hub_auth import SESSION_COOKIE, SESSION_SECONDS, AuthError, HubAuth  # noqa: E402
from agentic_mlops.web.hub_auth_routes import router  # noqa: E402

INVITE = "fixture-invite-a-long-string"
PASSWORD = "long test-only passphrase"
CSRF = "a-test-token-provided-by-hub-middleware"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(hub_auth, "_KDF_ITERATIONS", 3000)
    path = tmp_path / "hub.sqlite"
    return path, HubAuth(path, INVITE)


def test_invite_unique_name_password_and_revocable_hashed_session(db):
    path, auth = db
    with pytest.raises(AuthError, match="invite code") as denied:
        auth.register("Someone", PASSWORD, "wrong-invite", "browser")
    assert denied.value.status == 403
    with pytest.raises(AuthError, match="12–128"):
        auth.register("Someone", "too short", INVITE, "browser")
    alice = auth.register("Alice", PASSWORD, INVITE, "browser")
    auth.register("Bob", PASSWORD, INVITE, "browser")
    with pytest.raises(AuthError, match="already registered") as conflict:
        auth.register("ALICE", PASSWORD, INVITE, "browser")
    assert conflict.value.status == 409
    token = auth.sign_in("aLiCe", PASSWORD, "browser")
    assert auth.get_user(token) == alice
    assert HubAuth(path, "rotated-invite").get_user(token) == alice
    with closing(sqlite3.connect(path)) as conn:
        credentials = conn.execute("SELECT password_salt, password_hash FROM hub_users").fetchall()
        stored = conn.execute("SELECT token_hash FROM hub_sessions").fetchall()
    assert len({salt for salt, _ in credentials}) == 2
    assert len({digest for _, digest in credentials}) == 2
    assert all(PASSWORD.encode() not in digest for _, digest in credentials)
    assert stored == [(hashlib.sha256(token.encode()).digest(),)]
    auth.sign_out(token)
    assert auth.get_user(token) is None


def test_expiry_rate_limits_and_generic_login_errors(db, monkeypatch):
    _, auth = db
    now = 1_000_000
    monkeypatch.setattr(hub_auth.time, "time", lambda: now)
    monkeypatch.setattr(hub_auth, "_LOGIN_ACCOUNT_LIMIT", 2)
    alice = auth.register("Alice", PASSWORD, INVITE, "client")
    token = auth.sign_in("Alice", PASSWORD, "client")
    for name in ("nobody", "Alice", "ALICE"):
        with pytest.raises(AuthError) as denied:
            auth.sign_in(name, "incorrect passphrase", "client")
        assert denied.value.status == 401
        assert str(denied.value) == "The username or password is incorrect."
    with pytest.raises(AuthError) as locked:
        auth.sign_in("alice", PASSWORD, "client")
    assert locked.value.status == 429
    assert locked.value.retry_after == hub_auth._LOGIN_WINDOW_SECONDS
    assert auth.get_user(token) == alice
    now += SESSION_SECONDS
    assert auth.get_user(token) is None
    assert auth.get_user(auth.sign_in("alice", PASSWORD, "client")) == alice


def test_registration_limits_invite_guesses(db, monkeypatch):
    _, auth = db
    monkeypatch.setattr(hub_auth, "_REGISTER_LIMIT", 1)
    with pytest.raises(AuthError) as denied:
        auth.register("Alice", PASSWORD, "wrong-invite", "browser")
    assert denied.value.status == 403
    with pytest.raises(AuthError) as locked:
        auth.register("Alice", PASSWORD, INVITE, "browser")
    assert locked.value.status == 429


def _app_with_middleware_contract(auth):
    app = FastAPI()
    templates = Jinja2Templates(directory=Path(hub_auth.__file__).parent / "templates")
    templates.env.loader = ChoiceLoader(
        [templates.env.loader, DictLoader({"hub_base.html": "{% block content %}{% endblock %}"})]
    )
    app.state.templates = templates
    app.state.hub_auth = auth
    app.state.hub_secure = True

    @app.middleware("http")
    async def simulated_state(request: Request, call_next):
        request.state.hub_user = auth.get_user(request.cookies.get(SESSION_COOKIE))
        # The standalone app verifies a signed, bound cookie; the route tests
        # separately isolate the requirement that middleware populated this field.
        request.state.hub_csrf = CSRF if request.cookies.get("fixture") == "valid" else None
        return await call_next(request)

    app.include_router(router)
    return app


def test_browser_registration_signout_session_cookie_and_safe_redirect(db):
    _, auth = db
    with TestClient(
        _app_with_middleware_contract(auth),
        base_url="https://testserver",
        follow_redirects=False,
    ) as client:
        data = {
            "username": "Kara",
            "password": PASSWORD,
            "invite_code": INVITE,
            "csrf_token": CSRF,
        }
        bad = client.post("/register", data=data)
        assert bad.status_code == 403
        assert SESSION_COOKIE not in client.cookies

        client.cookies.set("fixture", "valid")
        page = client.get("/register")
        assert page.status_code == 200
        assert f'name="csrf_token" value="{CSRF}"' in page.text
        good = client.post("/register?next=https://invalid.test", data=data)
        assert good.status_code == 303
        assert good.headers["location"] == "/me"
        cookie = good.headers["set-cookie"]
        assert all(
            attribute in cookie
            for attribute in ("HttpOnly", "Secure", "SameSite=lax", f"Max-Age={SESSION_SECONDS}")
        )
        token = client.cookies[SESSION_COOKIE]
        assert auth.get_user(token)["name"] == "Kara"
        assert client.get("/sign-out").status_code == 405

        invalid_logout = client.post("/sign-out", data={"csrf_token": "not-the-token"})
        assert invalid_logout.status_code == 403
        assert auth.get_user(token) is not None
        valid_logout = client.post("/sign-out", data={"csrf_token": CSRF})
        assert valid_logout.status_code == 303
        assert valid_logout.headers["location"] == "/sign-in"
        assert auth.get_user(token) is None
        assert SESSION_COOKIE not in client.cookies

        signin = client.post("/sign-in?next=https://invalid.test", data=data)
        assert signin.status_code == 303
        assert signin.headers["location"] == "/me"
        assert client.cookies[SESSION_COOKIE] != token
