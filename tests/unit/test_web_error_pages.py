"""Verify dashboard errors via real ASGI routes and auth middleware."""

from __future__ import annotations

import base64
import re

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from agentic_mlops.web.app import create_app  # noqa: E402
from agentic_mlops.web.training_accounts import make_password_hash  # noqa: E402

HTML = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8", "Sec-Fetch-Mode": "navigate"}


def _check_page(response, status, title):
    assert response.status_code == status
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert "Accept" in response.headers["vary"]
    assert f'<h1 id="error-title">{title}</h1>' in response.text
    assert re.search(r'<main\b[^>]*aria-labelledby="error-title"', response.text)
    assert re.search(r'<nav\b[^>]*aria-label="Recovery links"', response.text)
    assert 'href="http://testserver/"' in response.text


def test_sign_in_uses_authentication_challenge():
    with TestClient(create_app(dashboard_password="test-only-password")) as client:
        browser = client.get("/", headers=HTML)
        _check_page(browser, 401, "Sign-in required")
        assert browser.headers["www-authenticate"] == 'Basic realm="MLOps Dashboard"'
        machine = client.get("/api/me", headers=HTML)
        assert machine.status_code == 401
        assert machine.headers["www-authenticate"] == browser.headers["www-authenticate"]
        assert machine.text == "Unauthorized — authentication required."


def test_forbidden_uses_role_middleware(tmp_path):
    (tmp_path / "dataset").mkdir()
    for name in ("data.yaml", "training.yaml", "policy.yaml"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "demo": {
                    "dataset_path": "dataset",
                    "data_yaml": "data.yaml",
                    "training_config": "training.yaml",
                    "promotion_policy": "policy.yaml",
                }
            }
        ),
        encoding="utf-8",
    )
    accounts = tmp_path / "accounts.yaml"
    password = "test-only-password"
    fixture_hash = make_password_hash(password)
    accounts.write_text(
        yaml.safe_dump(
            {
                role: {"role": role, "password_hash": fixture_hash}
                for role in ("operator", "approver", "viewer")
            }
        ),
        encoding="utf-8",
    )
    auth = "Basic " + base64.b64encode(f"viewer:{password}".encode()).decode()
    app = create_app(
        runs_dir=str(tmp_path / "runs"),
        training_catalog=str(catalog),
        training_accounts=str(accounts),
    )
    with TestClient(app) as client:
        forbidden = client.post(
            "/training",
            headers={**HTML, "Authorization": auth, "Origin": "http://testserver"},
            data={"workflow_id": "web-" + "0" * 32, "profile": "demo"},
        )
    _check_page(forbidden, 403, "You don’t have access")


def test_not_found_respects_navigation_and_machine_content_negotiation(tmp_path):
    with TestClient(create_app(runs_dir=str(tmp_path))) as client:
        _check_page(client.get("/workflows/unavailable", headers=HTML), 404, "Page not found")
        _check_page(client.get("/unavailable", headers=HTML), 404, "Page not found")
        for path in ("/api/not-found", "/webhooks/not-found"):
            machine = client.get(path, headers=HTML)
            assert machine.status_code == 404
            assert machine.json() == {"detail": "Not Found"}
        for accept in ("application/json", "text/html;q=0", "text/html;q=0.2,application/json"):
            preferred_json = client.get("/unavailable", headers={"Accept": accept})
            assert preferred_json.json() == {"detail": "Not Found"}
        fetch = client.get("/unavailable", headers={**HTML, "Sec-Fetch-Mode": "cors"})
        assert fetch.json() == {"detail": "Not Found"}


def test_web_and_api_validation_use_their_own_contracts(tmp_path):
    app = create_app(runs_dir=str(tmp_path))

    @app.get("/api/validate")
    def validate(count: int):
        return count

    with TestClient(app) as client:
        _check_page(client.post("/training", headers=HTML), 422, "Check the form")
        result = client.get("/api/validate?count=bad", headers=HTML)
        assert result.status_code == 422
        assert result.json()["detail"][0]["loc"] == ["query", "count"]


def test_unknown_server_error_does_not_expose_internal_details(tmp_path):
    app = create_app(runs_dir=str(tmp_path))

    @app.get("/broken")
    @app.get("/api/broken")
    def broken():
        raise RuntimeError("server-local marker not meant for clients")

    @app.get("/known-error")
    def known_error():
        raise HTTPException(500, detail="server-local marker not meant for clients")

    with TestClient(app, raise_server_exceptions=False) as client:
        for path in ("/broken", "/known-error"):
            result = client.get(path, headers=HTML)
            _check_page(result, 500, "Something went wrong")
            assert "server-local marker" not in result.text
            assert "Traceback" not in result.text
        machine = client.get("/api/broken", headers=HTML)
        assert machine.status_code == 500
        assert machine.text == "Internal Server Error"
