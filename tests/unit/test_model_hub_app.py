"""Member-facing access rules and publication lifecycle through the complete app."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from agentic_mlops.web.hub_app import CSRF_COOKIE, create_hub_app
from agentic_mlops.web.hub_auth import SESSION_COOKIE

INVITE = "internal-fixture-not-a-real-secret"
PASSWORD = "long-testing-only-passphrase"
ORIGIN = {"Origin": "http://testserver"}
NAME = "Sample detector"
META = {
    "name": NAME,
    "version": "1.0",
    "description": "Test model for review",
    "results": "Demo: precision 90% on a held-out fixture",
    "license": "Internal testing only",
}


def fixture_weights() -> bytes:
    """Valid, tiny safetensors container (one F32 parameter); no model loader needed."""
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
    padded = header.encode().ljust((len(header) + 7) // 8 * 8, b" ")
    return len(padded).to_bytes(8, "little") + padded + b"\0\0\0\0"


def token(page):
    found = re.search(r'name="csrf_token"\s+value="([^"]+)"', page.text)
    assert found, page.text[:800]
    return found.group(1)


def enroll(client, name):
    sign_up = client.get("/register")
    form = dict(username=name, password=PASSWORD, invite_code=INVITE, csrf_token=token(sign_up))
    result = client.post("/register", data=form, headers=ORIGIN, follow_redirects=False)
    assert result.status_code == 303 and result.headers["location"] == "/me"
    return result


def post(client, path, **fields):
    return client.post(
        path,
        data={"csrf_token": client.cookies.get(CSRF_COOKIE), **fields},
        headers=ORIGIN,
        follow_redirects=False,
    )


@pytest.fixture
def hub(tmp_path):
    return create_hub_app(
        tmp_path / "hub", INVITE, allowed_hosts=("testserver",), max_model_bytes=256
    )


def test_private_upload_publishing_download_and_reviews(hub):
    weights = fixture_weights()
    with TestClient(hub) as alice, TestClient(hub) as bob, TestClient(hub) as guest:
        assert guest.get("/", follow_redirects=False).headers["location"] == "/sign-in"
        for client, name in [(alice, "alice"), (bob, "bob")]:
            response = enroll(client, name)
            assert "httponly" in response.headers["set-cookie"].lower()
            assert client.get("/me").status_code == 200

        form = alice.get("/models/new")
        created = alice.post(
            "/models/new",
            data={**META, "csrf_token": token(form)},
            files={"file": ("detector.safetensors", weights, "application/octet-stream")},
            headers=ORIGIN,
            follow_redirects=False,
        )
        assert created.status_code == 303, created.text
        path = created.headers["location"]
        model_id = path.rsplit("/", 1)[-1]
        assert NAME in alice.get("/me").text
        assert NAME not in alice.get("/").text
        assert NAME not in bob.get("/me").text and NAME not in bob.get("/").text
        assert bob.get(path).status_code == bob.get(path + "/download").status_code == 404
        assert alice.get(path + "/download").content == weights
        assert guest.get(path + "/download", follow_redirects=False).status_code == 303
        assert post(bob, path + "/publish").status_code == 404

        assert post(alice, path + "/publish").status_code == 303
        assert NAME in bob.get("/?q=detector").text
        assert NAME not in bob.get("/?q=not-present").text
        assert NAME not in bob.get("/me").text
        info = bob.get(path)
        assert META["description"] in info.text and META["results"] in info.text
        artifact = bob.get(path + "/download")
        assert artifact.content == weights
        assert artifact.headers["content-type"] == "application/octet-stream"
        assert artifact.headers["content-disposition"].startswith("attachment;")
        assert artifact.headers["x-content-type-options"] == "nosniff"

        assert post(alice, path + "/rate", score=5).status_code == 403
        assert post(bob, path + "/rate", score=7).status_code == 422
        assert post(bob, path + "/rate", score=4).status_code == 303
        assert post(bob, path + "/rate", score=5).status_code == 303
        assert post(bob, path + "/comment", body="Helpful on <test images>.").status_code == 303
        assert "Helpful on &lt;test images&gt;." in alice.get(path).text
        store = hub.state.hub_models
        alice_id = hub.state.hub_auth.get_user(alice.cookies.get(SESSION_COOKIE))["id"]
        row = store.get_model(model_id, alice_id)
        assert row["rating_count"] == 1 and row["rating_average"] == 5
        comment = store.comments(model_id, alice_id)[0]
        assert post(alice, f"{path}/comments/{comment['id']}/delete").status_code == 404
        assert post(bob, f"{path}/comments/{comment['id']}/delete").status_code == 303

        assert post(alice, path + "/unpublish").status_code == 303
        assert bob.get(path).status_code == bob.get(path + "/download").status_code == 404
        assert alice.get(path + "/edit").status_code == 409
        assert post(alice, path + "/delete").status_code == 422
        assert post(alice, path + "/delete", confirm="yes").status_code == 303
        assert alice.get(path).status_code == 404


def test_csrf_invitation_upload_limits_and_session_revocation(hub):
    with TestClient(hub) as member:
        csrf = token(member.get("/register"))
        fields = dict(username="carol", password=PASSWORD, invite_code="incorrect", csrf_token=csrf)
        rejected = member.post("/register", data=fields, headers=ORIGIN, follow_redirects=False)
        assert rejected.status_code in {400, 403, 422}
        cross_origin = member.post(
            "/register",
            data={**fields, "invite_code": INVITE},
            headers={"Origin": "http://another.test"},
            follow_redirects=False,
        )
        assert cross_origin.status_code == 403
        member.cookies.clear()
        assert (
            member.post(
                "/register",
                data={**fields, "invite_code": INVITE},
                headers=ORIGIN,
                follow_redirects=False,
            ).status_code
            == 403
        )
        enroll(member, "carol")
        csrf = token(member.get("/models/new"))
        assert member.cookies.get(CSRF_COOKIE) == csrf
        without_fields = {**META, "csrf_token": csrf}
        for filename, content in (("not-a-model.txt", b"not accepted"), ("large.pt", b"x" * 257)):
            response = member.post(
                "/models/new",
                data=without_fields,
                files={"file": (filename, content)},
                headers=ORIGIN,
            )
            assert response.status_code == 422
        huge = member.post(
            "/models/new",
            data=without_fields,
            files={"file": ("too-large.pt", bytes(2 * 1024 * 1024))},
            headers=ORIGIN,
        )
        assert huge.status_code == 413
        assert NAME not in member.get("/me").text
        stale_token = member.cookies.get(SESSION_COOKIE)
        assert post(member, "/sign-out").status_code == 303
        assert hub.state.hub_auth.get_user(stale_token) is None
        assert member.get("/me", follow_redirects=False).status_code == 303


def test_draft_requires_evaluation_and_can_be_edited(hub):
    with TestClient(hub) as member:
        enroll(member, "daria")
        csrf = token(member.get("/models/new"))
        draft = member.post(
            "/models/new",
            data={"name": NAME, "version": "1", "csrf_token": csrf},
            files={"file": ("draft.safetensors", fixture_weights())},
            headers=ORIGIN,
            follow_redirects=False,
        )
        assert draft.status_code == 303
        path = draft.headers["location"]
        publication = post(member, path + "/publish")
        assert publication.status_code == 422 and "test results" in publication.text
        assert post(member, path + "/edit", **META).status_code == 303
        assert post(member, path + "/publish").status_code == 303
        assert post(member, path + "/edit", **META).status_code == 409
        assert member.get("/datasets").status_code == 404
