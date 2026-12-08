"""Handoff through two independently authenticated applications."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import time
from contextlib import contextmanager
from threading import Thread

import httpx2 as httpx
import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

from agentic_mlops.contracts.orchestrator import OrchestratorInput
from agentic_mlops.web.app import create_app
from agentic_mlops.web.hub_app import CSRF_COOKIE, create_hub_app
from agentic_mlops.web.hub_bridge import TTL_SECONDS
from agentic_mlops.web.training_accounts import make_password_hash
from tests.unit.test_model_hub_app import INVITE, PASSWORD, enroll, post, token

RUN_ID = "web-" + "a" * 32
SEND = f"/training/{RUN_ID}/hub"
BLOB = b"opaque test model bytes, not loaded"


@pytest.fixture
def transfer(tmp_path):
    bridge_dir = tmp_path / "private-bridge"
    hub = create_hub_app(
        tmp_path / "hub",
        INVITE,
        allowed_hosts=("testserver", "127.0.0.1"),
        bridge_dir=bridge_dir,
    )
    catalog = tmp_path / "catalog.yaml"
    for name in ("data.yaml", "training.yaml", "policy.yaml"):
        (tmp_path / name).write_text("{}")
    catalog.write_text(
        yaml.safe_dump(
            {
                "sample": {
                    "dataset_path": ".",
                    "data_yaml": "data.yaml",
                    "training_config": "training.yaml",
                    "promotion_policy": "policy.yaml",
                }
            }
        )
    )
    accounts = tmp_path / "accounts.yaml"
    hashed = make_password_hash(PASSWORD)
    accounts.write_text(
        yaml.safe_dump(
            {
                "approver": {"role": "approver", "password_hash": hashed},
                "other-approver": {"role": "approver", "password_hash": hashed},
                "operator": {"role": "operator", "password_hash": hashed},
                "viewer": {"role": "viewer", "password_hash": hashed},
            }
        )
    )
    dashboard = create_app(
        training_catalog=str(catalog),
        training_accounts=str(accounts),
        runs_dir=str(tmp_path / "runs"),
        hub_bridge_dir=str(bridge_dir),
    )
    queue = dashboard.state.training_queue
    inp = OrchestratorInput(
        workflow_id=RUN_ID,
        runs_dir=str(queue.runs_dir),
        dry_run=False,
        trigger="browser",
    )
    queue.submit("Example detector", inp, actor="operator")
    queue._set_outcome(RUN_ID, "pending_approval")
    assert queue.decide(RUN_ID, "approve_model", "approver")
    queue._set_outcome(RUN_ID, "approved")
    run = queue.runs_dir / RUN_ID
    artifact = run / "artifacts/training/best.pt"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(BLOB)
    report = run / "artifacts/evaluation/evaluation_report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"success": True, "metrics": {"recall": 0.91}}))
    sha = hashlib.sha256(BLOB).hexdigest()
    state = run / "state.json"
    state.write_text(
        json.dumps(
            {
                "status": "completed",
                "step_outputs": {
                    "approval": {
                        "approved": True,
                        "approved_weights_sha256": sha,
                        "approved_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                        "action": "approve_model",
                        "forced": False,
                        "approver": "approver",
                    },
                    "model_decision": {"decision": "promote"},
                    "evaluation": {
                        "weights_sha256": sha,
                        "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                    },
                },
            }
        )
    )
    return dashboard, hub, queue, artifact, report, state, bridge_dir


def _pair(body):
    found = re.search(r'<code class="hub-sha">([A-Za-z0-9_-]{43})</code>', body)
    assert found
    return found.group(1)


@contextmanager
def _listen(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", proxy_headers=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server.started
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            yield url
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def _http_signup(client, url, name):
    response = client.post(
        "/register",
        headers={"Origin": url},
        data={
            "username": name,
            "password": PASSWORD,
            "invite_code": INVITE,
            "csrf_token": token(client.get("/register")),
        },
    )
    assert response.status_code == 303
    assert client.get("/me/handoff").status_code == 200


def test_live_http_bridge_creates_owner_only_private_draft(transfer):
    dashboard, hub, *_ = transfer
    with (
        _listen(dashboard) as dash_url,
        _listen(hub) as hub_url,
        httpx.Client(base_url=dash_url, auth=("approver", PASSWORD), trust_env=False) as approver,
        httpx.Client(base_url=hub_url, trust_env=False) as alice,
        httpx.Client(base_url=hub_url, trust_env=False) as bob,
    ):
        _http_signup(alice, hub_url, "alice")
        _http_signup(bob, hub_url, "bob")
        code = _pair(
            alice.post(
                "/me/handoff/pair",
                headers={"Origin": hub_url},
                data={
                    "csrf_token": alice.cookies.get(CSRF_COOKIE),
                },
            ).text
        )
        assert approver.get(SEND).status_code == 200
        staged = approver.post(SEND, headers={"Origin": dash_url}, data={"pairing_code": code})
        assert staged.status_code == 200 and "Ready to import" in staged.text
        assert (
            approver.post(
                SEND,
                headers={"Origin": dash_url},
                data={
                    "pairing_code": code,
                },
            ).status_code
            == 409
        )
        assert RUN_ID in alice.get("/me/handoff").text
        assert RUN_ID not in bob.get("/me/handoff").text
        handoff = hashlib.sha256(code.encode()).hexdigest()
        route = f"/me/handoff/{handoff}/import"
        stranger = bob.post(route, data={"csrf_token": bob.cookies.get(CSRF_COOKIE)})
        assert stranger.status_code == 409
        assert alice.post(route, data={"csrf_token": "invalid"}).status_code == 403
        result = alice.post(route, data={"csrf_token": alice.cookies.get(CSRF_COOKIE)})
        assert result.status_code == 303
        model = result.headers["location"]
        assert (
            alice.post(route, data={"csrf_token": alice.cookies.get(CSRF_COOKIE)}).headers[
                "location"
            ]
            == model
        )
        assert "Dashboard provenance" in alice.get(model).text
        assert "recall: 0.9100" in alice.get(model).text
        assert alice.get(model + "/download").content == BLOB
        assert bob.get(model).status_code == bob.get(model + "/download").status_code == 404
        assert "Example detector" not in alice.get("/").text
        assert "Example detector" not in bob.get("/").text


def test_bridge_denies_wrong_role_origin_approval_report_and_artifact(transfer):
    dashboard, hub, queue, artifact, report, state, _ = transfer
    with TestClient(hub) as hub_client, TestClient(dashboard) as dash:
        enroll(hub_client, "alice")
        hub_client.get("/me/handoff")
        code = _pair(post(hub_client, "/me/handoff/pair").text)
        data = {"pairing_code": code}
        origin = {"Origin": "http://testserver"}
        owner = ("approver", PASSWORD)
        assert dash.post(SEND, data=data, headers=origin).status_code == 401
        for other in ("viewer", "operator"):
            assert (
                dash.post(SEND, data=data, headers=origin, auth=(other, PASSWORD)).status_code
                == 403
            )
        assert (
            dash.post(
                SEND, data=data, headers=origin, auth=("other-approver", PASSWORD)
            ).status_code
            == 409
        )
        assert (
            dash.post(SEND, data=data, headers={"Origin": "http://hub"}, auth=owner).status_code
            == 403
        )
        for status in ("blocked", "pending_approval", "rejected"):
            queue._set_outcome(RUN_ID, status)
            assert dash.post(SEND, data=data, headers=origin, auth=owner).status_code == 409
        queue._set_outcome(RUN_ID, "approved")
        original = state.read_text()
        missing = json.loads(original)
        del missing["step_outputs"]["approval"]["approved_weights_sha256"]
        state.write_text(json.dumps(missing))
        assert dash.post(SEND, data=data, headers=origin, auth=owner).status_code == 409
        missing = json.loads(original)
        missing["step_outputs"]["approval"]["approved_report_sha256"] = "0" * 64
        state.write_text(json.dumps(missing))
        assert dash.post(SEND, data=data, headers=origin, auth=owner).status_code == 409
        state.write_text(original)
        original_report = report.read_bytes()
        report.write_bytes(original_report + b" ")
        assert dash.post(SEND, data=data, headers=origin, auth=owner).status_code == 409
        report.write_bytes(original_report)
        artifact.write_bytes(BLOB + b" altered")
        assert dash.post(SEND, data=data, headers=origin, auth=owner).status_code == 409
        other = artifact.with_name("other.pt")
        other.write_bytes(BLOB)
        artifact.unlink()
        artifact.symlink_to(other)
        assert dash.post(SEND, data=data, headers=origin, auth=owner).status_code == 409
        assert RUN_ID not in hub_client.get("/me/handoff").text


def test_handoff_expiration_and_instance_binding(transfer, monkeypatch, tmp_path):
    dashboard, hub, *_ = transfer
    with TestClient(hub) as alice:
        enroll(alice, "alice")
        alice.get("/me/handoff")
        expiry = _pair(post(alice, "/me/handoff/pair").text)
        clock = time.time()
        monkeypatch.setattr(
            "agentic_mlops.web.hub_bridge.time.time", lambda: clock + TTL_SECONDS + 1
        )
        with TestClient(dashboard) as dash:
            assert (
                dash.post(
                    SEND,
                    data={"pairing_code": expiry},
                    headers={"Origin": "http://testserver"},
                    auth=("approver", PASSWORD),
                ).status_code
                == 409
            )
        other_hub = create_hub_app(
            tmp_path / "second_hub",
            INVITE,
            allowed_hosts=("testserver",),
            bridge_dir=transfer[-1],
        )
        assert hub.state.hub_models.installation_id != other_hub.state.hub_models.installation_id


def test_hub_rechecks_staged_bytes_before_creating_draft(transfer):
    dashboard, hub, *_, bridge = transfer
    with TestClient(hub) as alice, TestClient(dashboard) as dash:
        enroll(alice, "alice")
        alice.get("/me/handoff")
        code = _pair(post(alice, "/me/handoff/pair").text)
        staged = dash.post(
            SEND,
            data={"pairing_code": code},
            headers={"Origin": "http://testserver"},
            auth=("approver", PASSWORD),
        )
        assert staged.status_code == 200
        handoff = hashlib.sha256(code.encode()).hexdigest()
        (bridge / f"{handoff}.pt").write_bytes(b"changed after staging")
        denied = post(alice, f"/me/handoff/{handoff}/import")
        assert denied.status_code == 409
        assert "does not match its verified fingerprint" in denied.text
        assert "Example detector" not in alice.get("/me").text


def test_bridge_disabled_without_explicit_config(tmp_path):
    dashboard = create_app()
    assert TestClient(dashboard).get(SEND).status_code == 404
    with pytest.raises(RuntimeError, match="named training accounts"):
        create_app(hub_bridge_dir=str(tmp_path / "bridge"))
    hub = create_hub_app(tmp_path / "hub", INVITE, allowed_hosts=("testserver",))
    with TestClient(hub) as alice:
        enroll(alice, "alice")
        assert alice.get("/me/handoff").status_code == 404
