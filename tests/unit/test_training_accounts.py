from __future__ import annotations

import base64

import pytest
import yaml
from fastapi.testclient import TestClient

from agentic_mlops.web.app import create_app
from agentic_mlops.web.training_accounts import load_accounts, make_password_hash, permits


def test_named_accounts_own_auth_and_cannot_write_legacy_routes(tmp_path):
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
    password = "local-testing-passphrase"
    pw_hash = make_password_hash(password)
    assert password not in pw_hash and pw_hash != make_password_hash(password)
    accounts.write_text(
        yaml.safe_dump(
            {
                role: {"role": role, "password_hash": pw_hash}
                for role in ("viewer", "operator", "approver")
            }
        )
    )
    args = {
        "training_catalog": str(catalog),
        "training_accounts": str(accounts),
        "runs_dir": str(tmp_path / "runs"),
    }
    with pytest.raises(RuntimeError, match="cannot be mixed"):
        create_app(**args, dashboard_password="legacy")
    with TestClient(create_app(**args)) as client:
        assert client.get("/training").status_code == 401
        for name, path in (
            ("viewer", "/training"),
            ("operator", "/training/x/decision"),
            ("approver", "/training"),
            ("approver", "/approve/legacy"),
            ("operator", "/workflows/legacy/resume"),
        ):
            header = "Basic " + base64.b64encode(f"{name}:{password}".encode()).decode()
            assert client.get("/api/me", headers={"Authorization": header}).json()["actor"] == name
            assert client.post(path, headers={"Authorization": header}).status_code == 403
    assert permits("operator", "POST", "/training/x/cancel")
    assert permits("operator", "POST", "/training/x/retry")
    assert permits("approver", "POST", "/training/x/decision")


def test_accounts_cannot_configure_no_approver(tmp_path):
    path = tmp_path / "accounts.yaml"
    path.write_text(
        yaml.safe_dump(
            {"a": {"role": "operator", "password_hash": make_password_hash("long-test-password")}}
        )
    )
    with pytest.raises(ValueError, match="named approver"):
        load_accounts(path)
