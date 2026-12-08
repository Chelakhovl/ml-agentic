"""Offline tests for the Azure deployment SDK contract and guarded rollout."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from copy import deepcopy
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agentic_mlops.contracts.azure_ml import AzureMLConfig
from agentic_mlops.contracts.deployment import DeploymentInput, DeploymentStatus
from agentic_mlops.integrations.azure_ml_online_endpoint import AzureMLOnlineEndpointDeployer

SHA = "a" * 64


def config() -> AzureMLConfig:
    return AzureMLConfig.model_validate(
        {
            "subscription_id": "fake-subscription",
            "resource_group": "example-rg",
            "workspace_name": "example-ws",
            "compute_name": "test-compute",
            "environment": {"mode": "registered", "registered_environment": "azureml:serve:1"},
        }
    )


class MissingEndpoint(Exception):
    pass


class Endpoints:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.operations = []
        self.invokes = 0
        self.reject_invocation = None
        self.score_sha = SHA
        self.invoke_failures = []

    def get(self, *, name):
        self.operations.append(("get", name))
        if self.endpoint is None:
            raise MissingEndpoint
        return deepcopy(self.endpoint)

    def begin_create_or_update(self, endpoint):
        self.operations.append(("send", dict(endpoint.traffic)))
        self.endpoint = deepcopy(endpoint)
        return SimpleNamespace(result=lambda: deepcopy(endpoint))

    def invoke(self, *, endpoint_name, deployment_name, request_file):
        self.invokes += 1
        self.operations.append(("invoke", endpoint_name, deployment_name))
        preexisting_traffic = deepcopy(self.endpoint.traffic)
        self.invoke_failures.append(preexisting_traffic)
        payload = json.loads(Path(request_file).read_text())
        assert payload["image_base64"] and "image_path" not in payload
        if self.invokes == self.reject_invocation:
            return json.dumps({"model_sha256": SHA, "detections": []})
        return json.dumps(
            {
                "model_sha256": self.score_sha,
                "detections": [
                    {"class_id": 5, "confidence": 0.94},
                ],
            }
        )


class Deployments:
    def __init__(self, ops):
        self.ops = ops

    def begin_create_or_update(self, candidate):
        self.ops.operations.append(("create_candidate", candidate))
        return SimpleNamespace(result=lambda: candidate)


def deployment_input(tmp_path, **overrides):
    buffer = BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="PNG")
    image = buffer.getvalue()
    path = tmp_path / "golden.json"
    path.write_text(
        json.dumps(
            {
                "image_base64": base64.b64encode(image).decode("ascii"),
                "image_sha256": hashlib.sha256(image).hexdigest(),
                "expected_class_id": 5,
                "min_confidence": 0.65,
            }
        )
    )
    attrs = dict(
        model_name="orchard",
        azure_model_name="orchard-asset",
        azure_model_version=3,
        backend="azure_ml",
        target="staging",
        expected_weights_sha256=SHA,
        azure_probe_path=str(path),
    )
    return DeploymentInput(**{**attrs, **overrides})


def fake_deployer(monkeypatch, traffic, mirror=None):
    monkeypatch.setitem(
        sys.modules, "azure.core.exceptions", SimpleNamespace(ResourceNotFoundError=MissingEndpoint)
    )
    initial = (
        SimpleNamespace(
            traffic=traffic,
            mirror_traffic=mirror or {},
            scoring_uri="https://example.invalid/score",
        )
        if traffic is not None
        else None
    )
    ops = Endpoints(initial)
    client = SimpleNamespace(online_endpoints=ops, online_deployments=Deployments(ops))
    deployer = AzureMLOnlineEndpointDeployer(config(), SimpleNamespace(create=lambda _: client))
    monkeypatch.setattr(
        deployer,
        "_build_endpoint",
        lambda name: SimpleNamespace(
            name=name, traffic={}, mirror_traffic={}, scoring_uri="https://example.invalid/score"
        ),
    )
    monkeypatch.setattr(
        deployer,
        "_build_deployment",
        lambda name, endpoint, inp: SimpleNamespace(name=name, endpoint=endpoint),
    )
    return deployer, ops


def test_missing_digest_is_blocked_before_sdk(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 100})
    outcome = deployer.deploy(deployment_input(tmp_path, expected_weights_sha256=None), tmp_path)
    assert outcome.status == DeploymentStatus.BLOCKED
    assert ops.operations == []


@pytest.mark.parametrize("percent", [0, 101])
def test_invalid_traffic_percentage_is_never_silently_replaced(tmp_path, monkeypatch, percent):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 100})
    unsafe = deployment_input(tmp_path).model_copy(update={"canary_percentage": percent})
    outcome = deployer.deploy(unsafe, tmp_path)
    assert outcome.status == DeploymentStatus.BLOCKED
    assert ops.operations == []


def test_canary_uses_live_routing_and_probes_before_writes(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"live-blue": 100, "retired": 0})
    result = deployer.deploy(deployment_input(tmp_path, canary_percentage=10), tmp_path)
    assert result.success
    assert result.scoring_uri == "https://example.invalid/score"
    assert result.azure_deployment_name and result.canary_percentage == 10
    assert ops.invoke_failures[0] == {"live-blue": 100, "retired": 0}
    assert ops.endpoint.traffic == {"live-blue": 90, result.azure_deployment_name: 10}
    manifest = json.loads((tmp_path / "azure_deployment_manifest.json").read_text())
    assert manifest["weights_sha256"] == SHA
    assert manifest["verified_traffic"] == ops.endpoint.traffic


@pytest.mark.parametrize("traffic", [None, {}, {"blue": 90, "green": 10}])
def test_canary_without_unique_incumbent_does_not_write(tmp_path, monkeypatch, traffic):
    deployer, ops = fake_deployer(monkeypatch, traffic)
    result = deployer.deploy(deployment_input(tmp_path, canary_percentage=10), tmp_path)
    assert result.status == DeploymentStatus.BLOCKED
    assert [op[0] for op in ops.operations] == ["get"]


def test_full_initial_staging_is_routed_after_golden_score(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, None)
    result = deployer.deploy(deployment_input(tmp_path), tmp_path)
    assert result.success and ops.invoke_failures[0] == {}
    assert ops.endpoint.traffic == {result.azure_deployment_name: 100}


def test_wrong_probe_response_leaves_incumbent_unmodified(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 100})
    ops.score_sha = "b" * 64
    result = deployer.deploy(deployment_input(tmp_path), tmp_path)
    assert not result.success
    assert "identity" in result.message
    assert not any(op[0] == "send" for op in ops.operations)
    assert ops.endpoint.traffic == {"blue": 100}


def test_post_cutover_probe_failure_restores_previous_routing(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 80, "green": 20})
    ops.reject_invocation = 2
    result = deployer.deploy(deployment_input(tmp_path), tmp_path)
    assert result.status == DeploymentStatus.FAILED
    assert "restored and verified" in result.message
    assert ops.endpoint.traffic == {"blue": 80, "green": 20}
    assert not (tmp_path / "azure_deployment_manifest.json").exists()


def _h6_approval(tmp_path, version):
    inp = deployment_input(tmp_path, target="production")
    fixture = json.loads(Path(inp.azure_probe_path).read_text())
    approval = tmp_path / "approval.json"
    approval.write_text(
        json.dumps(
            {
                "status": "approved",
                "backend": "azure_ml",
                "target": "production",
                "subscription_id": "fake-subscription",
                "resource_group": "example-rg",
                "workspace": "example-ws",
                "endpoint_name": "orchard-production",
                "azure_model_name": "orchard-asset",
                "azure_model_version": version,
                "weights_sha256": SHA,
                "canary_percentage": 100,
                "golden_image_sha256": fixture["image_sha256"],
                "golden_expected_class_id": fixture["expected_class_id"],
                "golden_min_confidence": fixture["min_confidence"],
                "rollback_plan": "Restore incumbent",
                "approver": "Release owner",
                "approved_at": datetime.now(UTC).isoformat(),
            }
        )
    )
    return inp.model_copy(
        update={"production_approval_path": str(approval), "rollback_plan": "Restore incumbent"}
    )


def test_h6_rejects_approval_for_different_pinned_version(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 100})
    assert deployer.deploy(_h6_approval(tmp_path, 99), tmp_path).status == DeploymentStatus.BLOCKED
    assert ops.operations == []


def test_exact_bound_h6_acceptance_is_exercised_using_fake_only(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 100})
    result = deployer.deploy(_h6_approval(tmp_path, 3), tmp_path)
    assert result.status == DeploymentStatus.DEPLOYED_TO_PRODUCTION
    assert ops.invoke_failures[0] == {"blue": 100}


def test_real_sdk_deployment_entities_offline(tmp_path):
    entities = pytest.importorskip("azure.ai.ml.entities")
    deployer = AzureMLOnlineEndpointDeployer(config(), SimpleNamespace())
    inp = deployment_input(tmp_path)
    endpoint = deployer._build_endpoint("orchard-staging")
    deployment = deployer._build_deployment("orchard-candidate", endpoint.name, inp)
    assert isinstance(endpoint, entities.ManagedOnlineEndpoint)
    assert isinstance(deployment, entities.ManagedOnlineDeployment)
    assert deployment.model == "azureml:orchard-asset:3"
    assert deployment.code_configuration.scoring_script == "score.py"
    assert deployment.environment_variables["MLOPS_EXPECTED_WEIGHTS_SHA256"] == SHA


def test_named_sdk_model_version_is_preserved_and_latest_blocked(tmp_path, monkeypatch):
    deployer, ops = fake_deployer(monkeypatch, {"blue": 100})
    invalid = deployment_input(tmp_path, azure_model_version="latest")
    assert deployer.deploy(invalid, tmp_path).status == DeploymentStatus.BLOCKED
    assert ops.operations == []
    exact_version = "sha256-" + ("b" * 64)
    valid = deployment_input(tmp_path, azure_model_version=exact_version)
    assert deployer.deploy(valid, tmp_path).success
    manifest = json.loads((tmp_path / "azure_deployment_manifest.json").read_text())
    assert manifest["azure_model_version"] == exact_version
