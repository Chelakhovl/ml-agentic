"""Guarded Azure ML Managed Online Endpoint rollout. No Azure SDK import until used."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from agentic_mlops.contracts.azure_ml import AzureMLConfig, AzureMLEnvironmentConfig
from agentic_mlops.contracts.deployment import (
    DeploymentBackend,
    DeploymentInput,
    DeploymentOutput,
    DeploymentStatus,
    DeploymentTarget,
)
from agentic_mlops.observability.logging import get_logger

logger = get_logger(__name__)
_MAX_PROBE_JSON = 2_800_000
_SHA = re.compile(r"[0-9a-f]{64}")
_ASSET_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class RolloutBlocked(RuntimeError):
    """A required safety prerequisite has not been verified."""


def _read_object(path: str, limit: int) -> dict:
    with Path(path).open("rb") as source:
        raw = source.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Evidence file exceeds its size limit.")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Evidence file must contain a JSON object.")
    return data


def _traffic(endpoint: Any, attr: str = "traffic") -> dict[str, int]:
    raw = getattr(endpoint, attr, None) or {}
    if not isinstance(raw, Mapping) or any(
        not isinstance(name, str) or not name or type(amount) is not int or not 0 <= amount <= 100
        for name, amount in raw.items()
    ):
        raise RolloutBlocked("Cannot verify the current endpoint traffic map.")
    positive = {name: amount for name, amount in raw.items() if amount}
    if attr == "traffic" and positive and sum(positive.values()) != 100:
        raise RolloutBlocked("Current endpoint traffic does not sum to 100.")
    return positive


def _exact_version(version: int | str | None) -> str:
    if type(version) is int and version > 0:
        return str(version)
    if (
        isinstance(version, str)
        and _ASSET_VERSION.fullmatch(version)
        and version.lower() != "latest"
        and (not version.isdecimal() or int(version) > 0)
    ):
        return version
    raise RolloutBlocked("Azure rollout needs the exact registered model version, not an alias.")


def _candidate_name(name: str, version: str, digest: str) -> str:
    slug = re.sub(r"[^a-z0-9-]", "-", name.lower()).strip("-")
    if not slug or not slug[0].isalpha():
        slug = f"m-{slug}".rstrip("-")
    fingerprint = hashlib.sha256(f"{name}:{version}:{digest}".encode()).hexdigest()[:16]
    return f"{slug[:14].rstrip('-')}-{fingerprint}"


def _probe_evidence(path: str) -> dict:
    probe = _read_object(path, _MAX_PROBE_JSON)
    needed = {"image_base64", "image_sha256", "expected_class_id", "min_confidence"}
    if set(probe) != needed:
        raise ValueError(
            "Golden probe requires exactly the image, image SHA, class ID and threshold."
        )
    encoded = probe["image_base64"]
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("Golden probe image is missing.")
    decoded = base64.b64decode(encoded, validate=True)
    if (
        len(decoded) > 2 * 1024 * 1024
        or hashlib.sha256(decoded).hexdigest() != probe["image_sha256"]
    ):
        raise ValueError("Golden image failed its size or identity check.")
    if type(probe["expected_class_id"]) is not int or probe["expected_class_id"] < 0:
        raise ValueError("Golden expected class must be a non-negative integer.")
    confidence = probe["min_confidence"]
    if (
        type(confidence) not in {float, int}
        or not 0 < confidence <= 1
        or not math.isfinite(confidence)
    ):
        raise ValueError("Golden confidence floor must be greater than 0 and at most 1.")
    # The same decoder used by score.py catches invalid image/Pillow setup before resources.
    from agentic_mlops.azure_jobs.score import _request_image

    _request_image(json.dumps({"image_base64": encoded}))
    return probe


def _production_approval(
    inp: DeploymentInput, endpoint_name: str, config: AzureMLConfig, probe: dict
) -> None:
    if not inp.rollback_plan or not inp.rollback_plan.strip() or not inp.production_approval_path:
        raise RolloutBlocked("Azure production requires a bound approval and rollback plan.")
    value = _read_object(inp.production_approval_path, 16_384)
    fields = {
        "status": "approved",
        "backend": "azure_ml",
        "target": "production",
        "subscription_id": config.subscription_id,
        "resource_group": config.resource_group,
        "workspace": config.workspace_name,
        "endpoint_name": endpoint_name,
        "azure_model_name": inp.azure_model_name,
        "azure_model_version": _exact_version(inp.azure_model_version),
        "weights_sha256": inp.expected_weights_sha256,
        "golden_image_sha256": probe["image_sha256"],
        "golden_expected_class_id": probe["expected_class_id"],
        "golden_min_confidence": probe["min_confidence"],
        "canary_percentage": inp.canary_percentage,
        "rollback_plan": inp.rollback_plan,
    }
    approved_version = _exact_version(value.get("azure_model_version"))
    normalized = {**value, "azure_model_version": approved_version}
    if any(
        normalized.get(key) != required or type(normalized.get(key)) is not type(required)
        for key, required in fields.items()
    ):
        raise RolloutBlocked("Azure production approval does not match the exact rollout.")
    if not isinstance(value.get("approver"), str) or not value["approver"].strip():
        raise RolloutBlocked("Azure production needs a named operator approval.")
    timestamp = value.get("approved_at")
    if not isinstance(timestamp, str):
        raise RolloutBlocked("Azure production approval needs an aware ISO-8601 timestamp.")
    issued = datetime.fromisoformat(timestamp)
    now = datetime.now(UTC)
    if issued.tzinfo is None or not now - timedelta(hours=24) <= issued <= now:
        raise RolloutBlocked("Azure production approval is expired or not yet valid.")


class AzureMLOnlineEndpointDeployer:
    """Probe the pinned, unrouted candidate; then update and verify existing routing."""

    def __init__(self, config: AzureMLConfig, client_factory: Any = None) -> None:
        self._config = config
        if client_factory is None:
            from agentic_mlops.integrations.azure_ml_client import DefaultAzureMLClientFactory

            client_factory = DefaultAzureMLClientFactory()
        self._factory = client_factory

    def deploy(self, inp: DeploymentInput, artifacts_dir: Path) -> DeploymentOutput:
        endpoint_name = inp.endpoint_name or f"{inp.model_name}-{inp.target.value}"
        deploy_name = ""
        updates_started = False
        requested: dict[str, int] = {}
        previous: dict[str, int] = {}
        previous_mirror: dict[str, int] = {}
        phase = "preflight"
        try:
            if inp.backend != DeploymentBackend.AZURE_ML:
                raise RolloutBlocked("Azure rollout requires backend='azure_ml'.")
            if type(inp.canary_percentage) is not int or not 1 <= inp.canary_percentage <= 100:
                raise RolloutBlocked("Azure traffic percentage must be between 1 and 100.")
            if not inp.azure_model_name:
                raise RolloutBlocked("Azure rollout needs its exact registered model name.")
            version = _exact_version(inp.azure_model_version)
            digest = inp.expected_weights_sha256
            if not digest or not _SHA.fullmatch(digest) or not inp.azure_probe_path:
                raise RolloutBlocked(
                    "Azure rollout needs a pinned weights SHA-256 and golden probe."
                )
            probe = _probe_evidence(inp.azure_probe_path)
            if inp.target == DeploymentTarget.PRODUCTION:
                _production_approval(inp, endpoint_name, self._config, probe)
            deploy_name = _candidate_name(inp.azure_model_name, version, digest)
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = artifacts_dir / "azure_deployment_manifest.json"
            if manifest_path.exists():
                raise RolloutBlocked("Use a fresh Azure deployment artifact directory.")
            phase = "read prior endpoint"
            ml_client = self._factory.create(self._config)
            ops = ml_client.online_endpoints
            endpoint = self._get_endpoint(ops, endpoint_name)
            if endpoint is not None:
                previous = _traffic(endpoint)
                previous_mirror = _traffic(endpoint, "mirror_traffic")
            if deploy_name in previous or deploy_name in previous_mirror:
                raise RolloutBlocked(
                    "The candidate is already receiving traffic; refusing overwrite."
                )
            if inp.target == DeploymentTarget.PRODUCTION and not previous:
                raise RolloutBlocked("Azure production needs an incumbent rollback target.")
            if inp.canary_percentage < 100:
                if len(previous) != 1:
                    raise RolloutBlocked("Canary needs exactly one currently routed incumbent.")
                incumbent = next(iter(previous))
                requested = {
                    deploy_name: inp.canary_percentage,
                    incumbent: 100 - inp.canary_percentage,
                }
            else:
                requested = {deploy_name: 100}
            phase = "validate candidate configuration"
            deployment = self._build_deployment(deploy_name, endpoint_name, inp)
            if endpoint is None:
                phase = "create empty staging endpoint"
                endpoint = ops.begin_create_or_update(self._build_endpoint(endpoint_name)).result()
            phase = "create unrouted candidate"
            ml_client.online_deployments.begin_create_or_update(deployment).result()
            phase = "golden invoke before routing"
            latency_ms = self._invoke(ops, endpoint_name, deploy_name, probe, digest)
            phase = "verify unchanged traffic"
            live = ops.get(name=endpoint_name)
            if _traffic(live) != previous or _traffic(live, "mirror_traffic") != previous_mirror:
                raise RolloutBlocked(
                    "Endpoint traffic changed independently; no route update applied."
                )
            phase = "apply and verify routing"
            updates_started = True
            live.traffic = requested.copy()
            ops.begin_create_or_update(live).result()
            live = ops.get(name=endpoint_name)
            if _traffic(live) != requested or _traffic(live, "mirror_traffic") != previous_mirror:
                raise RuntimeError("Azure route readback does not match the verified plan.")
            phase = "golden invoke after routing"
            self._invoke(ops, endpoint_name, deploy_name, probe, digest)
            scoring_uri = getattr(live, "scoring_uri", None)
            phase = "save rollout manifest"
            manifest_path.write_text(
                json.dumps(
                    {
                        "backend": "azure_ml",
                        "target": inp.target.value,
                        "endpoint_name": endpoint_name,
                        "deployment_name": deploy_name,
                        "azure_model_name": inp.azure_model_name,
                        "azure_model_version": version,
                        "weights_sha256": digest,
                        "golden_image_sha256": probe["image_sha256"],
                        "golden_round_trip_ms": latency_ms,
                        "prior_traffic": previous,
                        "prior_mirror_traffic": previous_mirror,
                        "verified_traffic": requested,
                        "scoring_uri": scoring_uri,
                        "deployed_at": datetime.now(UTC).isoformat(),
                    },
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            status = (
                DeploymentStatus.DEPLOYED_TO_PRODUCTION
                if inp.target == DeploymentTarget.PRODUCTION
                else DeploymentStatus.DEPLOYED_TO_STAGING
            )
            return DeploymentOutput(
                success=True,
                message=f"Verified Azure rollout '{endpoint_name}/{deploy_name}'.",
                status=status,
                endpoint_name=endpoint_name,
                scoring_uri=scoring_uri,
                azure_deployment_name=deploy_name,
                artifacts=[str(manifest_path)],
                canary_percentage=requested[deploy_name],
            )
        except Exception as exc:
            if updates_started:
                rollback = self._rollback(ops, endpoint_name, previous, previous_mirror, requested)
            else:
                rollback = "No traffic update attempted."
            # Avoid logging request evidence or SDK exceptions that may embed connection data.
            detail = (
                str(exc)
                if isinstance(exc, RolloutBlocked)
                else f"{type(exc).__name__} during {phase}."
            )
            if phase == "preflight" and isinstance(exc, (OSError, ValueError, binascii.Error)):
                detail = "Azure release evidence is unreadable or invalid."
            blocked = not updates_started and (
                isinstance(exc, RolloutBlocked) or phase == "preflight"
            )
            logger.error("Azure rollout stopped: %s %s", detail, rollback)
            return DeploymentOutput(
                success=False,
                message=f"Azure rollout stopped: {detail} {rollback}",
                endpoint_name=endpoint_name,
                azure_deployment_name=deploy_name or None,
                status=DeploymentStatus.BLOCKED if blocked else DeploymentStatus.FAILED,
                errors=[detail, rollback],
            )

    @staticmethod
    def _get_endpoint(ops: Any, endpoint_name: str) -> Any | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return ops.get(name=endpoint_name)
        except ResourceNotFoundError:
            return None

    @staticmethod
    def _invoke(ops: Any, endpoint: str, deployment: str, probe: dict, digest: str) -> float:
        import time

        request_data = {
            "image_base64": probe["image_base64"],
            "conf": 0.25,
            "image_id": f"release-probe-{probe['image_sha256'][:24]}",
        }
        with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False) as tmp:
            path = Path(tmp.name)
            try:
                json.dump(request_data, tmp)
                tmp.close()
                start = time.monotonic()
                raw = ops.invoke(
                    endpoint_name=endpoint, deployment_name=deployment, request_file=str(path)
                )
                elapsed = (time.monotonic() - start) * 1000
            finally:
                path.unlink(missing_ok=True)
        scored = json.loads(raw)
        if (
            not isinstance(scored, dict)
            or scored.get("error")
            or scored.get("model_sha256") != digest
            or not isinstance(scored.get("detections"), list)
        ):
            raise RolloutBlocked("Golden scoring did not verify the candidate checkpoint identity.")
        for entry in scored["detections"]:
            if not isinstance(entry, dict):
                continue
            cls = entry.get("class_id")
            conf = entry.get("confidence")
            if (
                type(cls) is int
                and cls == probe["expected_class_id"]
                and type(conf) in {int, float}
                and probe["min_confidence"] <= conf <= 1
                and math.isfinite(conf)
            ):
                return elapsed
        raise RolloutBlocked("Golden scoring did not match the expected detection.")

    @staticmethod
    def _rollback(ops: Any, name: str, previous: dict, mirror: dict, requested: dict) -> str:
        try:
            live = ops.get(name=name)
            current = _traffic(live)
            if _traffic(live, "mirror_traffic") != mirror:
                return "Rollback unconfirmed: mirror traffic changed independently; inspect Azure."
            if current == previous:
                return (
                    "Azure currently reports the prior routing; check for an in-flight operation."
                )
            if current != requested:
                return "Rollback unconfirmed: routing changed independently; inspect Azure."
            restored = deepcopy(live)
            restored.traffic = previous.copy()
            ops.begin_create_or_update(restored).result()
            current = ops.get(name=name)
            if _traffic(current) == previous and _traffic(current, "mirror_traffic") == mirror:
                return "Prior Azure routing restored and verified."
        except Exception:
            pass
        return "Rollback unconfirmed: verify or restore traffic manually in Azure."

    def _build_endpoint(self, endpoint_name: str) -> Any:
        from azure.ai.ml.entities import ManagedOnlineEndpoint

        return ManagedOnlineEndpoint(name=endpoint_name, auth_mode=self._config.serving.auth_mode)

    def _build_deployment(
        self, deployment_name: str, endpoint_name: str, inp: DeploymentInput
    ) -> Any:
        from azure.ai.ml.entities import CodeConfiguration, ManagedOnlineDeployment

        code_dir = str(Path(__file__).parent.parent / "azure_jobs")
        serving = self._config.serving
        env = self._build_environment(serving.environment or self._config.environment)
        variables = {
            "AZUREML_ENDPOINT_NAME": endpoint_name,
            "AZUREML_DEPLOYMENT_NAME": deployment_name,
            "AGENTIC_MLOPS_MODEL_VERSION": str(inp.azure_model_version),
            "MLOPS_EXPECTED_WEIGHTS_SHA256": inp.expected_weights_sha256,
            "YOLO_OFFLINE": "true",
            "YOLO_AUTOINSTALL": "false",
        }
        if serving.telemetry_enabled:
            connection = os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING")
            if not connection:
                raise RolloutBlocked(
                    "Set APPLICATIONINSIGHTS_CONNECTION_STRING to enable telemetry."
                )
            variables["APPLICATIONINSIGHTS_CONNECTION_STRING"] = connection
        return ManagedOnlineDeployment(
            name=deployment_name,
            endpoint_name=endpoint_name,
            model=f"azureml:{inp.azure_model_name}:{inp.azure_model_version}",
            environment=env,
            code_configuration=CodeConfiguration(code=code_dir, scoring_script="score.py"),
            instance_type=serving.instance_type,
            instance_count=serving.instance_count,
            environment_variables=variables,
        )

    def _build_environment(self, env_cfg: AzureMLEnvironmentConfig) -> Any:
        from azure.ai.ml.entities import Environment

        if env_cfg.mode.value == "registered":
            return env_cfg.registered_environment
        return Environment(image=env_cfg.base_image, conda_file=env_cfg.conda_file)
