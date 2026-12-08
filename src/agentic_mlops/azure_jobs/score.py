"""Azure ML Managed Online Endpoint scoring script — runs inside the serving container.

Loaded by the Azure ML inference server, which calls init() once at container
startup and run(raw_data) once per scoring request. Deployed by
AzureMLOnlineEndpointDeployer via CodeConfiguration(code=<this directory>,
scoring_script="score.py"). Self-contained: no `agentic_mlops` package import,
since only azure_jobs/ is uploaded as the deployment's code snapshot (same
constraint as train_yolo.py / eval_yolo.py).

Request body: {"image_base64": "<base64 JPEG/PNG>", "image_id": "optional", "conf": 0.25}.
Response includes normalized detections and the SHA-256 of the loaded model.
Only bounded image bytes are accepted; the endpoint never accepts filesystem paths.

App Insights telemetry (opt-in azure-monitor-opentelemetry dependency):
  Enabled when APPLICATIONINSIGHTS_CONNECTION_STRING env var is set.
  Emits one "inference_record" trace per request with custom properties:
    endpoint_name, image_id, latency_ms, error, detections (JSON string).
  These traces are queryable by ApplicationInsightsLogClient / MonitoringAgent.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import logging
import math
import os
import time
from pathlib import Path

_MAX_IMAGE_BYTES = 2 * 1024 * 1024
_MAX_IMAGE_PIXELS = 12_000_000

model = None
_endpoint_name: str = "unknown"
_deployment_name: str = "unknown"
_model_version: str = "unknown"
_model_sha256: str = ""
_ai_logger: logging.Logger | None = None

_WEIGHT_EXTS = (".pt",)


def _find_weights(model_dir: str) -> str:
    root = Path(model_dir)
    if not root.exists():
        raise FileNotFoundError(f"AZUREML_MODEL_DIR not found: {model_dir}")
    candidates = [p for p in root.rglob("*") if p.suffix in _WEIGHT_EXTS]
    if not candidates:
        raise FileNotFoundError(f"No .pt weights found under {model_dir}")
    # Prefer a file literally named best.pt if present (matches training/registry convention).
    best = next((p for p in candidates if p.name == "best.pt"), None)
    return str(best or candidates[0])


def _setup_ai_telemetry() -> None:
    """Send named logs as AppTraces, not custom events."""
    global _ai_logger
    connection = os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if not connection or _ai_logger is not None:
        return
    try:
        from azure.monitor.opentelemetry import configure_azure_monitor
    except ImportError as exc:
        raise RuntimeError("Azure telemetry needs azure-monitor-opentelemetry in serving.") from exc

    name = "agentic_mlops.score"
    configure_azure_monitor(
        connection_string=connection,
        logger_name=name,
        instrumentation_options={
            integration: {"enabled": False}
            for integration in (
                "azure_sdk",
                "django",
                "fastapi",
                "flask",
                "psycopg2",
                "requests",
                "urllib",
                "urllib3",
            )
        },
    )
    _ai_logger = logging.getLogger(name)
    _ai_logger.setLevel(logging.INFO)


def _emit_inference_record(
    image_id: str,
    latency_ms: float,
    is_error: bool,
    detections: list[dict],
    endpoint_name: str,
) -> None:
    """Emit one structured trace to App Insights. Never raises — telemetry is best-effort."""
    if _ai_logger is None:
        return
    try:
        _ai_logger.info(
            "inference_record",
            extra={
                "endpoint_name": endpoint_name,
                "deployment_name": _deployment_name,
                "model_version": _model_version,
                "image_id": image_id,
                "latency_ms": latency_ms,
                "error": is_error,
                "detections": json.dumps(detections),
            },
        )
    except Exception:  # noqa: BLE001
        pass


def init() -> None:
    """Called once when the container starts; verify pinned bytes before loading."""
    global model, _endpoint_name, _deployment_name, _model_version, _model_sha256
    from ultralytics import YOLO  # noqa: PLC0415

    model = None
    _model_sha256 = ""
    weights = Path(_find_weights(os.getenv("AZUREML_MODEL_DIR", ".")))
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = os.getenv("MLOPS_EXPECTED_WEIGHTS_SHA256")
    if expected and digest != expected:
        raise ValueError("The served checkpoint does not match its configured SHA-256.")
    model = YOLO(str(weights))
    _model_sha256 = digest
    _endpoint_name = os.getenv("AZUREML_ENDPOINT_NAME", "unknown")
    _deployment_name = os.getenv("AZUREML_DEPLOYMENT_NAME", "unknown")
    _model_version = os.getenv("AGENTIC_MLOPS_MODEL_VERSION", "unknown")
    _setup_ai_telemetry()


def _request_image(raw_data: str):
    from PIL import Image, UnidentifiedImageError

    max_encoded = 4 * ((_MAX_IMAGE_BYTES + 2) // 3)
    if not isinstance(raw_data, str | bytes) or len(raw_data) > max_encoded + 2048:
        raise ValueError("Invalid request size.")
    payload = json.loads(raw_data)
    if not isinstance(payload, dict) or set(payload) - {"image_base64", "image_id", "conf"}:
        raise ValueError("Expected a JSON image object.")
    encoded = payload.get("image_base64")
    if not isinstance(encoded, str) or not encoded or len(encoded) > max_encoded:
        raise ValueError("Invalid image size.")
    data = base64.b64decode(encoded, validate=True)
    if len(data) > _MAX_IMAGE_BYTES:
        raise ValueError("Invalid image size.")
    conf = payload.get("conf", 0.25)
    if type(conf) not in {float, int} or not 0 <= conf <= 1 or not math.isfinite(conf):
        raise ValueError("Confidence must be between 0 and 1.")
    image_id = payload.get("image_id") or hashlib.sha256(data).hexdigest()[:24]
    if not isinstance(image_id, str) or len(image_id) > 128:
        raise ValueError("Invalid image id.")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > _MAX_IMAGE_PIXELS:
                raise ValueError("Decoded image exceeds the pixel limit.")
            return image.convert("RGB"), image_id, conf
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a valid JPEG or PNG.") from exc


def _error_response(message: str, status: int):
    try:
        from azureml_inference_server_http.api.aml_response import AMLResponse
    except ImportError:
        # The offline rehearsal does not require the Azure inference runtime.
        return {"error": message}
    return AMLResponse({"error": message}, status, json_str=True)


def run(raw_data: str):
    """Score caller-provided image bytes; Azure gets non-2xx responses for errors."""
    t0 = time.perf_counter()
    image_id = "unknown"

    def failed(message: str, status: int):
        latency_ms = (time.perf_counter() - t0) * 1000
        _emit_inference_record(image_id, latency_ms, True, [], _endpoint_name)
        return _error_response(message, status)

    if model is None:
        return failed("model not initialized", 503)
    try:
        image, image_id, conf = _request_image(raw_data)
    except (ValueError, TypeError, binascii.Error, RecursionError):
        return failed("invalid image request", 400)

    try:
        results = model.predict(source=image, conf=conf, verbose=False)
        detections = _extract_detections(results[0])
        response = {"detections": detections, "model_sha256": _model_sha256}
        # The Azure inference server serializes Python objects, not JSON text.
        # Validate finite values without serializing twice in its HTTP wrapper.
        json.dumps(response, allow_nan=False)
        latency_ms = (time.perf_counter() - t0) * 1000
        _emit_inference_record(image_id, latency_ms, False, detections, _endpoint_name)
        return response
    except Exception:  # noqa: BLE001
        logging.exception("Azure scoring failed")
        return failed("prediction failed", 500)


def _extract_detections(result: object) -> list[dict]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xywhn = boxes.xywhn
    cls = boxes.cls
    conf = boxes.conf
    detections = []
    for i in range(len(boxes)):
        xc, yc, w, h = (float(v) for v in xywhn[i])
        detections.append(
            {
                "class_id": int(cls[i]),
                "confidence": float(conf[i]),
                "xc": xc,
                "yc": yc,
                "w": w,
                "h": h,
            }
        )
    return detections
