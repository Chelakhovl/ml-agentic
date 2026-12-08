"""Inference log clients for the Monitoring Agent.

Three implementations, following the same injection pattern as
AzureMLTrainingRunner / AzureMLEvaluationRunner:

  LocalFileLogClient          — reads a local JSON-Lines predictions log
                                 (the existing default behaviour)
  ApplicationInsightsLogClient — queries the Log Analytics `AppTraces` table
                                 via azure-monitor-query; requires records
                                 to have been emitted by azure_jobs/score.py
  FakeInferenceLogClient       — in-memory test double

All three return (records: list[dict], warnings: list[str]) where each
record is a dict matching the MonitoringInput log format:
    {"timestamp": ..., "image_id": ..., "latency_ms": ...,
     "error": ..., "detections": [{"class": ..., "confidence": ...}, ...]}
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class InferenceLogError(RuntimeError):
    """The telemetry source could not provide trustworthy results."""


def _kql_string(value: str) -> str:
    """Encode an untrusted value as a double-quoted Kusto string literal."""
    return json.dumps(value, ensure_ascii=False)


# ── Base ───────────────────────────────────────────────────────────────────────


class InferenceLogClient:
    """Base class — all log sources implement this interface."""

    def fetch_records(self) -> tuple[list[dict], list[str]]:
        """Return (records, warnings).

        Each record is a dict with keys:
            timestamp   str | None
            image_id    str
            latency_ms  float | None
            error       bool
            detections  list[dict]  — each {class: str, confidence: float}
        Warnings are non-fatal advisory messages.
        """
        raise NotImplementedError


# ── Local file ────────────────────────────────────────────────────────────────


class LocalFileLogClient(InferenceLogClient):
    """Reads inference records from a local JSON-Lines predictions file.

    Wraps the same loading logic previously inlined in tools/monitor.py so
    ModelMonitor can use it via the common InferenceLogClient interface.
    """

    def __init__(self, log_path: str | Path) -> None:
        self._path = Path(log_path)

    def fetch_records(self) -> tuple[list[dict], list[str]]:
        records: list[dict] = []
        warnings: list[str] = []
        try:
            with self._path.open(encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        warnings.append(f"Skipping malformed JSON on line {lineno}: {exc}")
                        continue
                    if not isinstance(record, dict):
                        warnings.append(f"Skipping non-object record on line {lineno}.")
                        continue
                    records.append(record)
        except OSError as exc:
            warnings.append(f"Cannot read log file: {exc}")
        return records, warnings


# ── Application Insights ──────────────────────────────────────────────────────


class ApplicationInsightsLogClient(InferenceLogClient):
    """Queries the Log Analytics `AppTraces` table for endpoint inference records.

    Records must have been emitted by azure_jobs/score.py (or any scoring script
    that emits an OpenTelemetry log with ``message="inference_record"`` and
    the expected custom properties).

    Auth: DefaultAzureCredential — ``az login`` or service-principal env vars.

    Query the linked Log Analytics workspace by its Workspace ID, not the
    Application Insights Application ID. Scope to a component resource and
    the exact endpoint/deployment/model identity to avoid mixing traffic.
    """

    def __init__(
        self,
        workspace_id: str,
        endpoint_name: str,
        window_seconds: int,
        credential: Any | None = None,
        *,
        app_insights_resource_id: str,
        deployment_name: str,
        model_version: str,
    ) -> None:
        identifiers = (
            workspace_id,
            app_insights_resource_id,
            endpoint_name,
            deployment_name,
            model_version,
        )
        if any(not value.strip() for value in identifiers):
            raise InferenceLogError(
                "Azure monitoring requires workspace, component, endpoint, deployment "
                "and model version."
            )
        if window_seconds <= 0:
            raise InferenceLogError("Azure monitoring window must be positive.")
        try:
            from azure.monitor.query import LogsQueryClient  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "azure-monitor-query is not installed. Run: pip install 'agentic-mlops-yolo[azure]'"
            ) from exc
        try:
            from azure.identity import DefaultAzureCredential  # noqa: PLC0415

            cred = credential or DefaultAzureCredential()
        except ImportError as exc:
            raise RuntimeError(
                "azure-identity is not installed. Run: pip install 'agentic-mlops-yolo[azure]'"
            ) from exc

        self._client = LogsQueryClient(cred)
        self._workspace_id = workspace_id
        self._endpoint_name = endpoint_name
        self._window_seconds = window_seconds
        self._resource_id = app_insights_resource_id
        self._deployment_name = deployment_name
        self._model_version = model_version

    def fetch_records(self) -> tuple[list[dict], list[str]]:
        from azure.monitor.query import LogsQueryStatus  # noqa: PLC0415

        query = f"""
AppTraces
| where TimeGenerated >= ago({self._window_seconds}s) and Message == "inference_record"
| where _ResourceId =~ {_kql_string(self._resource_id)}
| where tostring(Properties.endpoint_name) == {_kql_string(self._endpoint_name)}
| where tostring(Properties.deployment_name) == {_kql_string(self._deployment_name)}
| where tostring(Properties.model_version) == {_kql_string(self._model_version)}
| project log_timestamp = TimeGenerated,
          image_id = tostring(Properties.image_id),
          latency_ms = todouble(Properties.latency_ms),
          is_error = tobool(Properties.error),
          detections_json = tostring(Properties.detections)
| order by log_timestamp asc
"""
        try:
            response = self._client.query_workspace(
                workspace_id=self._workspace_id,
                query=query,
                timespan=timedelta(seconds=self._window_seconds),
            )
        except Exception as exc:
            # Azure exceptions may include request headers or sensitive resource details.
            status = getattr(exc, "status_code", None)
            identifier = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
            raise InferenceLogError(f"Azure Monitor query failed ({identifier}).") from exc

        if response.status != LogsQueryStatus.SUCCESS:
            status = getattr(response.status, "name", None) or str(response.status)
            raise InferenceLogError(
                f"Azure Monitor query returned {status}; incomplete data cannot be evaluated."
            )

        records = [record for table in response.tables for record in _rows_to_records(table)]
        logger.debug("Fetched %d scoped Azure Monitor inference records", len(records))
        return records, []


def _rows_to_records(table: Any) -> list[dict]:
    """Convert the Azure SDK's string-named table columns to prediction records."""
    cols = table.columns
    required = {"log_timestamp", "image_id", "latency_ms", "is_error", "detections_json"}
    if not required.issubset(cols):
        raise InferenceLogError("Azure Monitor response is missing expected inference columns.")

    records: list[dict] = []
    for row in table.rows:
        try:
            row_dict = dict(zip(cols, row, strict=True))
            timestamp = row_dict["log_timestamp"]
            if hasattr(timestamp, "isoformat"):
                timestamp = timestamp.isoformat()
            if (
                not isinstance(timestamp, str)
                or datetime.fromisoformat(timestamp).utcoffset() is None
            ):
                raise ValueError("invalid UTC-aware inference timestamp")
            latency = _safe_float(row_dict["latency_ms"])
            is_error = row_dict["is_error"]
            detections = json.loads(row_dict["detections_json"])
            if (
                not row_dict["image_id"]
                or latency is None
                or latency < 0
                or not isinstance(is_error, bool)
                or not isinstance(detections, list)
            ):
                raise ValueError("missing or invalid telemetry field")
            records.append(
                {
                    "timestamp": timestamp,
                    "image_id": row_dict["image_id"],
                    "latency_ms": latency,
                    "error": is_error,
                    "detections": [_normalise_detection(d) for d in detections],
                }
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise InferenceLogError(
                "Azure Monitor returned malformed inference telemetry; metrics cannot be evaluated."
            ) from exc
    return records


def _normalise_detection(d: dict) -> dict:
    """Map score.py's {class_id, confidence} to the monitor's {class, confidence}."""
    if not isinstance(d, dict):
        raise ValueError("invalid detection")
    class_id = d.get("class")
    if class_id is None:
        class_id = d.get("class_id")
    confidence = _safe_float(d.get("confidence"))
    if class_id is None or confidence is None or not 0 <= confidence <= 1:
        raise ValueError("invalid detection class or confidence")
    return {"class": str(class_id), "confidence": confidence}


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
        return parsed if isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


# ── Fake (test double) ────────────────────────────────────────────────────────


class FakeInferenceLogClient(InferenceLogClient):
    """In-memory test double.  Returns pre-set records and warnings."""

    def __init__(
        self,
        records: list[dict],
        warnings: list[str] | None = None,
    ) -> None:
        self._records = records
        self._warnings = warnings or []

    def fetch_records(self) -> tuple[list[dict], list[str]]:
        return list(self._records), list(self._warnings)
