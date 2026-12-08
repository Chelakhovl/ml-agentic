"""Opt-in, read-only Azure AppTraces integration against a known deployment.

Install the azure extra and supply the five AGENTIC_TEST_AZURE_* scope values.
No Azure query is attempted when credentials or explicit scope inputs are absent.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentic_mlops.agents.monitoring import MonitoringAgent
from agentic_mlops.contracts.monitoring import MonitoringInput
from agentic_mlops.integrations.appinsights_log_client import ApplicationInsightsLogClient

pytestmark = pytest.mark.azure_integration


@pytest.fixture
def scope() -> dict[str, str]:
    fields = {
        "workspace_id": "LOG_ANALYTICS_WORKSPACE_ID",
        "app_insights_resource_id": "APP_INSIGHTS_RESOURCE_ID",
        "endpoint_name": "ENDPOINT_NAME",
        "deployment_name": "DEPLOYMENT_NAME",
        "model_version": "MODEL_VERSION",
    }
    scope = {key: os.getenv(f"AGENTIC_TEST_AZURE_{name}", "") for key, name in fields.items()}
    if not all(scope.values()):
        pytest.skip("Explicit Azure Monitor integration scope isn't configured.")
    pytest.importorskip("azure.monitor.query")
    return scope


def test_appinsights_log_client_connects(scope: dict[str, str]) -> None:
    records, warnings = ApplicationInsightsLogClient(**scope, window_seconds=3600).fetch_records()
    assert isinstance(records, list)
    assert warnings == []


def test_monitoring_agent_with_appinsights(scope: dict[str, str], tmp_path: Path) -> None:
    args = {key: value for key, value in scope.items() if key != "workspace_id"}
    args["app_insights_workspace_id"] = scope["workspace_id"]
    result = MonitoringAgent(artifacts_dir=tmp_path).run(
        MonitoringInput(source="azure_monitor", **args)
    )
    # Connectivity success with no traffic is not evidence of model health.
    if not result.success:
        assert "No prediction records found" in result.message
    else:
        assert result.total_predictions > 0 and result.deployment_name == scope["deployment_name"]
