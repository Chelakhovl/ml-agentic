"""Azure orchestration safeguards exercised without a cloud account."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from agentic_mlops.contracts.azure_ml import AzureMLConfig
from agentic_mlops.contracts.orchestrator import OrchestratorInput, OrchestratorStatus
from agentic_mlops.integrations.workflow_state_store import WorkflowStateStore
from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow, _StepOutcome


def _azure(**overrides):
    return AzureMLConfig(
        subscription_id="s",
        resource_group="r",
        workspace_name="w",
        compute_name="training",
        environment={"registered_environment": "azureml:yolo-env:1"},
        **overrides,
    )


@pytest.mark.parametrize(
    ("step", "flags"),
    [
        ("training", {"training_runner": "azure-ml"}),
        ("training", {"training_runner": "azure-ml-pipeline"}),
        ("evaluation", {"evaluation_runner": "azure-ml"}),
        ("dataset_versioning", {"dataset_registry_backend": "azure_ml"}),
        ("model_registry", {"registry_backend": "azure_ml"}),
        ("deployment", {"deployment_backend": "azure_ml"}),
        ("deployment", {"deployment_backend": "aks"}),
        ("dataset_validation", {"state_backend": "azure_blob"}),
    ],
)
def test_dry_run_refusal_creates_no_azure_client(tmp_path: Path, monkeypatch, step, flags):
    mock = Mock(side_effect=AssertionError("must not initialize Azure"))
    monkeypatch.setattr("agentic_mlops.workflows.orchestrator.AzureBlobStateBackend", mock)
    monkeypatch.setattr("agentic_mlops.workflows.orchestrator.AzureBlobArtifactStore", mock)
    monkeypatch.setattr(AzureMLConfig, "from_yaml", mock)
    result = OrchestratorWorkflow().run(
        OrchestratorInput(
            workflow_id="dry",
            runs_dir=str(tmp_path),
            steps=[step],
            azure_config_path="not-read.yaml",
            **flags,
        )
    )
    assert not result.success
    assert "Dry run cannot use Azure services" in result.message
    mock.assert_not_called()
    assert not (tmp_path / "dry").exists()


def test_failed_lock_does_not_overwrite_owner_state_or_audit(tmp_path):
    store = WorkflowStateStore(tmp_path, "workflow")
    with store.acquire_lock():
        expected = {"workflow_id": "workflow", "completed_steps": ["dataset_validation"]}
        store.save_state(expected)
        store.append_audit({"event": "owner"})
        before = store.audit_log_path.read_bytes()
        result = OrchestratorWorkflow().run(
            OrchestratorInput(
                workflow_id="workflow",
                runs_dir=str(tmp_path),
                steps=["training"],
                lock_timeout_seconds=0,
            )
        )
        assert result.status == OrchestratorStatus.FAILED
        assert store.load_state()["completed_steps"] == expected["completed_steps"]
        assert store.audit_log_path.read_bytes() == before


def test_dataset_version_is_used_and_mutation_is_rejected(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    labels = root / "labels.txt"
    labels.write_text("initial")
    dataset_yaml = root / "data.yaml"
    dataset_yaml.write_text("train: images/train")
    flow = OrchestratorWorkflow()
    paths = (str(root), str(dataset_yaml))
    digest = flow._azure_digest_inputs(*paths)
    outputs = {
        "dataset_validation": {"status": "passed", **digest},
        "dataset_versioning": {
            "azure_data_asset_uri": "azureml:dataset:7",
            "dataset_sha256": digest["dataset_sha256"],
        },
    }
    config, evidence = flow._azure_dataset_config(_azure(), outputs, *paths)
    assert config.data.asset_uri == "azureml:dataset:7"
    assert evidence == digest
    with pytest.raises(ValueError, match="conflicts"):
        flow._azure_dataset_config(_azure(data={"asset_uri": "azureml:dataset:8"}), outputs, *paths)
    labels.write_text("changed")
    with pytest.raises(ValueError, match="revalidate"):
        flow._azure_dataset_config(_azure(), outputs, *paths)


def test_failed_required_blob_sync_blocks_the_next_step(tmp_path, monkeypatch):
    class FailingMirror:
        required = True

        def upload_directory(self, *_args):
            raise OSError("Blob denied")

    flow = OrchestratorWorkflow(artifact_store=FailingMirror())

    def run_step(step, _inp, output_root, *_args):
        d = output_root / step
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.json").write_text("{}")
        return _StepOutcome(True, "COMPLETED")

    dispatch = Mock(side_effect=run_step)
    monkeypatch.setattr(flow, "_dispatch", dispatch)
    inp = OrchestratorInput(
        workflow_id="blob",
        runs_dir=str(tmp_path),
        steps=["dataset_validation", "training"],
        dry_run=False,
    )
    result = flow.run(inp)
    assert result.status == OrchestratorStatus.FAILED
    assert "Required Azure artifact sync failed" in result.errors[0]
    assert dispatch.call_count == 1
    assert WorkflowStateStore(tmp_path, "blob").load_state()["completed_steps"] == []
