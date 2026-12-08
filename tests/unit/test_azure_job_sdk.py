"""Azure SDK v2 construction/runtime regressions; no service access or paid compute."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from agentic_mlops.azure_jobs.azure_job_runtime import (
    AzureJobStopped,
    runtime_data_yaml,
    runtime_device,
    staged_dataset,
    verify_actual_device,
    verify_data,
    wait_for_job,
)
from agentic_mlops.contracts.azure_ml import AzureMLConfig
from agentic_mlops.contracts.evaluation import EvaluationConfig, EvaluationInput
from agentic_mlops.contracts.training import TrainingConfig, TrainingInput
from agentic_mlops.integrations.azure_ml_client import FakeAzureMLClientFactory
from agentic_mlops.integrations.dataset_registry import hash_dataset
from agentic_mlops.tools.evaluation_runner import AzureMLEvaluationRunner
from agentic_mlops.tools.pipeline_runner import AzureMLPipelineRunner
from agentic_mlops.tools.training_runner import AzureMLTrainingRunner


def _config(**updates):
    return AzureMLConfig(
        subscription_id="offline-sub",
        resource_group="offline-rg",
        workspace_name="offline-ws",
        compute_name="gpu",
        evaluation_compute_name="cpu",
        environment={"registered_environment": "azureml:yolo-environment:1"},
        job={"training_device": "cuda", "output_name": "custom_result", "timeout_minutes": 4},
        pipeline={
            "train_output_name": "trained",
            "eval_output_name": "scores",
            "timeout_minutes": 3,
        },
        **updates,
    )


def _input(tmp_path: Path):
    weights = tmp_path / "my checkpoint.pt"
    weights.write_bytes(b"synthetic fixture")
    train = TrainingInput(
        dataset_path="azureml:cracks:7",
        data_yaml_path="azureml:config:7",
        training_config=TrainingConfig(model=str(weights)),
        dataset_sha256="1" * 64,
        data_yaml_sha256="2" * 64,
    )
    return train, weights


def test_real_sdk_serializes_explicit_commands_and_pinned_pipeline(tmp_path):
    pytest.importorskip("azure.ai.ml")
    cfg = _config()
    train, weights = _input(tmp_path)
    factory = object()  # Constructors cannot contact Azure with this test double.
    training = AzureMLTrainingRunner(cfg, factory)._build_job(train, train.training_config)
    assert training.compute == "gpu"
    assert training.limits.timeout == 240
    assert training.inputs["seed_weights"].path == str(weights)
    assert str(weights) not in training.command
    assert '--model "${{inputs.seed_weights}}" --epochs' in training.command
    assert "--device cuda" in training.command
    assert "${{outputs.custom_result}}" in training.command
    assert f"--dataset-sha256 {train.dataset_sha256}" in training.command

    evaluation = AzureMLEvaluationRunner(cfg, factory)._build_job(
        EvaluationInput(
            dataset_path=train.dataset_path,
            data_yaml_path=train.data_yaml_path,
            weights_path=str(weights),
        ),
        EvaluationConfig(device="cpu", mode="test"),
    )
    assert evaluation.compute == "cpu"
    assert evaluation.limits.timeout == 240
    assert "--device cpu --split test" in evaluation.command
    assert "${{outputs.custom_result}}" in evaluation.command

    pipeline = AzureMLPipelineRunner(cfg, factory)._build_pipeline(
        train, train.training_config, EvaluationConfig(device="cpu", mode="test")
    )
    artifact = tmp_path / "pipeline.yml"
    pipeline.dump(artifact)
    dumped = yaml.safe_load(artifact.read_text())
    assert set(dumped["outputs"]) == {"trained", "scores"}
    assert dumped["settings"]["force_rerun"]
    assert dumped["jobs"]["train_step"]["limits"]["timeout"] == 180
    assert dumped["jobs"]["eval_step"]["compute"] == "azureml:cpu"
    evaluation_job_inputs = dumped["jobs"]["eval_step"]["inputs"]
    assert evaluation_job_inputs["weights"]["path"] == "${{parent.jobs.train_step.outputs.trained}}"
    assert dumped["inputs"]["seed_weights"]["type"] == "uri_file"
    assert dumped["jobs"]["train_step"]["inputs"]["seed_weights"]["path"] == (
        "${{parent.inputs.seed_weights}}"
    )


def test_blocking_log_stream_and_status_poll_do_not_defeat_timeout():
    settle = threading.Event()
    cancelled = []

    class Jobs:
        def stream(self, name):
            settle.wait(timeout=3)

        def get(self, name):
            settle.wait(timeout=3)
            return SimpleNamespace(status="Completed")

        def begin_cancel(self, name):
            cancelled.append(name)

    try:
        with pytest.raises(AzureJobStopped, match="TimedOut"):
            wait_for_job(Jobs(), "job", stream=True, seconds=0.04)
        assert cancelled == ["job"]
    finally:
        settle.set()


def test_mount_yaml_splits_stay_under_root_and_pin_bytes(tmp_path):
    mounted = tmp_path / "mounted"
    for split in ("train", "val", "test"):
        image = mounted / "images" / split / "sample.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(split.encode())
    source = tmp_path / "source.yaml"
    source.write_text(
        "path: C:\\author-machine\nnames: [crack]\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
    )
    snapshot_hash = hash_dataset(mounted)
    assert (
        verify_data(str(mounted), str(source), snapshot_hash, None)["dataset_sha256"]
        == snapshot_hash
    )
    out = runtime_data_yaml(str(mounted), str(source), tmp_path)
    assert yaml.safe_load(out.read_text())["test"] == str(mounted / "images/test")
    (mounted / "images/test/sample.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="dataset digest"):
        verify_data(str(mounted), str(source), snapshot_hash, None)
    source.write_text("names: [crack]\ntrain: ../../outside\n")
    with pytest.raises(ValueError, match="inside the mount"):
        runtime_data_yaml(str(mounted), str(source), tmp_path)


def test_gpu_request_never_uses_cpu():
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    with patch.dict(sys.modules, {"torch": fake_torch}):
        with pytest.raises(RuntimeError, match="CUDA requested"):
            runtime_device("cuda")
    with pytest.raises(RuntimeError, match="runtime selected"):
        verify_actual_device("cuda", "cpu")
    assert runtime_device("cpu") == "cpu"


def test_completed_job_with_disabled_download_cannot_reuse_old_best(tmp_path):
    cfg = _config()
    cfg.job.download_outputs = False
    cfg.job.stream_logs = False
    train, _ = _input(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "best.pt").write_bytes(b"old training result")
    (artifacts / "training_output.json").write_text('{"success": true}')
    fake = FakeAzureMLClientFactory()
    runner = AzureMLTrainingRunner(cfg, fake)
    with patch.object(runner, "_build_job", return_value=SimpleNamespace()):
        output = runner.run(train, artifacts)
    assert not output.success
    assert output.best_weights_path is None
    assert "download is disabled" in output.message
    assert fake.last_client is None
    assert json.loads((artifacts / "training_output.json").read_text())["success"] is False


@pytest.mark.parametrize(
    "bad", ["azureml:cracks@latest", "azureml:cracks", "azureml:cracks:latest"]
)
def test_latest_and_unversioned_dataset_references_are_rejected(bad):
    with pytest.raises(ValueError, match="explicitly versioned"):
        staged_dataset(None, bad)
    with pytest.raises(ValueError, match="explicitly versioned"):
        staged_dataset(bad, "/local/folder")
    with pytest.raises(ValueError, match="conflicts"):
        staged_dataset("azureml:cracks:1", "azureml:cracks:2")


def test_user_cancellation_is_checked_before_submission(tmp_path):
    cfg = _config()
    train, _ = _input(tmp_path)
    fake = FakeAzureMLClientFactory()
    runner = AzureMLTrainingRunner(cfg, fake, should_cancel=lambda: True)
    result = runner.run(train, tmp_path / "training")
    assert not result.success
    assert fake.last_client is None
    assert result.azure_job_status == "CancelRequested"


def test_worker_entrypoints_emit_verified_receipts(tmp_path, monkeypatch):
    from agentic_mlops.azure_jobs import eval_yolo, train_yolo
    from agentic_mlops.azure_jobs.azure_job_runtime import hash_file

    ds = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (ds / "images" / split).mkdir(parents=True)
    data_yaml = ds / "data.yaml"
    data_yaml.write_text(
        "names: [crack]\ntrain: images/train\nval: images/val\ntest: images/test\n"
    )
    train_output = tmp_path / "train"
    eval_output = tmp_path / "eval"

    class Model:
        def __init__(self, weights):
            self.callbacks = {}
            self.loaded_weights = weights

        def add_callback(self, event, callback):
            self.callbacks[event] = callback

        def train(self, *, device, project, **_kwargs):
            assert device == "cpu"
            save_dir = Path(project) / "artifacts"
            self.trainer = SimpleNamespace(device=device, save_dir=save_dir)
            self.callbacks["on_train_start"](self.trainer)
            (save_dir / "weights").mkdir(parents=True)
            (save_dir / "weights/best.pt").write_bytes(b"trained test checkpoint")

        def val(self, *, device, split, project, **_kwargs):
            assert device == "cpu" and split == "test"
            assert self.loaded_weights == str(train_output / "best.pt")
            save_dir = Path(project) / "scores"
            save_dir.mkdir()
            self.callbacks["on_val_start"](SimpleNamespace(device=device, save_dir=save_dir))
            (save_dir / "BoxPR_curve.png").write_bytes(b"plot placeholder")
            return SimpleNamespace(box=SimpleNamespace(map=0.76, map50=0.9, mp=0.82, mr=0.79))

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model, settings={}))
    common = [
        "--dataset-path",
        str(ds),
        "--data-yaml",
        str(data_yaml),
        "--dataset-sha256",
        hash_dataset(ds),
        "--data-yaml-sha256",
        hash_file(data_yaml),
        "--device",
        "cpu",
    ]
    monkeypatch.setattr(sys, "argv", ["train_yolo.py", *common, "--output-dir", str(train_output)])
    with pytest.raises(SystemExit) as train_result:
        train_yolo.main()
    assert train_result.value.code == 0
    trained = train_output / "best.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_yolo.py",
            *common,
            "--output-dir",
            str(eval_output),
            "--split",
            "test",
            "--weights",
            str(trained),
            "--weights-sha256",
            hash_file(trained),
        ],
    )
    with pytest.raises(SystemExit) as eval_result:
        eval_yolo.main()
    assert eval_result.value.code == 0
    assert (eval_output / "BoxPR_curve.png").is_file()
    assert json.loads((eval_output / "metrics.json").read_text())["map50"] == 0.9
    for root in (train_output, eval_output):
        receipt = json.loads((root / "azure_runtime.json").read_text())
        assert receipt["actual_device"] == "cpu"
        assert receipt["dataset_sha256"] == hash_dataset(ds)
        assert receipt["weights_sha256"] == hash_file(trained)
