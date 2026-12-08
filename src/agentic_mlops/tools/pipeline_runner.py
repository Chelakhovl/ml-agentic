"""Submit an Azure ML train/evaluation pipeline with explicit named output ports."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentic_mlops.azure_jobs.azure_job_runtime import (
    AzureJobStopped,
    azure_device,
    copy_outputs,
    digest_args,
    download_output,
    ensure_submission_ready,
    file_input,
    hash_file,
    output_port,
    seed_model,
    staged_dataset,
    verify_receipt_data,
    wait_for_job,
    worker_receipt,
)
from agentic_mlops.contracts.evaluation import (
    EvaluationConfig,
    EvaluationInput,
    EvaluationMode,
    EvaluationOutput,
    EvaluationRecommendation,
)
from agentic_mlops.contracts.training import (
    TrainingArtifact,
    TrainingInput,
    TrainingJobStatus,
    TrainingMode,
    TrainingOutput,
)
from agentic_mlops.tools.evaluation_runner import (
    _EVAL_PLOTS,
    azure_metrics,
    evaluate_metrics_against_policy,
    load_policy,
)

if TYPE_CHECKING:
    from agentic_mlops.contracts.azure_ml import AzureMLConfig


class AzureMLPipelineRunner:
    """Run separate train/eval components; evaluate the same checkpoint Azure trained."""

    def __init__(
        self,
        config: AzureMLConfig,
        client_factory: Any = None,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        self._config = config
        self._should_cancel = should_cancel
        if client_factory is None:
            from agentic_mlops.integrations.azure_ml_client import DefaultAzureMLClientFactory

            client_factory = DefaultAzureMLClientFactory()
        self._factory = client_factory

    def run(
        self,
        training_inp: TrainingInput,
        evaluation_inp: EvaluationInput,
        training_artifacts_dir: Path,
        evaluation_artifacts_dir: Path,
    ) -> tuple[TrainingOutput, EvaluationOutput]:
        training_artifacts_dir.mkdir(parents=True, exist_ok=True)
        evaluation_artifacts_dir.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(tz=UTC).isoformat()
        azure_name = None
        status = "NotSubmitted"
        train = None
        pcfg = self._config.pipeline

        try:
            ensure_submission_ready(pcfg.download_outputs, self._should_cancel)
            for field in ("dataset_path", "data_yaml_path", "dataset_sha256", "data_yaml_sha256"):
                if getattr(training_inp, field) != getattr(evaluation_inp, field):
                    raise ValueError("Azure pipeline train and evaluation must share pinned data.")
            eval_cfg = (
                EvaluationConfig.from_yaml(evaluation_inp.evaluation_config_path)
                if evaluation_inp.evaluation_config_path
                else None
            )
            client = self._factory.create(self._config)
            submitted = client.jobs.create_or_update(
                self._build_pipeline(training_inp, training_inp.training_config, eval_cfg)
            )
            azure_name = submitted.name
            status = "Submitted"
            status = self._wait_for_completion(client, azure_name).status
            if status != "Completed":
                raise ValueError(f"Azure ML pipeline ended with status '{status}'")

            source = download_output(
                client.jobs, azure_name, pcfg.train_output_name, training_artifacts_dir
            )
            weights_hash = hash_file(source / "best.pt")
            receipt = worker_receipt(source, self._config.job.training_device, weights_hash)
            verify_receipt_data(receipt, training_inp)
            files = copy_outputs(
                source,
                training_artifacts_dir,
                ("best.pt", "azure_runtime.json"),
                ("last.pt", "results.csv", "args.yaml", "runtime_data.yaml"),
            )
            kinds = {
                "best.pt": "weights",
                "last.pt": "weights",
                "results.csv": "log",
                "args.yaml": "config",
            }
            weights = str(training_artifacts_dir / "best.pt")
            dataset_input = staged_dataset(self._config.data.asset_uri, training_inp.dataset_path)
            train = TrainingOutput(
                success=True,
                message=f"Azure pipeline {azure_name!r} training complete.",
                mode=TrainingMode.AZURE_PIPELINE,
                job_id=azure_name,
                job_status=TrainingJobStatus.COMPLETED,
                best_weights_path=weights,
                azure_job_name=azure_name,
                azure_job_status=status,
                azure_studio_url=getattr(submitted, "studio_url", None),
                azure_compute_name=self._config.compute_name,
                azure_experiment_name=self._config.experiment_name,
                azure_output_name=pcfg.train_output_name,
                remote_started_at=started_at,
                remote_completed_at=datetime.now(tz=UTC).isoformat(),
                artifacts=[v["path"] for v in files.values()],
                training_artifacts=[
                    TrainingArtifact(name=k, path=v["path"], artifact_type=kinds.get(k, "report"))
                    for k, v in files.items()
                ],
                metadata={
                    "azure_job_name": azure_name,
                    "azure_output_name": pcfg.train_output_name,
                    "dataset_input": dataset_input,
                    **receipt,
                    "files": files,
                    "runtime": receipt,
                },
            )
            source = download_output(
                client.jobs, azure_name, pcfg.eval_output_name, evaluation_artifacts_dir
            )
            metrics = azure_metrics(source / "metrics.json")
            receipt = worker_receipt(source, eval_cfg.device if eval_cfg else "cpu", weights_hash)
            verify_receipt_data(receipt, evaluation_inp)
            files = copy_outputs(
                source,
                evaluation_artifacts_dir,
                ("metrics.json", "azure_runtime.json"),
                _EVAL_PLOTS,
            )
            recommendation, passed, failed = evaluate_metrics_against_policy(
                metrics, load_policy(evaluation_inp)
            )
            evaluation = EvaluationOutput(
                success=recommendation == EvaluationRecommendation.PROMOTE_CANDIDATE,
                message=f"Azure pipeline {azure_name!r}: {recommendation}.",
                metrics=metrics,
                recommendation=recommendation,
                passed_checks=passed,
                failed_checks=failed,
                model_path=weights,
                started_at=started_at,
                completed_at=datetime.now(tz=UTC).isoformat(),
                artifacts=[v["path"] for v in files.values()],
                mode=EvaluationMode.AZURE_PIPELINE_EVAL,
                runner="azure-ml-pipeline",
                metadata={
                    "azure_job_name": azure_name,
                    "azure_output_name": pcfg.eval_output_name,
                    "dataset_input": dataset_input,
                    **receipt,
                    "files": files,
                    "runtime": receipt,
                    "azure_compute_name": self._config.evaluation_compute_name
                    or self._config.compute_name,
                },
            )
        except Exception as exc:
            if isinstance(exc, AzureJobStopped):
                status = exc.status
            completed_at = datetime.now(tz=UTC).isoformat()
            if train is None:
                train = TrainingOutput(
                    success=False,
                    message=str(exc),
                    mode=TrainingMode.AZURE_PIPELINE,
                    job_status=(
                        TrainingJobStatus.CANCELLED
                        if status in {"Canceled", "Cancelled", "CancelRequested"}
                        else TrainingJobStatus.FAILED
                    ),
                    job_id=azure_name,
                    azure_job_name=azure_name,
                    azure_job_status=status,
                    azure_compute_name=self._config.compute_name,
                    azure_experiment_name=self._config.experiment_name,
                    remote_started_at=started_at,
                    remote_completed_at=completed_at,
                    errors=[str(exc)],
                )
            evaluation = EvaluationOutput(
                success=False,
                message=str(exc),
                mode=EvaluationMode.AZURE_PIPELINE_EVAL,
                runner="azure-ml-pipeline",
                model_path=train.best_weights_path,
                started_at=started_at,
                completed_at=completed_at,
                errors=[str(exc)],
                metadata={"azure_job_name": azure_name, "azure_job_status": status},
            )

        self._write_output(train, training_artifacts_dir / "training_output.json")
        self._write_output(evaluation, evaluation_artifacts_dir / "evaluation_output.json")
        return train, evaluation

    @staticmethod
    def _write_output(output, path: Path) -> None:
        output.artifacts.append(str(path))
        path.write_text(json.dumps(output.model_dump(mode="json"), indent=2), encoding="utf-8")

    def _build_pipeline(
        self, inp: TrainingInput, cfg: Any, eval_cfg: EvaluationConfig | None
    ) -> Any:
        from azure.ai.ml import Input, Output, command, dsl
        from azure.ai.ml.constants import AssetTypes
        from azure.ai.ml.entities import Environment

        dataset_path = staged_dataset(self._config.data.asset_uri, inp.dataset_path)
        input_mode = self._config.data.input_mode
        code = str(Path(__file__).parent.parent / "azure_jobs")
        env_cfg = self._config.environment
        env = (
            env_cfg.registered_environment
            if env_cfg.mode.value == "registered"
            else Environment(image=env_cfg.base_image, conda_file=env_cfg.conda_file)
        )
        pcfg = self._config.pipeline
        train_port, eval_port = map(output_port, (pcfg.train_output_name, pcfg.eval_output_name))
        if train_port == eval_port:
            raise ValueError("Azure pipeline training and evaluation output names must differ.")
        train_device = azure_device(self._config.job.training_device)
        eval_device = azure_device(eval_cfg.device if eval_cfg else "cpu")
        split = eval_cfg.mode if eval_cfg else "val"
        if split not in {"val", "test", "train"}:
            raise ValueError(f"Unsupported Azure evaluation split: {split!r}")
        model_arg, seed = seed_model(cfg.model)
        timeout = min(pcfg.timeout_minutes, self._config.job.timeout_minutes) * 60
        common_inputs = {
            "dataset": Input(type=AssetTypes.URI_FOLDER, mode=input_mode),
            "data_yaml": Input(type=AssetTypes.URI_FILE),
        }
        seed_schema = {"seed_weights": Input(type=AssetTypes.URI_FILE)} if seed is not None else {}
        common_args = ' --dataset-path "${{inputs.dataset}}" --data-yaml "${{inputs.data_yaml}}"'
        train_cmd = (
            "python train_yolo.py"
            + common_args
            + f" --model {model_arg} --epochs {cfg.epochs} --imgsz {cfg.imgsz}"
            + f" --batch {cfg.batch} --patience {cfg.patience} --device {train_device}"
            + f" --optimizer {shlex.quote(cfg.optimizer)}"
            + digest_args(inp, weights=cfg.model)
            + ' --output-dir "${{outputs.'
            + train_port
            + '}}"'
        )
        train_component = command(
            name="train_yolo",
            code=code,
            command=train_cmd,
            inputs={**common_inputs, **seed_schema},
            outputs={train_port: Output(type=AssetTypes.URI_FOLDER)},
            environment=env,
            compute=self._config.compute_name,
            timeout=timeout,
            is_deterministic=False,
        )
        imgsz = eval_cfg.imgsz if eval_cfg else 640
        batch = eval_cfg.batch if eval_cfg else 8
        eval_cmd = (
            'python eval_yolo.py --weights "${{inputs.weights}}/best.pt"'
            + common_args
            + f" --imgsz {imgsz} --batch {batch} --device {eval_device} --split {split}"
            + digest_args(inp)
            + ' --output-dir "${{outputs.'
            + eval_port
            + '}}"'
        )
        eval_component = command(
            name="eval_yolo",
            code=code,
            command=eval_cmd,
            inputs={**common_inputs, "weights": Input(type=AssetTypes.URI_FOLDER)},
            outputs={eval_port: Output(type=AssetTypes.URI_FOLDER)},
            environment=env,
            compute=self._config.evaluation_compute_name or self._config.compute_name,
            timeout=timeout,
            is_deterministic=False,
        )

        def nodes(dataset, data_yaml, seed_weights=None):
            args = {"dataset": dataset, "data_yaml": data_yaml}
            if seed_weights is not None:
                args["seed_weights"] = seed_weights
            train_step = train_component(**args)
            train_step.name = "train_step"
            eval_step = eval_component(
                dataset=dataset, data_yaml=data_yaml, weights=train_step.outputs[train_port]
            )
            eval_step.name = "eval_step"
            eval_step.compute = self._config.evaluation_compute_name or self._config.compute_name
            return {
                train_port: train_step.outputs[train_port],
                eval_port: eval_step.outputs[eval_port],
            }

        decorator = dsl.pipeline(
            name="agentic-mlops-train-eval",
            description="YOLO training + evaluation pipeline",
            tags=self._config.job.tags,
        )
        pipeline_inputs = {
            "dataset": Input(type=AssetTypes.URI_FOLDER, path=dataset_path, mode=input_mode),
            "data_yaml": Input(type=AssetTypes.URI_FILE, path=file_input(inp.data_yaml_path)),
        }
        if seed is None:

            def build(dataset, data_yaml):
                return nodes(dataset, data_yaml)
        else:
            pipeline_inputs["seed_weights"] = seed

            def build(dataset, data_yaml, seed_weights):
                return nodes(dataset, data_yaml, seed_weights)

        job = decorator(build)(**pipeline_inputs)
        job.settings.default_compute = self._config.compute_name
        job.settings.continue_on_step_failure = False
        job.settings.force_rerun = True
        job.experiment_name = self._config.experiment_name
        job.display_name = f"agentic-mlops-pipeline-{cfg.name}"
        return job

    def _wait_for_completion(self, ml_client: Any, pipeline_name: str) -> Any:
        return wait_for_job(
            ml_client.jobs,
            pipeline_name,
            seconds=self._config.pipeline.timeout_minutes * 60,
            stream=self._config.pipeline.stream_logs,
            should_cancel=self._should_cancel,
        )
