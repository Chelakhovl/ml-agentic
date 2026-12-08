"""Orchestrator — routes between all standalone agents through the full pipeline.

Per agentic_mlops_workflow_docs/agents/00_orchestrator_agent.md: "не выполняет
ML-логику сам, а управляет состояниями, вызывает нужных агентов, проверяет
policies и создает human approval gates." Concretely, this class:

  - runs an ordered, configurable subset of PIPELINE_STEPS (contracts/orchestrator.py)
  - persists state.json + audit_log.jsonl per workflow_id via WorkflowStateStore
  - checks that state transitions are legal (the spec's "Policy Engine", scoped
    to "is this transition allowed" rather than a general rule DSL)
  - stops (without raising) at the two genuinely blocking human gates that
    aren't already handled inside an individual agent: H4 Training Approval
    and H5 Model Approval. H6 Production Release Approval is already
    enforced inside DeploymentAgent itself; the Orchestrator just surfaces a
    `blocked` step result for it.
  - propagates a rejection at either gate forward as a cascade of graceful
    `SKIPPED` steps (training/evaluation/model_decision/approval/
    model_registry/deployment, as applicable) rather than a failure — a
    human saying "no" is a valid business outcome, not a system error.
  - supports --resume: a workflow_id with a saved state.json skips steps
    already recorded as completed and picks up where it left off
  - optionally tracks the whole run as one parent MLflow run (mlflow_client=
    + mlflow_config=, same pattern as MVPWorkflow): every agent invoked logs
    under it (each agent already supports mlflow_client=/mlflow_run_id=
    injection — nothing new needed there), the run_id is persisted in
    state.json so a --resume after a pause/failure logs into the SAME run
    rather than starting a new one, and the run ends only on a terminal
    status (COMPLETED/FAILED/BLOCKED) — a PENDING_APPROVAL pause leaves it
    open. Disabled by default; enable via --mlflow-config/--enable-mlflow.
  - optionally sends Teams/Slack webhook notifications (notification_client=
    + OrchestratorInput.notifications: NotificationConfig) on key pipeline
    events (step_failed, workflow_completed, workflow_failed, etc.). Same
    injection pattern as mlflow_client. Disabled by default (NoOpNotificationClient).

Deliberately NOT a BaseAgent subclass, matching MVPWorkflow's own placement in
workflows/ rather than agents/ — this chains other agents, it doesn't wrap one
tool.

Human-in-the-loop gate mapping (spec's H1-H6):
    H1 Data Source Approval      -> DataIntakeAgent's `needs_human_source_approval`
                                     status (soft — surfaced, does not block)
    H2 Dataset Cleanup Approval  -> DatasetValidationAgent `failed` status (hard stop)
    H3 Label Review              -> LabelQAAgent `review_required` (standalone,
                                     not part of this forward chain — see module docstring)
    H4 Training Approval         -> TrainingApprovalAgent (`training_approval` step, real,
                                     blocking gate — reads dataset_quality_report.json,
                                     sits between dataset_versioning and training)
    H5 Model Approval            -> HumanApprovalAgent (real, blocking gate)
    H6 Production Release        -> DeploymentAgent's production gate (real, blocking gate)
"""

from __future__ import annotations

import os
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_mlops.agents.data_intake import DataIntakeAgent
from agentic_mlops.agents.dataset_structuring import DatasetStructuringAgent
from agentic_mlops.agents.dataset_validation import DatasetValidationAgent
from agentic_mlops.agents.dataset_versioning import DatasetVersioningAgent
from agentic_mlops.agents.deployment import DeploymentAgent
from agentic_mlops.agents.evaluation import EvaluationAgent
from agentic_mlops.agents.human_approval import HumanApprovalAgent
from agentic_mlops.agents.model_decision import ModelDecisionAgent
from agentic_mlops.agents.model_registry import ModelRegistryAgent
from agentic_mlops.agents.training import TrainingAgent
from agentic_mlops.agents.training_approval import TrainingApprovalAgent
from agentic_mlops.contracts.approvals import ApprovalAction, ApprovalInput
from agentic_mlops.contracts.azure_ml import AzureMLConfig
from agentic_mlops.contracts.data_intake import DataIntakeInput
from agentic_mlops.contracts.dataset_structuring import DatasetStructuringInput
from agentic_mlops.contracts.dataset_versioning import (
    DatasetRegistryBackend,
    DatasetVersioningInput,
)
from agentic_mlops.contracts.datasets import DatasetValidationInput
from agentic_mlops.contracts.deployment import DeploymentBackend, DeploymentInput
from agentic_mlops.contracts.evaluation import EvaluationConfig, EvaluationInput, EvaluationMode
from agentic_mlops.contracts.mlflow_config import MLflowConfig
from agentic_mlops.contracts.model_decision import ModelDecision, ModelDecisionInput
from agentic_mlops.contracts.model_registry import ModelRegistrationInput, RegistryBackend
from agentic_mlops.contracts.orchestrator import (
    DEFAULT_STEPS,
    PIPELINE_STEPS,
    OrchestratorInput,
    OrchestratorOutput,
    OrchestratorStatus,
    OrchestratorStepResult,
)
from agentic_mlops.contracts.training import (
    TrainingConfig,
    TrainingInput,
    TrainingMode,
    training_mode_to_runner,
)
from agentic_mlops.contracts.training_approval import (
    TrainingApprovalAction,
    TrainingApprovalInput,
)
from agentic_mlops.integrations.artifact_store import (
    ArtifactStore,
    AzureBlobArtifactStore,
    NoOpArtifactStore,
)
from agentic_mlops.integrations.azure_ml_client import build_azure_credential
from agentic_mlops.integrations.azure_ml_online_endpoint import AzureMLOnlineEndpointDeployer
from agentic_mlops.integrations.dataset_registry import AzureMLDatasetRegistryClient, hash_dataset
from agentic_mlops.integrations.mlflow_client import MLflowTrackingClientBase
from agentic_mlops.integrations.model_registry import (
    AzureMLModelRegistryClient,
    ModelRegistryClientBase,
)
from agentic_mlops.integrations.notification_client import NotificationClientBase
from agentic_mlops.integrations.workflow_state_store import (
    AzureBlobStateBackend,
    CorruptedStateError,
    SchemaVersionError,
    StateBackend,
    StateBackendError,
    WorkflowStateStore,
)
from agentic_mlops.observability.logging import get_logger
from agentic_mlops.observability.tracing import BaseTracer, NoOpTracer
from agentic_mlops.tools.baseline_comparator import BaselineComparator
from agentic_mlops.tools.baseline_resolver import BaselineResolver
from agentic_mlops.tools.browser_operating_point import measure_holdout
from agentic_mlops.tools.browser_training_snapshot import verify_snapshot
from agentic_mlops.tools.cost_tracker import CostTracker, record_tracked_job
from agentic_mlops.tools.deployer import ModelDeployer
from agentic_mlops.tools.evaluation_runner import AzureMLEvaluationRunner
from agentic_mlops.tools.operating_point import assess_operating_point
from agentic_mlops.tools.pipeline_runner import AzureMLPipelineRunner
from agentic_mlops.tools.report_writer import ReportWriter
from agentic_mlops.tools.risk_scorer import ModelRiskScorer
from agentic_mlops.tools.training_runner import AzureMLTrainingRunner
from agentic_mlops.workflows.release import (
    build_release_candidate,
    decision_matches_policy,
    evidence_digest,
    evidence_matches,
    evidence_record,
    frozen_inputs,
)

# Steps that can pause the workflow (pending_approval=True) instead of failing,
# and the fine-grained current_state label / pending_approval_id prefix each uses.
_PENDING_LABELS: dict[str, str] = {
    "training_approval": "TRAINING_APPROVAL_REQUIRED",
    "approval": "MODEL_APPROVAL_REQUIRED",
}
_PENDING_ID_PREFIX: dict[str, str] = {
    "training_approval": "appr_train",
    "approval": "appr",
}


@dataclass
class _StepOutcome:
    success: bool
    status_label: str
    errors: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    key_outputs: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False
    pending_approval: bool = False
    # Overrides the coarse OrchestratorStatus mapping on failure, e.g. "blocked"
    # for a gate-blocked step (dataset_versioning / deployment) vs the default "failed".
    coarse: str | None = None


def _skip(reason: str) -> _StepOutcome:
    """A step that didn't run because an upstream gate rejected/skipped —
    a graceful, cascading no-op, not a failure."""
    return _StepOutcome(
        success=True,
        status_label="SKIPPED",
        skipped=True,
        key_outputs={"skipped": True, "skip_reason": reason},
    )


class OrchestratorWorkflow:
    """Chains a configurable subset of PIPELINE_STEPS with state + audit persistence."""

    def __init__(
        self,
        *,
        mlflow_client: MLflowTrackingClientBase | None = None,
        mlflow_config: MLflowConfig | None = None,
        artifact_store: ArtifactStore | None = None,
        notification_client: NotificationClientBase | None = None,
        github_actions_client: Any | None = None,
        cost_tracker: CostTracker | None = None,
        baseline_comparator: BaselineComparator | None = None,
        risk_scorer: ModelRiskScorer | None = None,
        tracer: BaseTracer | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self._report_writer = ReportWriter()
        self._mlflow = mlflow_client
        self._mlflow_config = mlflow_config
        self._artifact_store = artifact_store
        self._notification_client = notification_client
        self._github_actions_client = github_actions_client
        self._cost_tracker = cost_tracker
        self._baseline_comparator = baseline_comparator
        self._risk_scorer = risk_scorer
        self._should_cancel = should_cancel
        self._tracer: BaseTracer = tracer if tracer is not None else NoOpTracer()
        # Set fresh at the top of every run() call; read by _mlflow_kwargs()
        # so every _step_* method can inject tracking without threading an
        # extra parameter through all 11 of them.
        self._current_mlflow_run_id: str | None = None
        # Resolved at the top of run() from injected client or inp.notifications.
        self._notifier: NotificationClientBase | None = None
        # Resolved at the top of run() from injected client or inp.github_actions.
        self._gh_client: Any | None = None

    def _mlflow_kwargs(self) -> dict[str, Any]:
        if not self._current_mlflow_run_id:
            return {}
        return {"mlflow_client": self._mlflow, "mlflow_run_id": self._current_mlflow_run_id}

    def _wire_tracer(self, agent: Any) -> Any:
        """Inject the workflow-level tracer into any BaseAgent after construction."""
        agent._tracer = self._tracer
        return agent

    def _notify(self, event_name: str, payload: dict) -> None:
        if self._notifier is None:
            return
        try:
            self._notifier.send(event_name, payload)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Notification send failed: %s", exc)

    def _run_auxiliary_parallel(self, tasks: list[Callable[[], None]]) -> None:
        """Run best-effort side-effect tasks concurrently (blob uploads, notifications).

        All tasks are independent I/O operations with no shared state mutations.
        Each swallows its own exceptions so one slow/failing upload never blocks
        the pipeline. The executor waits for all tasks to finish before returning,
        so callers can treat this as a synchronous barrier while still gaining
        the parallelism benefit.
        """
        if not tasks:
            return
        with ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as ex:
            futures = [ex.submit(t) for t in tasks]
        for fut in futures:
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("Auxiliary task failed (non-fatal)", extra={"error": str(exc)})

    def _record_step_cost(self, step: str, outcome: _StepOutcome) -> None:
        if self._cost_tracker is None or step not in {"training", "evaluation"}:
            return
        record_tracked_job(self._cost_tracker, step, outcome.key_outputs)

    def _run_baseline_comparison_if_configured(
        self,
        inp: OrchestratorInput,
        output_root: Path,
        step_outputs: dict,
        all_artifacts: list[str],
    ) -> None:
        """After a successful evaluation step, compare against baseline if configured.

        Priority:
        1. ``inp.baseline_report_path`` — explicit path, always takes precedence.
        2. ``inp.auto_baseline=True`` — auto-resolve the best registered model from
           ``inp.registry_dir``, write a synthetic eval report, and use that.
        3. Neither set — skip comparison.
        """
        baseline_path: str | None = inp.baseline_report_path

        if not baseline_path and inp.auto_baseline:
            resolver = BaselineResolver()
            resolved = resolver.resolve(
                inp.registry_dir,
                exclude_model_name=inp.model_name or None,
            )
            if resolved is not None:
                synthetic_path = resolver.write_synthetic_report(
                    resolved,
                    output_dir=output_root / "evaluation",
                )
                baseline_path = str(synthetic_path)
                self.logger.info(
                    "Auto-resolved baseline from registry",
                    extra={
                        "baseline_model": resolved.model_name,
                        "baseline_version": resolved.version,
                        "baseline_map50": resolved.map50,
                    },
                )
            else:
                self.logger.info(
                    "auto_baseline=True but no registered model found; skipping comparison"
                )

        if not baseline_path:
            return

        comparator = self._baseline_comparator or BaselineComparator()
        eval_report_path = (step_outputs.get("evaluation") or {}).get("report_path")
        if not eval_report_path:
            self.logger.warning(
                "baseline configured but no evaluation report_path found; skipping comparison"
            )
            return
        step_outputs["evaluation"]["baseline_report_path"] = baseline_path
        try:
            result = comparator.compare(
                eval_report_path=eval_report_path,
                baseline_path=baseline_path,
                output_dir=output_root / "evaluation",
            )
            comparison_path = str(output_root / "evaluation" / "baseline_comparison.json")
            all_artifacts.append(comparison_path)
            eval_out = step_outputs.get("evaluation") or {}
            eval_out["baseline_comparison_path"] = comparison_path
            eval_out["baseline_improved"] = result.improved
            eval_out["baseline_delta_map50"] = result.delta_map50
            step_outputs["evaluation"] = eval_out
            self.logger.info(
                "Baseline comparison complete",
                extra={
                    "delta_map50": result.delta_map50,
                    "improved": result.improved,
                },
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Baseline comparison failed (non-fatal)", extra={"error": str(exc)})

    def _run_risk_scoring_if_configured(
        self,
        output_root: Path,
        step_outputs: dict,
        all_artifacts: list[str],
    ) -> None:
        """After a successful model_registry step, compute a risk report."""
        scorer = self._risk_scorer or ModelRiskScorer()
        eval_out = step_outputs.get("evaluation") or {}
        eval_report_path = eval_out.get("report_path")
        if not eval_report_path:
            self.logger.warning(
                "risk_scorer: no evaluation report_path in step_outputs; skipping risk scoring"
            )
            return
        baseline_comparison_path = eval_out.get("baseline_comparison_path")
        try:
            scorer.score(
                eval_report_path=eval_report_path,
                baseline_comparison_path=baseline_comparison_path,
                output_dir=output_root / "model_registry",
            )
            risk_path = str(output_root / "model_registry" / "risk_report.json")
            all_artifacts.append(risk_path)
            reg_out = step_outputs.get("model_registry") or {}
            reg_out["risk_report_path"] = risk_path
            step_outputs["model_registry"] = reg_out
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Risk scoring failed (non-fatal)", extra={"error": str(exc)})

    def _resolve_mlflow_run(self, state: dict) -> str | None:
        existing = state.get("mlflow_run_id")
        if existing:
            return existing
        if not (self._mlflow and self._mlflow_config and self._mlflow_config.enabled):
            return None
        run_name = f"{self._mlflow_config.run_name_prefix}-{state['workflow_id']}"
        run_id = self._mlflow.start_run(self._mlflow_config.experiment_name, run_name)
        self._mlflow.log_tags(
            run_id,
            {
                "workflow_name": "orchestrator",
                "workflow_id": state["workflow_id"],
                "steps": ",".join(state.get("steps", [])),
            },
        )
        state["mlflow_run_id"] = run_id
        return run_id

    # -- state-backend factory -------------------------------------------

    @staticmethod
    def _build_state_backend(
        inp: OrchestratorInput, config: AzureMLConfig | None = None
    ) -> StateBackend | None:
        if inp.state_backend == "azure_blob":
            if config is None or not inp.state_blob_container:
                raise ValueError("Azure state needs azure_config_path and state_blob_container.")
            if config.storage.account_url:
                return AzureBlobStateBackend(
                    container_name=inp.state_blob_container,
                    account_url=config.storage.account_url,
                    credential=build_azure_credential(config),
                )
            conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
            if not conn_str:
                raise ValueError(
                    "Azure state needs storage.account_url with Entra authentication, or "
                    "AZURE_STORAGE_CONNECTION_STRING."
                )
            return AzureBlobStateBackend(conn_str, inp.state_blob_container)
        if inp.state_backend not in ("local", ""):
            raise ValueError(f"Unknown state_backend '{inp.state_backend}'.")
        return None

    @staticmethod
    def _dry_run_cloud_options(inp: OrchestratorInput, steps: list[str]) -> list[str]:
        checks = (
            (inp.state_backend == "azure_blob", "state_backend"),
            (
                "dataset_versioning" in steps
                and inp.dataset_registry_backend == DatasetRegistryBackend.AZURE_ML,
                "dataset_registry_backend",
            ),
            (
                "training" in steps and inp.training_runner in ("azure-ml", "azure-ml-pipeline"),
                "training_runner",
            ),
            ("evaluation" in steps and inp.evaluation_runner == "azure-ml", "evaluation_runner"),
            (
                "model_registry" in steps and inp.registry_backend == RegistryBackend.AZURE_ML,
                "registry_backend",
            ),
            (
                "deployment" in steps
                and inp.deployment_backend in (DeploymentBackend.AZURE_ML, DeploymentBackend.AKS),
                "deployment_backend",
            ),
        )
        return [name for enabled, name in checks if enabled]

    # -- main entry point ------------------------------------------------

    def run(self, inp: OrchestratorInput) -> OrchestratorOutput:
        try:
            steps = self._resolve_steps(inp.steps)
            if inp.dry_run and (cloud_options := self._dry_run_cloud_options(inp, steps)):
                raise ValueError(
                    "Dry run cannot use Azure services. Use local alternatives for: "
                    + ", ".join(cloud_options)
                )
            config = (
                AzureMLConfig.from_yaml(inp.azure_config_path)
                if inp.azure_config_path and not inp.dry_run
                else None
            )
            store = WorkflowStateStore(
                Path(inp.runs_dir),
                inp.workflow_id,
                lock_timeout_seconds=inp.lock_timeout_seconds,
                backend=self._build_state_backend(inp, config),
            )
            output_root = (
                Path(inp.output_dir) if inp.output_dir else store.workflow_dir / "artifacts"
            )
            with store.acquire_lock(inp.lock_timeout_seconds):
                return self._run_locked(store, inp, steps, output_root, config)
        except (
            ValueError,
            ImportError,
            OSError,
            StateBackendError,
            CorruptedStateError,
            SchemaVersionError,
        ) as exc:
            # Refusal, unreadable state, or a lost lock never overwrites durable records.
            return self._refused(inp, str(exc))

    def _run_locked(
        self,
        store: WorkflowStateStore,
        inp: OrchestratorInput,
        steps: list[str],
        output_root: Path,
        azure_config: AzureMLConfig | None,
    ) -> OrchestratorOutput:
        if inp.browser_snapshot is not None:
            try:
                verify_snapshot(inp.browser_snapshot)
            except (OSError, ValueError) as exc:
                return self._immediate_fail(store, inp, f"Cannot use frozen browser inputs: {exc}")
        existing_state = store.load_state()
        effective_resume = inp.resume or bool(inp.resume_from_step)

        # resume_from_step requires an existing state to rewind into.
        # Plain resume=True with no state is allowed (starts fresh — idempotent).
        if inp.resume_from_step and existing_state is None:
            return self._immediate_fail(
                store,
                inp,
                f"--resume-from-step requires an existing state file for workflow_id "
                f"'{inp.workflow_id}' ({store.state_path}). Run the workflow first.",
            )
        if existing_state is not None and not effective_resume:
            return self._immediate_fail(
                store,
                inp,
                f"A state file already exists for workflow_id '{inp.workflow_id}' "
                f"({store.state_path}). Pass resume=True to continue it, or use a "
                "different workflow_id.",
            )

        if existing_state is not None and effective_resume:
            if existing_state.get("dry_run", inp.dry_run) != inp.dry_run:
                return self._refused(inp, "Cannot change dry_run when resuming a workflow.")
            if azure_config is not None and existing_state.get(
                "azure_config_sha256"
            ) != evidence_digest(inp.azure_config_path):
                return self._refused(inp, "Azure configuration changed; start a new workflow ID.")
            state = existing_state

            if inp.resume_from_step:
                if inp.resume_from_step not in steps:
                    return self._immediate_fail(
                        store,
                        inp,
                        f"resume_from_step '{inp.resume_from_step}' is not in the configured "
                        f"steps: {list(steps)}",
                    )
                target_idx = steps.index(inp.resume_from_step)
                steps_to_keep = set(steps[:target_idx])

                # Trim completed_steps: only keep those before the target.
                state["completed_steps"] = [
                    s for s in state.get("completed_steps", []) if s in steps_to_keep
                ]
                # Clear outputs/status for the target step and all after it.
                for s in steps[target_idx:]:
                    state.get("step_outputs", {}).pop(s, None)
                    state.get("step_status", {}).pop(s, None)

                # Reset current_state so the first re-run step's _RUNNING transition is legal.
                if target_idx == 0:
                    state["current_state"] = "NEW"
                else:
                    state["current_state"] = f"{steps[target_idx - 1].upper()}_COMPLETED"

                state["status"] = OrchestratorStatus.RUNNING.value
                state["pending_approval_id"] = None
                store.save_state(state)
                store.append_audit(
                    {
                        "event": "workflow_resume_from_step",
                        "step": inp.resume_from_step,
                        "steps_kept": list(steps_to_keep),
                        "workflow_id": inp.workflow_id,
                    }
                )

            step_results = [
                OrchestratorStepResult(
                    step=s,
                    status=state.get("step_status", {}).get(s, "completed"),
                    success=True,
                    artifacts=state.get("step_outputs", {}).get(s, {}).get("artifacts", []),
                )
                for s in state.get("completed_steps", [])
            ]
            if state.get("status") == OrchestratorStatus.COMPLETED.value:
                store.append_audit({"event": "workflow_already_completed"})
                return self._finish(
                    store,
                    state,
                    step_results,
                    state.get("artifacts", []),
                    OrchestratorStatus.COMPLETED,
                    "Workflow already completed.",
                )
            store.append_audit({"event": "workflow_resumed", "workflow_id": inp.workflow_id})
        else:
            state = {
                "workflow_id": inp.workflow_id,
                "trigger": inp.trigger,
                "dry_run": inp.dry_run,
                "azure_config_sha256": (
                    evidence_digest(inp.azure_config_path) if azure_config else None
                ),
                "steps": list(steps),
                "completed_steps": [],
                "step_status": {},
                "step_outputs": {},
                "artifacts": [],
                "current_state": "NEW",
                "status": OrchestratorStatus.RUNNING.value,
                "last_agent": None,
                "pending_approval_id": None,
                "started_at": datetime.now(tz=UTC).isoformat(),
            }
            # The state backend can be remote and need not create the local run directory.
            store.workflow_dir.mkdir(parents=True, exist_ok=True)
            # Persist original input so the web UI can reconstruct it for --resume.
            (store.workflow_dir / "input.json").write_text(
                inp.model_dump_json(indent=2), encoding="utf-8"
            )
            store.save_state(state)
            store.append_audit(
                {"event": "workflow_started", "workflow_id": inp.workflow_id, "steps": list(steps)}
            )
            step_results = []

        completed: list[str] = list(state.get("completed_steps", []))
        step_outputs: dict[str, dict] = state.get("step_outputs", {})
        step_status: dict[str, str] = state.get("step_status", {})
        all_artifacts: list[str] = list(state.get("artifacts", []))
        self._current_mlflow_run_id = (
            None if inp.dry_run and inp.azure_config_path else self._resolve_mlflow_run(state)
        )

        if inp.dry_run and inp.azure_config_path:
            self._notifier = None
        elif self._notification_client is not None:
            self._notifier = self._notification_client
        elif inp.notifications and inp.notifications.enabled:
            from agentic_mlops.integrations.notification_client import (  # noqa: PLC0415
                CompositeNotificationClient,
                SmtpEmailNotificationClient,
                WebhookNotificationClient,
            )

            n = inp.notifications
            _clients = []
            if n.teams_webhook_url or n.slack_webhook_url:
                _clients.append(WebhookNotificationClient(n))
            if n.smtp_host and n.email_to:
                _clients.append(SmtpEmailNotificationClient(n))
            self._notifier = (
                _clients[0]
                if len(_clients) == 1
                else CompositeNotificationClient(_clients)
                if _clients
                else None
            )
        else:
            self._notifier = None

        if inp.dry_run:
            self._gh_client = None
        elif self._github_actions_client is not None:
            self._gh_client = self._github_actions_client
        elif inp.github_actions and inp.github_actions.enabled:
            from agentic_mlops.integrations.github_actions_client import (  # noqa: PLC0415
                GithubActionsClient,
            )

            self._gh_client = GithubActionsClient(inp.github_actions)
        else:
            self._gh_client = None

        # Keep a dry run local, including mirror initialization (which may resolve a datastore).
        artifact_store: ArtifactStore = NoOpArtifactStore()
        if not inp.dry_run:
            try:
                if self._artifact_store is not None:
                    artifact_store = self._artifact_store
                elif azure_config is not None and azure_config.storage.enabled:
                    artifact_store = AzureBlobArtifactStore(azure_config)
            except Exception as exc:
                if azure_config is not None and azure_config.storage.required:
                    return self._finish(
                        store,
                        state,
                        step_results,
                        all_artifacts,
                        OrchestratorStatus.FAILED,
                        f"Cannot initialize required Azure artifact storage: {exc}",
                        errors=[str(exc)],
                    )
                self.logger.warning("Optional Azure artifact storage unavailable: %s", exc)

        def cancel_at_boundary():
            if self._should_cancel is None or not self._should_cancel():
                return None
            state["current_state"] = "CANCELLED"
            state["pending_approval_id"] = None
            store.append_audit({"event": "workflow_cancelled", "workflow_id": inp.workflow_id})
            return self._finish(
                store,
                state,
                step_results,
                all_artifacts,
                OrchestratorStatus.CANCELLED,
                "Cancelled at a pipeline step boundary.",
            )

        for step in steps:
            if step in completed:
                continue
            cancelled = cancel_at_boundary()
            if cancelled is not None:
                return cancelled

            self._transition(state, f"{step.upper()}_RUNNING", steps)
            state["last_agent"] = step
            state["status"] = OrchestratorStatus.RUNNING.value
            store.save_state(state)
            store.append_audit({"event": "step_started", "step": step})
            self._notify("step_started", {"workflow_id": inp.workflow_id, "step": step})

            try:
                outcome = self._dispatch(step, inp, output_root, step_outputs, azure_config)
            except StateBackendError:
                raise
            except Exception as exc:
                tb = traceback.format_exc(limit=20)
                store.append_audit(
                    {"event": "step_exception", "step": step, "error": str(exc), "traceback": tb}
                )
                self._notify(
                    "step_failed",
                    {"workflow_id": inp.workflow_id, "step": step, "error": str(exc)},
                )
                self._transition(state, f"{step.upper()}_FAILED", steps)
                return self._finish(
                    store,
                    state,
                    step_results,
                    all_artifacts,
                    OrchestratorStatus.FAILED,
                    f"{step} raised an exception: {exc}",
                    errors=[str(exc)],
                )

            step_dir = output_root / step
            required_upload = bool(
                not inp.dry_run
                and (
                    (azure_config is not None and azure_config.storage.required)
                    or getattr(artifact_store, "required", False)
                )
            )
            if required_upload:
                try:
                    for artifact_step, directory in (
                        [(step, step_dir), ("evaluation", output_root / "evaluation")]
                        if outcome.key_outputs.get("pipeline_eval_output_path")
                        else [(step, step_dir)]
                    ):
                        if directory.is_dir() and any(p.is_file() for p in directory.rglob("*")):
                            uris = artifact_store.upload_directory(
                                directory, f"{inp.workflow_id}/{artifact_step}"
                            )
                            if not uris:
                                raise RuntimeError(f"No files uploaded for {artifact_step}")
                            outcome.key_outputs[f"{artifact_step}_blob_uris"] = uris
                except Exception as exc:
                    outcome.success = False
                    outcome.status_label = "FAILED"
                    outcome.pending_approval = False
                    outcome.coarse = None
                    outcome.errors = [
                        *outcome.errors,
                        f"Required Azure artifact sync failed: {exc}",
                    ]

            step_results.append(
                OrchestratorStepResult(
                    step=step,
                    status=outcome.status_label,
                    success=outcome.success,
                    errors=outcome.errors,
                    artifacts=outcome.artifacts,
                )
            )
            all_artifacts.extend(outcome.artifacts)
            step_outputs[step] = outcome.key_outputs
            step_status[step] = outcome.status_label
            state["step_outputs"] = step_outputs
            state["step_status"] = step_status
            state["artifacts"] = all_artifacts
            store.append_audit(
                {
                    "event": "step_finished",
                    "step": step,
                    "success": outcome.success,
                    "status": outcome.status_label,
                }
            )

            _wid = inp.workflow_id
            if not inp.dry_run and not required_upload:
                # Mirror step outputs only; the selected backend owns state and audit.
                tasks = [lambda: artifact_store.upload_directory(step_dir, f"{_wid}/{step}")]
                if outcome.key_outputs.get("pipeline_eval_output_path"):
                    tasks.append(
                        lambda: artifact_store.upload_directory(
                            output_root / "evaluation", f"{_wid}/evaluation"
                        )
                    )
                self._run_auxiliary_parallel(tasks)

            if not outcome.success:
                terminal = (
                    OrchestratorStatus.BLOCKED
                    if outcome.coarse == "blocked"
                    else OrchestratorStatus.FAILED
                )
                suffix = "BLOCKED" if terminal == OrchestratorStatus.BLOCKED else "FAILED"
                self._notify(
                    "step_failed",
                    {"workflow_id": inp.workflow_id, "step": step, "errors": outcome.errors},
                )
                self._transition(state, f"{step.upper()}_{suffix}", steps)
                return self._finish(
                    store,
                    state,
                    step_results,
                    all_artifacts,
                    terminal,
                    f"{step} did not succeed.",
                    errors=outcome.errors,
                )

            if outcome.pending_approval:
                cancelled = cancel_at_boundary()
                if cancelled is not None:
                    return cancelled
                label = _PENDING_LABELS[step]
                self._transition(state, label, steps)
                pending_id = f"{_PENDING_ID_PREFIX[step]}_{inp.workflow_id}"
                state["pending_approval_id"] = pending_id
                return self._finish(
                    store,
                    state,
                    step_results,
                    all_artifacts,
                    OrchestratorStatus.PENDING_APPROVAL,
                    "Workflow paused: awaiting a human approval decision. Re-run with "
                    "resume=True and an action set (or interactive mode) to continue.",
                    pending_approval_id=pending_id,
                )

            completed.append(step)
            state["completed_steps"] = completed
            self._transition(state, f"{step.upper()}_COMPLETED", steps)
            # State-mutating auxiliary ops run sequentially before save_state so
            # their results (baseline_comparison_path, risk_report_path, etc.) are
            # captured in the persisted state.
            if step == "evaluation":
                self._run_baseline_comparison_if_configured(
                    inp, output_root, step_outputs, all_artifacts
                )
            if step == "model_registry":
                self._run_risk_scoring_if_configured(output_root, step_outputs, all_artifacts)
            self._record_step_cost(step, outcome)
            store.save_state(state)
            self._notify(
                "step_completed",
                {"workflow_id": _wid, "step": step, "status": outcome.status_label},
            )

        cancelled = cancel_at_boundary()
        if cancelled is not None:
            return cancelled
        self._transition(state, "COMPLETED", steps)
        return self._finish(
            store,
            state,
            step_results,
            all_artifacts,
            OrchestratorStatus.COMPLETED,
            "Workflow completed.",
            assess_release=not inp.dry_run,
        )

    # ── Step resolution ──────────────────────────────────────────────────────

    def _resolve_steps(self, steps: list[str] | None) -> list[str]:
        chosen = list(steps) if steps else list(DEFAULT_STEPS)
        unknown = [s for s in chosen if s not in PIPELINE_STEPS]
        if unknown:
            raise ValueError(f"Unknown step(s): {unknown}. Valid steps: {list(PIPELINE_STEPS)}")
        # Enforce canonical relative order regardless of caller-supplied order.
        return [s for s in PIPELINE_STEPS if s in chosen]

    def _dispatch(
        self,
        step: str,
        inp: OrchestratorInput,
        output_root: Path,
        step_outputs: dict[str, dict],
        azure_config: AzureMLConfig | None,
    ) -> _StepOutcome:
        if step in {"approval", "model_registry", "deployment"}:
            has_decision = "model_decision" in (inp.steps or [])
            decision_output = step_outputs.get("model_decision", {})
            decision = decision_output.get("decision")
            problem = None
            if has_decision and decision != ModelDecision.PROMOTE:
                problem = f"{step} requires model_decision=promote (got {decision or 'none'})."
            elif inp.evaluation_config_path:
                policy = EvaluationConfig.from_yaml(inp.evaluation_config_path).operating_point
                if policy is not None and (
                    not has_decision
                    or decision_output.get("operating_point_policy") != policy.model_dump()
                ):
                    problem = (
                        f"{step} requires model_decision under the current operating-point policy."
                    )
                elif policy is not None and inp.browser_snapshot is not None:
                    weights = step_outputs.get("training", {}).get("best_weights_path")
                    assessment = assess_operating_point(
                        policy, decision_output.get("operating_point_report_path"), weights
                    )
                    if assessment.failed or assessment.missing:
                        problem = "; ".join([*assessment.failed, *assessment.missing])
            if problem is not None:
                return _StepOutcome(False, "BLOCKED", errors=[problem], coarse="blocked")

        handlers: dict[str, Callable[..., _StepOutcome]] = {
            "data_intake": self._step_data_intake,
            "dataset_structuring": self._step_dataset_structuring,
            "dataset_validation": self._step_dataset_validation,
            "dataset_versioning": self._step_dataset_versioning,
            "training_approval": self._step_training_approval,
            "training": self._step_training,
            "evaluation": self._step_evaluation,
            "model_decision": self._step_model_decision,
            "approval": self._step_approval,
            "model_registry": self._step_model_registry,
            "deployment": self._step_deployment,
        }
        return handlers[step](inp, output_root, step_outputs, azure_config)

    def _effective_dataset(
        self, step_outputs: dict[str, dict], inp: OrchestratorInput
    ) -> tuple[str, str]:
        structuring = step_outputs.get("dataset_structuring")
        if structuring and structuring.get("dataset_path"):
            return structuring["dataset_path"], structuring["data_yaml_path"]
        if not inp.dataset_path or not inp.data_yaml_path:
            raise ValueError(
                "dataset_path and data_yaml_path are required when dataset_structuring "
                "is not included in `steps`."
            )
        return inp.dataset_path, inp.data_yaml_path

    @staticmethod
    def _azure_digest_inputs(dataset_path: str, yaml_path: str) -> dict[str, str]:
        root = Path(dataset_path)
        yaml_hash = evidence_digest(yaml_path)
        if not root.is_dir() or yaml_hash is None:
            raise ValueError("Azure workflow requires a local dataset and readable data YAML.")
        return {"dataset_sha256": hash_dataset(root), "data_yaml_sha256": yaml_hash}

    @staticmethod
    def _needs_azure_data_evidence(inp: OrchestratorInput) -> bool:
        return not inp.dry_run and (
            inp.dataset_registry_backend == DatasetRegistryBackend.AZURE_ML
            or inp.training_runner in ("azure-ml", "azure-ml-pipeline")
            or inp.evaluation_runner == "azure-ml"
        )

    def _azure_dataset_config(
        self, config: AzureMLConfig, step_outputs: dict, dataset_path: str, yaml_path: str
    ) -> tuple[AzureMLConfig, dict[str, str]]:
        current = self._azure_digest_inputs(dataset_path, yaml_path)
        validation = step_outputs.get("dataset_validation") or {}
        if validation.get("status") not in {"passed", "warning"}:
            raise ValueError("Run dataset_validation before using Azure compute.")
        if any(validation.get(key) != digest for key, digest in current.items()):
            raise ValueError(
                "Azure inputs do not match dataset_validation; revalidate the dataset."
            )
        version = step_outputs.get("dataset_versioning") or {}
        registered = version.get("azure_data_asset_uri")
        if registered:
            if version.get("dataset_sha256") != current["dataset_sha256"]:
                raise ValueError("The registered Azure asset does not match the validated dataset.")
            approved_sources = {registered, version.get("dataset_version_path")}
            if config.data.asset_uri and config.data.asset_uri not in approved_sources:
                raise ValueError(
                    "Azure data.asset_uri conflicts with the version registered by this workflow."
                )
            config = config.model_copy(
                update={"data": config.data.model_copy(update={"asset_uri": registered})}
            )
        return config, current

    # ── Step implementations ─────────────────────────────────────────────────

    def _step_data_intake(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        if not inp.raw_data_path:
            return _StepOutcome(
                False, "FAILED", errors=["raw_data_path is required for the data_intake step."]
            )
        agent = DataIntakeAgent(artifacts_dir=output_root / "data_intake", **self._mlflow_kwargs())
        result = self._wire_tracer(agent).run_traced(
            DataIntakeInput(
                raw_data_path=inp.raw_data_path,
                dataset_name=inp.dataset_name,
                source=inp.data_source,
            )
        )
        return _StepOutcome(
            success=result.success,
            status_label=str(result.status).upper(),
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={"status": str(result.status), "manifest_path": result.manifest_path},
        )

    def _step_dataset_structuring(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        if not inp.raw_data_path:
            return _StepOutcome(
                False,
                "FAILED",
                errors=["raw_data_path is required for the dataset_structuring step."],
            )
        if not inp.classes:
            return _StepOutcome(
                False, "FAILED", errors=["classes is required for the dataset_structuring step."]
            )
        step_dir = output_root / "dataset_structuring"
        agent = DatasetStructuringAgent(artifacts_dir=step_dir, **self._mlflow_kwargs())
        result = self._wire_tracer(agent).run_traced(
            DatasetStructuringInput(
                raw_data_path=inp.raw_data_path,
                output_dataset_path=str(step_dir / "structured"),
                classes=inp.classes,
                label_format=inp.label_format,
                coco_annotations_path=inp.coco_annotations_path,
                split_strategy=inp.split_strategy,
                train_ratio=inp.train_ratio,
                val_ratio=inp.val_ratio,
                test_ratio=inp.test_ratio,
                group_by_regex=inp.group_by_regex,
            )
        )
        return _StepOutcome(
            success=result.success,
            status_label="COMPLETED" if result.success else "FAILED",
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "dataset_path": result.structured_dataset_path,
                "data_yaml_path": result.data_yaml_path,
                "split_report_path": result.split_report_path,
            },
        )

    def _step_dataset_validation(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        dataset_path, data_yaml_path = self._effective_dataset(step_outputs, inp)
        fingerprint = (
            self._azure_digest_inputs(dataset_path, data_yaml_path)
            if self._needs_azure_data_evidence(inp)
            else {}
        )
        agent = DatasetValidationAgent(
            artifacts_dir=output_root / "dataset_validation", **self._mlflow_kwargs()
        )
        result = self._wire_tracer(agent).run_traced(
            DatasetValidationInput(
                dataset_path=dataset_path,
                data_yaml_path=data_yaml_path,
                fail_on_warnings=inp.fail_on_warnings,
            )
        )
        if fingerprint and fingerprint != self._azure_digest_inputs(dataset_path, data_yaml_path):
            raise ValueError("Dataset or data YAML changed during validation.")
        return _StepOutcome(
            success=result.success,
            status_label=result.status.upper(),
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "status": result.status,
                "report_path": result.report_path,
                **fingerprint,
            },
        )

    def _step_dataset_versioning(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        dataset_path, data_yaml_path = self._effective_dataset(step_outputs, inp)
        validation = step_outputs.get("dataset_validation")

        registry_client = None
        if inp.dataset_registry_backend == DatasetRegistryBackend.AZURE_ML:
            if azure_config is None:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=[
                        "azure_config_path is required when dataset_registry_backend='azure_ml'."
                    ],
                )
            _, fingerprint = self._azure_dataset_config(
                azure_config, step_outputs, dataset_path, data_yaml_path
            )
            registry_client = AzureMLDatasetRegistryClient(
                azure_config, expected_dataset_sha256=fingerprint["dataset_sha256"]
            )

        agent = DatasetVersioningAgent(
            artifacts_dir=output_root / "dataset_versioning",
            registry_client=registry_client,
            **self._mlflow_kwargs(),
        )
        result = self._wire_tracer(agent).run_traced(
            DatasetVersioningInput(
                dataset_path=dataset_path,
                dataset_name=inp.dataset_name,
                registry_dir=inp.dataset_registry_dir,
                parent_version=inp.parent_version,
                workflow_id=inp.workflow_id,
                validation_report_path=validation.get("report_path") if validation else None,
                approved_by=inp.approved_by,
                source_batches=inp.source_batches,
                backend=inp.dataset_registry_backend,
            )
        )
        coarse = "blocked" if str(result.status) == "blocked" else None
        return _StepOutcome(
            success=result.success,
            status_label=str(result.status).upper(),
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "status": str(result.status),
                "version": result.version,
                "dataset_version_path": result.dataset_version_path,
                "dataset_sha256": result.hash,
                "azure_data_asset_uri": (
                    f"azureml:{result.dataset_name}:{result.version}"
                    if inp.dataset_registry_backend == DatasetRegistryBackend.AZURE_ML
                    and result.success
                    and result.version is not None
                    else None
                ),
            },
            coarse=coarse,
        )

    def _step_training_approval(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        validation = step_outputs.get("dataset_validation")
        if not validation:
            return _StepOutcome(
                False,
                "FAILED",
                errors=[
                    "training_approval requires the dataset_validation step to have run first."
                ],
            )
        if not inp.interactive_training_approval and inp.training_approval_action is None:
            # H4 Training Approval gate: a legitimate pause, not an error — see module
            # docstring. Don't even call TrainingApprovalAgent; it would just fail with
            # "Non-interactive mode requires --action".
            return _StepOutcome(
                success=True,
                status_label="PENDING",
                pending_approval=True,
                key_outputs={"approved": False},
            )

        step_dir = output_root / "training_approval"
        agent = TrainingApprovalAgent(artifacts_dir=step_dir, **self._mlflow_kwargs())
        result = self._wire_tracer(agent).run_traced(
            TrainingApprovalInput(
                dataset_report_path=validation["report_path"],
                approver=inp.training_approver,
                output_dir=str(step_dir),
                interactive=inp.interactive_training_approval,
                action=inp.training_approval_action,
                force=inp.force_training_approval,
            )
        )
        approved = result.success and result.action == TrainingApprovalAction.APPROVE_TRAINING
        return _StepOutcome(
            success=result.success,
            status_label=str(result.status).upper() if result.success else "FAILED",
            errors=result.errors,
            artifacts=result.generated_artifacts,
            key_outputs={
                "approved": approved,
                "status": str(result.status),
                "action": str(result.action) if result.action else None,
            },
        )

    def _step_training(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        training_approval = step_outputs.get("training_approval")
        if training_approval is not None and not training_approval.get("approved"):
            return _skip("training_approval (H4) was not approve_training")
        if not inp.training_config_path:
            return _StepOutcome(
                False, "FAILED", errors=["training_config_path is required for the training step."]
            )
        dataset_path, data_yaml_path = self._effective_dataset(step_outputs, inp)
        cfg = TrainingConfig.from_yaml(inp.training_config_path)
        if inp.dry_run and inp.training_runner != "local-yolo":
            cfg.mode = TrainingMode.LOCAL_DRY_RUN
        elif inp.training_runner == "local-yolo":
            cfg.mode = TrainingMode.LOCAL_TRAIN
        elif inp.training_runner == "azure-ml":
            cfg.mode = TrainingMode.AZURE_TRAIN

        azure_runner = None
        fingerprint = {}
        if inp.training_runner == "azure-ml":
            if azure_config is None:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=["azure_config_path is required when training_runner='azure-ml'."],
                )
            azure_config, fingerprint = self._azure_dataset_config(
                azure_config, step_outputs, dataset_path, data_yaml_path
            )
            azure_runner = AzureMLTrainingRunner(azure_config, should_cancel=self._should_cancel)

        if inp.training_runner == "azure-ml-pipeline":
            if azure_config is None:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=[
                        "azure_config_path is required when training_runner='azure-ml-pipeline'."
                    ],
                )
            return self._step_training_pipeline(inp, output_root, step_outputs, azure_config, cfg)

        validation = step_outputs.get("dataset_validation")
        step_dir = output_root / "training"
        agent = TrainingAgent(
            artifacts_dir=step_dir, azure_runner=azure_runner, **self._mlflow_kwargs()
        )
        result = self._wire_tracer(agent).run_traced(
            TrainingInput(
                dataset_path=dataset_path,
                data_yaml_path=data_yaml_path,
                training_config=cfg,
                dataset_validation_status=validation.get("status") if validation else None,
                **fingerprint,
            )
        )
        # LOCAL_DRY_RUN doesn't write training_output.json; write it here so
        # downstream steps (model_registry Gate 4) can read it regardless of mode.
        output_json_path = step_dir / "training_output.json"
        if not output_json_path.exists():
            import json as _json  # noqa: PLC0415

            output_json_path.write_text(
                _json.dumps(result.model_dump(mode="json"), indent=2), encoding="utf-8"
            )
        return _StepOutcome(
            success=result.success,
            status_label="COMPLETED" if result.success else "FAILED",
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "best_weights_path": result.best_weights_path,
                "weights_sha256": evidence_digest(result.best_weights_path)
                if result.success
                else None,
                "job_status": str(result.job_status),
                "runner": training_mode_to_runner(result.mode),
                "compute_type": result.azure_compute_name or "local",
                "instance_count": 1 if result.azure_compute_name else None,
                "training_output_path": str(output_json_path),
                "started_at": None,
                "completed_at": None,
                "client_started_at": result.remote_started_at,
                "client_completed_at": result.remote_completed_at,
            },
        )

    def _step_training_pipeline(
        self,
        inp: OrchestratorInput,
        output_root: Path,
        step_outputs: dict,
        azure_config: AzureMLConfig,
        cfg: TrainingConfig,
    ) -> _StepOutcome:
        """Submit a 2-step train+eval PipelineJob and store both outputs."""
        from agentic_mlops.contracts.evaluation import (
            EvaluationInput as _EvalInput,  # noqa: PLC0415
        )

        dataset_path, data_yaml_path = self._effective_dataset(step_outputs, inp)
        validation = step_outputs.get("dataset_validation")
        cfg.mode = TrainingMode.AZURE_PIPELINE
        azure_config, fingerprint = self._azure_dataset_config(
            azure_config, step_outputs, dataset_path, data_yaml_path
        )

        train_step_dir = output_root / "training"
        eval_step_dir = output_root / "evaluation"
        train_step_dir.mkdir(parents=True, exist_ok=True)
        eval_step_dir.mkdir(parents=True, exist_ok=True)

        training_inp = TrainingInput(
            dataset_path=dataset_path,
            data_yaml_path=data_yaml_path,
            training_config=cfg,
            dataset_validation_status=validation.get("status") if validation else None,
            **fingerprint,
        )
        evaluation_inp = _EvalInput(
            dataset_path=dataset_path,
            data_yaml_path=data_yaml_path,
            weights_path="pipeline",  # resolved internally by the pipeline DSL
            mode=EvaluationMode.AZURE_PIPELINE_EVAL,
            promotion_policy_path=inp.promotion_policy_path,
            evaluation_config_path=inp.evaluation_config_path,
            **fingerprint,
        )

        pipeline_runner = AzureMLPipelineRunner(azure_config, should_cancel=self._should_cancel)
        train_out, eval_out = pipeline_runner.run(
            training_inp, evaluation_inp, train_step_dir, eval_step_dir
        )

        # Store eval output path so _step_evaluation can pick it up without submitting a new job
        eval_output_path = str(eval_step_dir / "evaluation_output.json")
        train_out.pipeline_eval_output_path = eval_output_path
        json_report, md_report = self._report_writer.write_evaluation_report(
            eval_out, eval_step_dir
        )
        eval_out.evaluation_report_path = str(md_report)
        eval_out.artifacts.extend(
            str(p) for p in (json_report, md_report) if str(p) not in eval_out.artifacts
        )
        Path(eval_output_path).write_text(eval_out.model_dump_json(indent=2), encoding="utf-8")
        (train_step_dir / "training_output.json").write_text(
            train_out.model_dump_json(indent=2), encoding="utf-8"
        )

        return _StepOutcome(
            success=train_out.success,
            status_label="COMPLETED" if train_out.success else "FAILED",
            errors=train_out.errors,
            artifacts=train_out.artifacts + eval_out.artifacts,
            key_outputs={
                "best_weights_path": train_out.best_weights_path,
                "weights_sha256": evidence_digest(train_out.best_weights_path)
                if train_out.success
                else None,
                "job_status": str(train_out.job_status),
                "runner": "azure-ml-pipeline",
                "compute_type": train_out.azure_compute_name or azure_config.compute_name,
                "training_output_path": str(train_step_dir / "training_output.json"),
                "pipeline_eval_output_path": eval_output_path,
                "pipeline_eval_output_sha256": evidence_digest(eval_output_path),
                "pipeline_eval_report_sha256": evidence_digest(json_report),
            },
        )

    def _step_evaluation(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        import json as _json  # noqa: PLC0415

        from agentic_mlops.contracts.evaluation import EvaluationOutput as _EvalOut  # noqa: PLC0415

        training = step_outputs.get("training")
        if not training:
            return _StepOutcome(
                False,
                "FAILED",
                errors=["evaluation requires the training step to have run first."],
            )
        if training.get("skipped"):
            return _skip("training was skipped")

        # If training ran as an Azure ML pipeline, the eval output was already produced.
        pipeline_eval_path = training.get("pipeline_eval_output_path")
        if pipeline_eval_path:
            p = Path(pipeline_eval_path)
            if not p.exists():
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=[f"pipeline_eval_output_path not found on disk: {pipeline_eval_path}"],
                )
            report_path = p.parent / "evaluation_report.json"
            output_digest = evidence_digest(p)
            report_digest = evidence_digest(report_path)
            if (
                not output_digest
                or not report_digest
                or output_digest != training.get("pipeline_eval_output_sha256")
                or report_digest != training.get("pipeline_eval_report_sha256")
            ):
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=["Azure pipeline evaluation evidence is missing or has changed."],
                )
            eval_out = _EvalOut.model_validate(_json.loads(p.read_text(encoding="utf-8")))
            verified = self._verified_azure_evaluation(eval_out, training["best_weights_path"])
            return _StepOutcome(
                success=eval_out.success,
                status_label="COMPLETED" if eval_out.success else "FAILED",
                errors=eval_out.errors,
                artifacts=eval_out.artifacts,
                key_outputs={
                    "report_path": str(report_path),
                    "report_sha256": report_digest if verified else None,
                    "weights_sha256": verified,
                    "runner": "azure-ml-pipeline",
                    "compute_type": (
                        (azure_config.evaluation_compute_name or azure_config.compute_name)
                        if azure_config
                        else None
                    ),
                    "output_json_path": pipeline_eval_path,
                    "recommendation": (
                        str(eval_out.recommendation) if eval_out.recommendation else None
                    ),
                },
            )

        dataset_path, data_yaml_path = self._effective_dataset(step_outputs, inp)
        weights_path = training.get("best_weights_path") or "dry_run"

        if inp.evaluation_runner == "local-yolo":
            mode = EvaluationMode.LOCAL_EVAL
        elif inp.evaluation_runner == "azure-ml":
            mode = EvaluationMode.AZURE_EVAL
        elif inp.dry_run:
            mode = EvaluationMode.LOCAL_DRY_RUN
        else:
            mode = EvaluationMode.LOCAL_EVAL

        azure_runner = None
        fingerprint = {}
        if inp.evaluation_runner == "azure-ml":
            if azure_config is None:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=["azure_config_path is required when evaluation_runner='azure-ml'."],
                )
            azure_config, fingerprint = self._azure_dataset_config(
                azure_config, step_outputs, dataset_path, data_yaml_path
            )
            azure_runner = AzureMLEvaluationRunner(azure_config, should_cancel=self._should_cancel)

        if mode == EvaluationMode.AZURE_EVAL and (
            not training.get("weights_sha256")
            or training["weights_sha256"] != evidence_digest(weights_path)
        ):
            raise ValueError("The weights no longer match the completed training step.")
        step_dir = output_root / "evaluation"
        weights_hash = (
            evidence_digest(weights_path)
            if mode == EvaluationMode.LOCAL_EVAL and not inp.dry_run
            else None
        )
        agent = EvaluationAgent(
            artifacts_dir=step_dir, azure_runner=azure_runner, **self._mlflow_kwargs()
        )
        result = self._wire_tracer(agent).run_traced(
            EvaluationInput(
                dataset_path=dataset_path,
                data_yaml_path=data_yaml_path,
                weights_path=weights_path,
                mode=mode,
                training_status=training.get("job_status", "completed"),
                promotion_policy_path=inp.promotion_policy_path,
                evaluation_config_path=inp.evaluation_config_path,
                **fingerprint,
            )
        )
        # Write the full EvaluationOutput so ModelRegistryAgent Gate 3 can read
        # success=True.  The EvaluationAgent only writes evaluation_report.json
        # (human-readable subset); this is the machine-readable full record.
        output_json_path = step_dir / "evaluation_output.json"
        output_json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        report_path = step_dir / "evaluation_report.json"
        verified_weights = (
            weights_hash if weights_hash and weights_hash == evidence_digest(weights_path) else None
        )
        if mode == EvaluationMode.AZURE_EVAL and result.success:
            verified_weights = self._verified_azure_evaluation(result, weights_path)
        return _StepOutcome(
            success=result.success,
            status_label="COMPLETED" if result.success else "FAILED",
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "runner": result.runner,
                "compute_type": (
                    (azure_config.evaluation_compute_name or azure_config.compute_name)
                    if mode == EvaluationMode.AZURE_EVAL and azure_config
                    else "local"
                ),
                "instance_count": 1 if mode == EvaluationMode.AZURE_EVAL else None,
                "report_path": str(report_path),
                "report_sha256": evidence_digest(report_path) if verified_weights else None,
                "weights_sha256": verified_weights,
                "output_json_path": str(output_json_path),
                "recommendation": str(result.recommendation) if result.recommendation else None,
                "started_at": result.started_at if mode != EvaluationMode.AZURE_EVAL else None,
                "completed_at": result.completed_at if mode != EvaluationMode.AZURE_EVAL else None,
                "client_started_at": result.started_at,
                "client_completed_at": result.completed_at,
            },
        )

    @staticmethod
    def _verified_azure_evaluation(output: Any, weights_path: str) -> str | None:
        if not output.success:
            return None
        actual = evidence_digest(weights_path)
        runtime = output.metadata.get("runtime") or {}
        if not actual or actual != runtime.get("weights_sha256"):
            raise ValueError("Azure evaluation evidence does not match the current model weights.")
        return actual

    def _step_model_decision(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        evaluation = step_outputs.get("evaluation")
        if not evaluation:
            return _StepOutcome(
                False,
                "FAILED",
                errors=["model_decision requires the evaluation step to have run first."],
            )
        if evaluation.get("skipped"):
            return _skip("evaluation was skipped")
        operating_report = inp.operating_point_report_path
        measured_latency = inp.measured_latency_ms
        snapshot = inp.browser_snapshot
        if snapshot is not None:
            verify_snapshot(snapshot)
            if snapshot.holdout_path and inp.evaluation_config_path:
                config = EvaluationConfig.from_yaml(inp.evaluation_config_path)
                weights = step_outputs.get("training", {}).get("best_weights_path")
                if config.operating_point is None or not weights:
                    reason = "Operating-point policy or candidate model is missing."
                    return _StepOutcome(
                        False,
                        "BLOCKED",
                        errors=[reason],
                        coarse="blocked",
                        key_outputs={"decision": "need_more_data", "reasons": [reason]},
                    )
                try:
                    report, measured_latency = measure_holdout(
                        Path(snapshot.holdout_path),
                        Path(snapshot.dataset_path),
                        Path(weights),
                        config.operating_point,
                        imgsz=config.imgsz,
                    )
                    verify_snapshot(snapshot)
                except (OSError, ValueError, ImportError) as exc:
                    reason = f"Cannot measure operating-point evidence: {exc}"
                    return _StepOutcome(
                        False,
                        "BLOCKED",
                        errors=[reason],
                        coarse="blocked",
                        key_outputs={"decision": "need_more_data", "reasons": [reason]},
                    )
                evidence_path = output_root / "model_decision" / "operating_point.json"
                evidence_path.parent.mkdir(parents=True, exist_ok=True)
                evidence_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
                operating_report = str(evidence_path)
        decision_dir = output_root / "model_decision"
        policy_paths = {
            "evaluation": evaluation["report_path"],
            "thresholds": inp.promotion_policy_path,
            "evaluation_config": inp.evaluation_config_path,
            "baseline": inp.baseline_report_path or evaluation.get("baseline_report_path"),
            "operating_point": operating_report,
        }
        policy_hashes = frozen_inputs(policy_paths)
        weights_path = step_outputs.get("training", {}).get("best_weights_path")
        weights_sha256 = evaluation.get("weights_sha256")
        valid_candidate = bool(
            weights_sha256
            and evidence_matches(evaluation, "report")
            and weights_sha256 == evidence_digest(weights_path)
        )
        agent = ModelDecisionAgent(artifacts_dir=decision_dir, **self._mlflow_kwargs())
        result = self._wire_tracer(agent).run_traced(
            ModelDecisionInput(
                evaluation_report_path=evaluation["report_path"],
                promotion_policy_path=inp.promotion_policy_path,
                evaluation_config_path=inp.evaluation_config_path,
                baseline_report_path=(
                    inp.baseline_report_path or evaluation.get("baseline_report_path")
                ),
                measured_latency_ms=measured_latency,
                operating_point_report_path=operating_report,
            )
        )
        key_outputs: dict[str, Any] = {
            "decision": str(result.decision) if result.decision else None
        }
        if result.operating_point is not None and result.operating_point_policy is not None:
            key_outputs["operating_point_policy"] = result.operating_point_policy.model_dump()
            key_outputs["operating_point_report_path"] = operating_report
        if result.reasons:
            key_outputs["reasons"] = result.reasons
        release_evidence = {}
        if (
            result.success
            and result.decision == ModelDecision.PROMOTE
            and valid_candidate
            and policy_hashes is not None
            and policy_hashes == frozen_inputs(policy_paths)
            and weights_sha256 == evidence_digest(weights_path)
        ):
            release_evidence = evidence_record(
                decision_dir / "release_decision.json",
                {
                    "decision": str(result.decision),
                    "weights_sha256": weights_sha256,
                    "policy_inputs_sha256": policy_hashes,
                    "measured_latency_ms": measured_latency,
                },
            )
            key_outputs.update(
                release_evidence,
                weights_sha256=weights_sha256,
                evaluation_sha256=evaluation["report_sha256"],
            )
        return _StepOutcome(
            success=result.success,
            status_label="COMPLETED" if result.success else "FAILED",
            errors=result.errors,
            artifacts=[
                *result.artifacts,
                *([release_evidence["evidence_path"]] if release_evidence else []),
                *(
                    [operating_report]
                    if operating_report and snapshot and snapshot.holdout_path
                    else []
                ),
            ],
            key_outputs=key_outputs,
        )

    def _step_approval(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        evaluation = step_outputs.get("evaluation")
        if not evaluation:
            return _StepOutcome(
                False, "FAILED", errors=["approval requires the evaluation step to have run first."]
            )
        if evaluation.get("skipped"):
            return _skip("evaluation was skipped")
        if not inp.interactive_approval and inp.approval_action is None:
            # H5 Model Approval gate: a legitimate pause, not an error — see module
            # docstring. Don't even call HumanApprovalAgent; it would just fail with
            # "Non-interactive mode requires --action".
            return _StepOutcome(
                success=True,
                status_label="PENDING",
                pending_approval=True,
                key_outputs={"approved": False},
            )

        step_dir = output_root / "approval"
        weights_path = step_outputs.get("training", {}).get("best_weights_path")
        weights_sha256 = evaluation.get("weights_sha256")
        decision = step_outputs.get("model_decision", {})
        candidate_verified = bool(
            weights_sha256
            and evidence_matches(evaluation, "report")
            and weights_sha256 == evidence_digest(weights_path)
        )
        decision_inputs = {
            "evaluation": evaluation["report_path"],
            "thresholds": inp.promotion_policy_path,
            "evaluation_config": inp.evaluation_config_path,
            "baseline": inp.baseline_report_path or evaluation.get("baseline_report_path"),
            "operating_point": decision.get("operating_point_report_path")
            or (inp.operating_point_report_path),
        }
        release_decision_verified = decision_matches_policy(decision, decision_inputs)
        agent = HumanApprovalAgent(artifacts_dir=step_dir, **self._mlflow_kwargs())
        result = self._wire_tracer(agent).run_traced(
            ApprovalInput(
                evaluation_output_path=evaluation["report_path"],
                approver=inp.approver,
                output_dir=str(step_dir),
                interactive=inp.interactive_approval,
                action=inp.approval_action,
                force=inp.force_approve,
            )
        )
        approved = result.success and result.action == ApprovalAction.APPROVE_MODEL
        approval_path = step_dir / "approval_decision.json"
        bound = bool(
            approved
            and result.approver
            and not inp.force_approve
            and candidate_verified
            and evidence_matches(evaluation, "report")
            and weights_sha256 == evidence_digest(weights_path)
        )
        decision_bound = bool(
            bound
            and release_decision_verified
            and decision_matches_policy(decision, decision_inputs)
        )
        approval_record = (
            evidence_record(
                step_dir / "release_approval.json",
                {
                    "action": str(result.action),
                    "status": str(result.status),
                    "approver": result.approver,
                    "timestamp": result.timestamp,
                    "weights_sha256": weights_sha256,
                    "evaluation_sha256": evaluation["report_sha256"],
                    "decision_sha256": decision["evidence_sha256"],
                },
            )
            if decision_bound
            else {}
        )
        return _StepOutcome(
            success=result.success,
            status_label=str(result.status).upper() if result.success else "FAILED",
            errors=result.errors,
            artifacts=[
                *result.generated_artifacts,
                *([approval_record["evidence_path"]] if approval_record else []),
            ],
            key_outputs={
                "approved": approved,
                "status": str(result.status),
                "action": str(result.action) if result.action else None,
                "approver": result.approver,
                "forced": inp.force_approve,
                "decision_path": str(approval_path),
                "decision_sha256": evidence_digest(approval_path) if bound else None,
                "approved_weights_sha256": weights_sha256 if bound else None,
                "approved_report_sha256": evaluation.get("report_sha256") if bound else None,
                "approved_decision_sha256": decision.get("evidence_sha256")
                if decision_bound
                else None,
                "release_approval_path": approval_record.get("evidence_path"),
                "release_approval_sha256": approval_record.get("evidence_sha256"),
            },
        )

    def _step_model_registry(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        approval = step_outputs.get("approval")
        if approval is not None and not approval.get("approved"):
            return _skip("approval (H5) was not approve_model")

        training = step_outputs.get("training", {})
        evaluation = step_outputs.get("evaluation", {})
        if training.get("skipped") or evaluation.get("skipped"):
            return _skip("an upstream step was skipped")
        approval_dir = output_root / "approval"
        if approval and (expected := approval.get("approved_weights_sha256")):
            if expected != evidence_digest(training.get("best_weights_path")):
                return _StepOutcome(
                    False,
                    "BLOCKED",
                    errors=["Model weights changed after approval."],
                    coarse="blocked",
                )

        registry_client: ModelRegistryClientBase | None = None
        if inp.registry_backend == RegistryBackend.AZURE_ML:
            if azure_config is None:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=["azure_config_path is required when registry_backend='azure_ml'."],
                )
            expected = (approval or {}).get("approved_weights_sha256")
            if (
                not expected
                or expected != evaluation.get("weights_sha256")
                or (approval or {}).get("forced")
                or not (approval or {}).get("approved")
            ):
                return _StepOutcome(
                    False,
                    "BLOCKED",
                    coarse="blocked",
                    errors=[
                        "Azure registration needs non-forced approval of the evaluated weights."
                    ],
                )
            registry_client = AzureMLModelRegistryClient(
                azure_config, expected_weights_sha256=expected
            )

        agent = ModelRegistryAgent(
            artifacts_dir=output_root / "model_registry",
            registry_client=registry_client,
            **self._mlflow_kwargs(),
        )
        result = self._wire_tracer(agent).run_traced(
            ModelRegistrationInput(
                model_name=inp.model_name,
                training_output_path=training.get(
                    "training_output_path", str(output_root / "training" / "training_output.json")
                ),
                evaluation_output_path=evaluation.get(
                    "output_json_path", str(output_root / "evaluation" / "evaluation_output.json")
                ),
                approval_decision_path=str(approval_dir / "approval_decision.json"),
                registry_dir=inp.registry_dir,
                backend=inp.registry_backend,
            )
        )
        stored_weights = (
            next(
                (
                    item.path
                    for item in result.registration_artifacts
                    if item.artifact_type == "weights"
                ),
                None,
            )
            if inp.registry_backend == RegistryBackend.LOCAL
            else None
        )
        return _StepOutcome(
            success=result.success,
            status_label=str(result.status).upper(),
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "registry_path": result.registry_path,
                "version": result.version,
                "model_name": result.model_name,
                "registry_backend": inp.registry_backend.value,
                "weights_path": stored_weights,
                "weights_sha256": (
                    result.metadata.get("weights_sha256") or evidence_digest(stored_weights)
                ),
                "azure_model_id": result.metadata.get("azure_model_id"),
                "azure_model_version": result.metadata.get("azure_model_version"),
            },
        )

    def _step_deployment(
        self, inp: OrchestratorInput, output_root: Path, step_outputs: dict, azure_config
    ) -> _StepOutcome:
        approval = step_outputs.get("approval")
        if approval is not None and not approval.get("approved"):
            return _skip("approval (H5) was not approve_model")

        registry = step_outputs.get("model_registry")
        training = step_outputs.get("training", {})
        if training.get("skipped") or (registry is not None and registry.get("skipped")):
            return _skip("an upstream step was skipped")

        deployer = None
        azure_digest = None
        if inp.deployment_backend == DeploymentBackend.AZURE_ML:
            if azure_config is None:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=["azure_config_path is required when deployment_backend='azure_ml'."],
                )
            registration = registry or {}
            azure_model_name = registration.get("model_name")
            azure_model_version = registration.get("azure_model_version")
            azure_digest = registration.get("weights_sha256")
            if (
                registration.get("registry_backend") != RegistryBackend.AZURE_ML.value
                or not registration.get("azure_model_id")
                or not azure_model_name
                or azure_model_version is None
                or not azure_digest
                or azure_digest != (approval or {}).get("approved_weights_sha256")
                or (approval or {}).get("forced")
                or not inp.azure_probe_path
                or (inp.azure_model_name and inp.azure_model_name != azure_model_name)
                or (
                    inp.azure_model_version is not None
                    and str(inp.azure_model_version) != str(azure_model_version)
                )
            ):
                return _StepOutcome(
                    False,
                    "BLOCKED",
                    coarse="blocked",
                    errors=[
                        "Azure workflow deployment needs the approved Azure registry version, "
                        "matching weights SHA-256 and a trusted azure_probe_path."
                    ],
                )
            deployer = ModelDeployer(azure_deployer=AzureMLOnlineEndpointDeployer(azure_config))
            model_path, model_version = None, None
        else:
            azure_model_name, azure_model_version = None, None
            if registry and registry.get("registry_path"):
                model_path = registry["registry_path"]
                model_version = registry.get("version")
            elif training.get("best_weights_path"):
                model_path = training["best_weights_path"]
                model_version = None
            else:
                return _StepOutcome(
                    False,
                    "FAILED",
                    errors=[
                        "deployment requires either model_registry or training to have "
                        "produced model weights."
                    ],
                )

        agent = DeploymentAgent(
            artifacts_dir=output_root / "deployment", deployer=deployer, **self._mlflow_kwargs()
        )
        result = self._wire_tracer(agent).run_traced(
            DeploymentInput(
                model_path=model_path,
                model_name=inp.model_name,
                model_version=model_version,
                target=inp.deployment_target,
                backend=inp.deployment_backend,
                export_format=inp.export_format,
                deployment_dir=inp.deployment_dir,
                endpoint_name=inp.endpoint_name,
                production_approval_path=inp.production_approval_path,
                rollback_plan=inp.rollback_plan,
                azure_model_name=azure_model_name,
                azure_model_version=azure_model_version,
                expected_weights_sha256=azure_digest,
                azure_probe_path=inp.azure_probe_path,
                canary_percentage=(
                    inp.azure_canary_percentage
                    if inp.deployment_backend == DeploymentBackend.AZURE_ML
                    else 100
                ),
            )
        )
        coarse = "blocked" if str(result.status) == "blocked" else None
        return _StepOutcome(
            success=result.success,
            status_label=str(result.status).upper(),
            errors=result.errors,
            artifacts=result.artifacts,
            key_outputs={
                "endpoint_name": result.endpoint_name,
                "release": result.release,
                "scoring_uri": result.scoring_uri,
            },
            coarse=coarse,
        )

    # ── State transition legality ────────────────────────────────────────────

    def _transition(self, state: dict, new_state: str, steps: list[str]) -> None:
        prev = state.get("current_state", "NEW")
        if not self._is_legal(prev, new_state, steps):
            raise RuntimeError(f"Illegal state transition: {prev} -> {new_state}")
        state["current_state"] = new_state

    def _is_legal(self, prev: str, nxt: str, steps: list[str]) -> bool:
        if prev in ("COMPLETED", "FAILED") or prev.endswith("_FAILED") or prev.endswith("_BLOCKED"):
            return False
        if prev == "NEW":
            return bool(steps) and nxt == f"{steps[0].upper()}_RUNNING"
        if prev in _PENDING_LABELS.values():
            # Resuming from a pause: retry the step that paused us.
            step = next(s for s, label in _PENDING_LABELS.items() if label == prev)
            return nxt == f"{step.upper()}_RUNNING"
        if prev.endswith("_RUNNING"):
            step = prev[: -len("_RUNNING")].lower()
            pending_label = _PENDING_LABELS.get(step)
            if pending_label and nxt == pending_label:
                return True
            return nxt in (
                f"{step.upper()}_COMPLETED",
                f"{step.upper()}_FAILED",
                f"{step.upper()}_BLOCKED",
            )
        if prev.endswith("_COMPLETED"):
            step = prev[: -len("_COMPLETED")].lower()
            if step not in steps:
                return False
            idx = steps.index(step)
            if idx + 1 < len(steps):
                return nxt == f"{steps[idx + 1].upper()}_RUNNING"
            return nxt == "COMPLETED"
        return False

    # ── Finalization ──────────────────────────────────────────────────────────

    @staticmethod
    def _refused(inp: OrchestratorInput, message: str) -> OrchestratorOutput:
        return OrchestratorOutput(
            workflow_id=inp.workflow_id,
            success=False,
            message=message,
            status=OrchestratorStatus.FAILED,
            current_state="FAILED",
            errors=[message],
        )

    def _immediate_fail(
        self, store: WorkflowStateStore, inp: OrchestratorInput, message: str
    ) -> OrchestratorOutput:
        """Return the existing record paths without mutating a refused workflow."""
        output = self._refused(inp, message)
        output.state_path = str(store.state_path)
        output.audit_log_path = str(store.audit_log_path)
        return output

    def _finish(
        self,
        store: WorkflowStateStore,
        state: dict,
        step_results: list[OrchestratorStepResult],
        artifacts: list[str],
        status: OrchestratorStatus,
        message: str,
        errors: list[str] | None = None,
        pending_approval_id: str | None = None,
        *,
        assess_release: bool = False,
    ) -> OrchestratorOutput:
        state["status"] = status.value
        previous_release = state.get("release_candidate")
        candidate = (
            build_release_candidate(state)
            if (status == OrchestratorStatus.COMPLETED and (assess_release or previous_release))
            else None
        )
        state["release_candidate"] = candidate.model_dump() if candidate else None
        store.save_state(state)
        store.append_audit(
            {
                "event": "workflow_finished",
                "status": status.value,
                "current_state": state.get("current_state"),
            }
        )
        mlflow_run_id = state.get("mlflow_run_id")
        output = OrchestratorOutput(
            success=status in (OrchestratorStatus.COMPLETED, OrchestratorStatus.PENDING_APPROVAL),
            message=message,
            workflow_id=state.get("workflow_id", ""),
            status=status,
            current_state=state.get("current_state", "NEW"),
            last_agent=state.get("last_agent"),
            steps=step_results,
            pending_approval_id=pending_approval_id,
            release_candidate=candidate,
            state_path=str(store.state_path),
            audit_log_path=str(store.audit_log_path),
            artifacts=list(artifacts),
            errors=errors or [],
            mlflow_run_id=mlflow_run_id,
            mlflow_experiment_name=(
                self._mlflow_config.experiment_name if self._mlflow_config else None
            ),
            mlflow_tracking_uri=self._mlflow_config.tracking_uri if self._mlflow_config else None,
        )
        json_path, md_path = self._report_writer.write_orchestrator_report(
            output, store.workflow_dir / "artifacts"
        )
        output.artifacts += [str(json_path), str(md_path)]

        if self._cost_tracker is not None:
            cost_path = self._cost_tracker.write_report(
                state.get("workflow_id", ""), store.workflow_dir / "artifacts"
            )
            output.artifacts.append(str(cost_path))

        if self._mlflow and mlflow_run_id:
            if self._mlflow_config and self._mlflow_config.log_reports:
                for p in (str(json_path), str(md_path)):
                    self._mlflow.log_artifact(mlflow_run_id, p)
            # A pause is not terminal — leave the run open so --resume logs into it.
            if status != OrchestratorStatus.PENDING_APPROVAL:
                self._mlflow.log_tags(mlflow_run_id, {"workflow_status": status.value})
                final_status = "FINISHED" if status == OrchestratorStatus.COMPLETED else "FAILED"
                self._mlflow.end_run(mlflow_run_id, status=final_status)

        _WORKFLOW_EVENT: dict[OrchestratorStatus, str] = {
            OrchestratorStatus.COMPLETED: "workflow_completed",
            OrchestratorStatus.FAILED: "workflow_failed",
            OrchestratorStatus.BLOCKED: "workflow_blocked",
            OrchestratorStatus.PENDING_APPROVAL: "workflow_pending_approval",
        }
        wf_event = _WORKFLOW_EVENT.get(status)
        if wf_event:
            notify_payload: dict[str, Any] = {
                "workflow_id": state.get("workflow_id", ""),
                "status": status.value,
                "message": message,
            }
            if status == OrchestratorStatus.PENDING_APPROVAL:
                notify_payload["pending_approval_id"] = pending_approval_id
                notify_payload["current_state"] = state.get("current_state", "")
            self._notify(wf_event, notify_payload)

        if assess_release and candidate and candidate.model_dump() != previous_release:
            store.append_audit({"event": "release_ready", **candidate.model_dump()})
            if self._gh_client is not None:
                try:
                    self._gh_client.trigger("release_ready", candidate.model_dump())
                except Exception as exc:  # noqa: BLE001
                    self.logger.warning("GitHub Actions trigger failed: %s", exc)

        return output
