"""CLI entry-point for the Agentic MLOps workflow."""

from __future__ import annotations

import typer

from agentic_mlops.observability.logging import configure_logging

from ._shared import OutputCommand
from .commands import data, deployment, feedback, orchestration, registry, training, utils

app = typer.Typer(
    name="agentic-mlops",
    help="Agentic MLOps workflow for YOLO object detection.",
    no_args_is_help=True,
)


@app.callback()
def _setup(
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
    json_logs: bool = typer.Option(False, "--json-logs", help="Emit JSON-formatted log lines"),
) -> None:
    configure_logging(level=log_level, json_format=json_logs)


# Data commands
app.command("validate-dataset", cls=OutputCommand)(data.validate_dataset)
app.command("data-intake", cls=OutputCommand)(data.data_intake)
app.command("structure-dataset", cls=OutputCommand)(data.structure_dataset)
app.command("pseudo-label", cls=OutputCommand)(data.pseudo_label)
app.command("label-qa", cls=OutputCommand)(data.label_qa)
app.command("version-dataset", cls=OutputCommand)(data.version_dataset)

# Training commands
app.command("train", cls=OutputCommand)(training.train)
app.command("evaluate", cls=OutputCommand)(training.evaluate)
app.command("approve", cls=OutputCommand)(training.approve)
app.command("approve-training")(training.approve_training)
app.command("register-model", cls=OutputCommand)(training.register_model)
app.command("run-mvp", cls=OutputCommand)(training.run_mvp)

# Deployment commands
app.command("deploy-model", cls=OutputCommand)(deployment.deploy_model)
app.command("monitor", cls=OutputCommand)(deployment.monitor)
app.command("ingest-hard-samples", cls=OutputCommand)(deployment.ingest_hard_samples)

# Orchestration commands
app.command("run-workflow", cls=OutputCommand)(orchestration.run_workflow)
app.command("serve")(orchestration.serve)
app.command("serve-hub")(orchestration.serve_hub)
app.command("training-worker")(orchestration.training_worker)
app.command("training-password-hash")(orchestration.training_password_hash)
app.command("watch")(orchestration.watch_workflow)

# Registry commands
app.add_typer(feedback.app, name="feedback")
app.command("compare-models", cls=OutputCommand)(registry.compare_models)

# Utility commands
app.command("init")(utils.init)
app.command("model-decision", cls=OutputCommand)(utils.model_decision)
app.command("doctor", cls=OutputCommand)(utils.doctor)
app.command("status", cls=OutputCommand)(utils.status)
app.command("show-state", cls=OutputCommand)(utils.show_state)
app.command("diff-runs", cls=OutputCommand)(utils.diff_runs)
app.command("prune-runs")(utils.prune_runs)
app.command("tag-run")(utils.tag_run)
app.command("lint-config")(utils.lint_config)
app.command("lint-docs")(utils.lint_docs)
app.command("cost-report", cls=OutputCommand)(utils.cost_report)
app.command("diff-configs", cls=OutputCommand)(utils.diff_configs)

if __name__ == "__main__":
    app()
