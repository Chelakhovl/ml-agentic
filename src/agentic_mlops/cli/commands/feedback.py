"""CLI for the reviewed hard-sample to holdout comparison workflow."""

from pathlib import Path

import typer
import yaml

from agentic_mlops.cli._shared import console
from agentic_mlops.tools.feedback_loop import (
    build_version,
    compare_run,
    queue_review,
    train_candidate,
)

app = typer.Typer(help="Build reviewed feedback data, train a candidate, and compare offline.")


def _execute(action, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        typer.echo(f"Feedback stopped: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("queue")
def queue(monitor_dir: Path, images: Path, output: Path) -> None:
    """Create a pending review JSON from monitor artifacts and original images."""
    review = _execute(queue_review, monitor_dir, images, output)
    console.print(f"{len(review['entries'])} sample(s) need human review: {output}", markup=False)


@app.command("version")
def version(
    monitor_dir: Path, images: Path, labels: Path, review: Path, base: Path, output: Path
) -> None:
    """Accept only reviewed labels; copy the base and append accepted samples to train."""
    record = _execute(build_version, monitor_dir, images, labels, review, base, output)
    console.print(f"Dataset version {record['dataset_version']}: {output}", markup=False)


@app.command("train")
def train(
    dataset_version: Path, config: Path, baseline: Path, baseline_id: str, output: Path
) -> None:
    """Run local YOLO training from a pinned version and trusted baseline weights."""
    record = _execute(train_candidate, dataset_version, config, baseline, baseline_id, output)
    console.print(f"Training run {record['run_id']}: {output}", markup=False)


@app.command("compare")
def compare(
    dataset_version: Path,
    run: Path,
    baseline: Path,
    holdout: Path,
    policy: Path,
    output: Path,
    imgsz: int = typer.Option(640, min=32),
) -> None:
    """Benchmark baseline and candidate on the same holdout; no approvals or deployment."""
    record = _execute(
        compare_run, dataset_version, run, baseline, holdout, policy, output, imgsz=imgsz
    )
    console.print(f"{record['status']}: {output / 'comparison.json'}", markup=False)
    if record["status"] != "needs_human_review":
        raise typer.Exit(code=1)
