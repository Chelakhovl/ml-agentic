"""Exercises the reviewed feedback workflow through the packaged CLI entry point."""

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from agentic_mlops.cli.main import app
from agentic_mlops.contracts.operating_point import OperatingPointReport
from agentic_mlops.contracts.training import TrainingJobStatus, TrainingMode, TrainingOutput
from agentic_mlops.tools import feedback_loop
from agentic_mlops.tools.browser_training_snapshot import sha256

runner = CliRunner()


def _image(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color=color).save(path)


def _label(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _example(args, expected=0):
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == expected, (result.output, result.exception)
    return result.output


@pytest.fixture
def paths(tmp_path):
    base = tmp_path / "base"
    for key, color in (("train", "red"), ("val", "yellow")):
        _image(base / "images" / key / "base.png", color)
        _label(base / "labels" / key / "base.txt", "0 .5 .5 .5 .5\n")
    (base / "data.yaml").write_text(
        yaml.safe_dump(
            {"path": ".", "train": "images/train", "val": "images/val", "names": ["crack"]}
        )
    )
    external = tmp_path / "holdout"
    for name, color, label in (
        ("pos", "purple", "0 .5 .5 .5 .5\n"),
        ("neg", "orange", ""),
    ):
        _image(external / "images/test" / f"{name}.png", color)
        _label(external / "labels/test" / f"{name}.txt", label)
    (external / "data.yaml").write_text(yaml.safe_dump({"names": ["crack"]}))
    images, labels = tmp_path / "images", tmp_path / "labels"
    for name, color, label in (
        ("positive", "green", "0 .5 .5 .5 .5\n"),
        ("negative", "blue", ""),
        ("exclude", "black", ""),
    ):
        _image(images / f"{name}.png", color)
        _label(labels / f"{name}.txt", label)
    log = tmp_path / "predictions.jsonl"
    log.write_text(
        "\n".join(
            json.dumps(
                {
                    "timestamp": "2026-12-08T10:00:00Z",
                    "latency_ms": 15,
                    "error": False,
                    "image_id": f"{name}.png",
                    "detections": [],
                }
            )
            for name in ("positive", "negative", "exclude")
        )
        + "\n"
    )
    monitor = tmp_path / "monitor"
    _example(["monitor", log, "--endpoint-name", "inspection", "--output-dir", monitor])
    review = tmp_path / "review.json"
    _example(["feedback", "queue", monitor, images, review])
    version = tmp_path / "v2"
    v_args = ["feedback", "version", monitor, images, labels, review, base, version]
    return tmp_path, base, images, labels, review, version, external, v_args


def _decide(review: Path, labels: Path):
    data = json.loads(review.read_text())
    data["reviewer"] = "reviewer@example.invalid"
    for entry in data["entries"]:
        tag = Path(entry["image_id"]).stem
        entry["decision"] = tag
        if tag != "exclude":
            entry["label_sha256"] = sha256(labels / f"{tag}.txt")
    review.write_text(json.dumps(data))


def test_pending_and_forged_or_edited_samples_are_blocked(paths):
    _, _, images, labels, review, version, _, v_args = paths
    assert "completed review" in _example(v_args, expected=1)
    _decide(review, labels)
    original = review.read_bytes()
    decisions = json.loads(original)
    decisions["entries"].pop()
    review.write_text(json.dumps(decisions))
    assert "completed review" in _example(v_args, expected=1)
    review.write_bytes(original)
    _image(images / "positive.png", "grey")
    assert "completed review" in _example(v_args, expected=1)
    _image(images / "positive.png", "green")
    (labels / "negative.txt").write_text("0 .5 .5 .5 .5\n")
    assert "reviewed bytes" in _example(v_args, expected=1)
    assert not version.exists()


def test_negative_requires_explicit_empty_label_and_no_input_changes(paths):
    _, base, _, labels, review, version, _, v_args = paths
    _decide(review, labels)
    (labels / "negative.txt").unlink()
    assert "regular file" in _example(v_args, expected=1)
    (labels / "negative.txt").write_text("0 .5 .5 .5 .5\n")
    _decide(review, labels)
    assert "contradicts" in _example(v_args, expected=1)
    (labels / "negative.txt").write_text("")
    _decide(review, labels)
    original = feedback_loop.dataset_digest(base)
    _example(v_args)
    assert feedback_loop.dataset_digest(base) == original
    files = list((version / "dataset/images/train/_feedback").glob("*.png"))
    copied_labels = list((version / "dataset/labels/train/_feedback").glob("*.txt"))
    assert len(files) == len(copied_labels) == 2
    assert sorted(path.stat().st_size > 0 for path in copied_labels) == [False, True]
    before = (version / "dataset-lineage.json").read_bytes()
    _example(v_args, expected=1)
    assert before == (version / "dataset-lineage.json").read_bytes()


def test_cli_preserves_candidate_run_and_baseline_and_never_approves(paths, monkeypatch):
    tmp, _, _, labels, review, version, holdout, v_args = paths
    _decide(review, labels)
    _example(v_args)
    baseline = tmp / "baseline.pt"
    baseline.write_bytes(b"mock baseline")
    config = tmp / "train.yml"
    config.write_text("epochs: 1\nimgsz: 64\n")
    session = tmp / "session"

    (version / "dataset/labels/train.cache").write_text("untrusted derived cache")

    def train(self, inp):
        staged = Path(inp.dataset_path)
        assert staged != version / "dataset"
        assert feedback_loop.dataset_digest(staged) == feedback_loop.dataset_digest(
            version / "dataset"
        )
        assert not (staged / "labels/train.cache").exists()
        assert Path(yaml.safe_load(Path(inp.data_yaml_path).read_text())["path"]) == staged
        assert sha256(Path(inp.training_config.model)) == sha256(baseline)
        checkpoint = self.artifacts_dir / "best.pt"
        checkpoint.write_bytes(b"mock candidate")
        return TrainingOutput(
            success=True,
            message="fixture",
            best_weights_path=str(checkpoint),
            job_status=TrainingJobStatus.COMPLETED,
            mode=TrainingMode.LOCAL_TRAIN,
            job_id="job-test",
        )

    monkeypatch.setattr(feedback_loop.TrainingAgent, "run", train)
    _example(["feedback", "train", version, config, baseline, "released-v1", session])
    lineage = json.loads((version / "dataset-lineage.json").read_bytes())
    training = json.loads((session / "training-lineage.json").read_bytes())
    assert training["dataset_version"] == lineage["dataset_version"]
    assert training["baseline_sha256"] == sha256(baseline)
    assert training["runner_job_id"] == "job-test"

    seen = []

    def measure(passed_holdout, passed_data, weights, policy, *, imgsz, expected_classes):
        assert expected_classes == ["crack"]
        seen.append((passed_holdout, passed_data, weights, policy.confidence, imgsz))
        return OperatingPointReport(
            schema_version=1,
            dataset_id=policy.dataset_id,
            model_sha256=sha256(weights),
            confidence=policy.confidence,
            match_iou=policy.match_iou,
            images=2,
            labeled_defects=1,
            missed_defects=int(weights == baseline),
            false_positives=0,
            negative_images=1,
            negative_images_with_detections=0,
        ), 12.3

    monkeypatch.setattr(feedback_loop, "measure_holdout", measure)
    policy, comparison = tmp / "policy.yml", tmp / "comparison"
    policy.write_text(
        "dataset_id: fixture\nconfidence: 0.20\nmatch_iou: 0.50\nmax_miss_rate: 0.30\n"
        "max_false_positives_per_image: 0.25\nmax_negative_alert_rate: 0.10\n"
    )
    compare_args = ["feedback", "compare", version, session, baseline, holdout, policy, comparison]
    _example(compare_args)
    assert len(seen) == 2 and seen[0][:2] == seen[1][:2]
    assert seen[0][3:] == seen[1][3:]
    report = json.loads((comparison / "comparison.json").read_bytes())
    assert report["status"] == "needs_human_review"
    assert report["training_run_id"] == training["run_id"]
    assert report["candidate_minus_baseline"]["miss_rate"] == -1.0
    assert report["holdout_sha256"] == feedback_loop.dataset_digest(holdout)
    assert not any(tmp.rglob("approval_decision.json"))

    strict_policy = tmp / "strict-policy.yml"
    strict_policy.write_text(policy.read_text() + "min_labeled_defects: 2\n")
    insufficient = tmp / "insufficient"
    _example([*compare_args[:-2], strict_policy, insufficient], expected=1)
    report = json.loads((insufficient / "comparison.json").read_bytes())
    assert report["status"] == "insufficient_evidence"
    assert report["candidate_minus_baseline"] == {}

    baseline.write_bytes(b"swapped baseline")
    assert "lineage does not match" in _example(compare_args, expected=1)
    baseline.write_bytes(b"mock baseline")
    _image(holdout / "images/test/pos.png", "green")
    assert "duplicates training" in _example(compare_args, expected=1)
    (version / "dataset/data.yaml").write_text("tampered")
    assert "Dataset changed" in _example(compare_args, expected=1)


def test_review_blocks_duplicate_base_image(paths):
    _, _, images, labels, review, version, _, v_args = paths
    _image(images / "positive.png", "red")
    review.unlink()
    _example(["feedback", "queue", v_args[2], images, review])
    _decide(review, labels)
    assert "duplicates a base" in _example(v_args, expected=1)
    assert not version.exists()
