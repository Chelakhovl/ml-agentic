"""Local, reviewed active learning: collect, pin data, train, compare, never promote."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256 as hash_bytes
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentic_mlops.agents.training import TrainingAgent
from agentic_mlops.contracts.monitoring import HardSample
from agentic_mlops.contracts.operating_point import OperatingPointPolicy
from agentic_mlops.contracts.training import (
    TrainingConfig,
    TrainingInput,
    TrainingJobStatus,
    TrainingMode,
)
from agentic_mlops.tools.browser_operating_point import _targets, measure_holdout
from agentic_mlops.tools.browser_training_snapshot import dataset_digest, sha256
from agentic_mlops.tools.operating_point import assess_operating_point

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
HASH_PATTERN = r"^[0-9a-f]{64}$"


class ReviewEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_id: str
    image_sha256: str = Field(pattern=HASH_PATTERN)
    decision: Literal["pending", "positive", "negative", "exclude"]
    label_sha256: str | None = Field(default=None, pattern=HASH_PATTERN)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1]
    monitoring_report_sha256: str = Field(pattern=HASH_PATTERN)
    hard_samples_manifest_sha256: str = Field(pattern=HASH_PATTERN)
    reviewer: str
    entries: list[ReviewEntry]


def _json_bytes(obj: object) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _read_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def _record(path: Path, data: dict, *, id_key: str) -> dict:
    result = {**data, id_key: hash_bytes(_json_bytes(data)).hexdigest()}
    with path.open("xb") as out:
        out.write(_json_bytes(result))
    return result


def _verified_record(path: Path, id_key: str, kind: str) -> dict:
    result = _read_json(path)
    if not isinstance(result, dict):
        raise ValueError(f"{kind} must be a JSON object.")
    identity = result.pop(id_key, None)
    if (
        result.get("schema_version") != 1
        or result.get("kind") != kind
        or identity != hash_bytes(_json_bytes(result)).hexdigest()
    ):
        raise ValueError(f"{kind} record differs from its recorded identity.")
    return {**result, id_key: identity}


def _member(root: Path, rel: str) -> Path:
    p = Path(rel)
    if not rel or "\\" in rel or p.is_absolute() or ".." in p.parts or p.as_posix() != rel:
        raise ValueError(f"Unsafe relative path: {rel!r}")
    path = root
    for component in p.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not supported: {path}")
    if not p.parts or root.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file under {root}: {rel}")
    return path


def _separate(out: Path, *protected: Path) -> None:
    target = out.resolve()
    for path in protected:
        root = path.resolve()
        if target == root or target.is_relative_to(root):
            raise ValueError(f"Output must not be inside input directory: {root}")


@contextmanager
def _new_dir(path: Path) -> Iterator[None]:
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield
    except BaseException:
        shutil.rmtree(path)
        raise


def _monitored_images(monitor_dir: Path, images: Path) -> Review:
    raw_report = _member(monitor_dir, "monitoring_report.json").read_bytes()
    raw_manifest = _member(monitor_dir, "hard_samples_manifest.json").read_bytes()
    report = json.loads(raw_report)
    samples = json.loads(raw_manifest)
    if (
        not isinstance(report, dict)
        or report.get("success") is not True
        or report.get("status") not in {"completed", "alerts_triggered"}
        or not isinstance(samples, list)
        or type(report.get("num_hard_samples")) is not int
        or report["num_hard_samples"] != len(samples)
        or not samples
    ):
        raise ValueError("Expected a successful monitoring report and its nonempty manifest.")
    by_id: dict[str, ReviewEntry] = {}
    for raw_sample in samples:
        sample = HardSample.model_validate(raw_sample)
        path = _member(images, sample.image_id)
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image: {sample.image_id}")
        by_id[sample.image_id] = ReviewEntry(
            image_id=sample.image_id, image_sha256=sha256(path), decision="pending"
        )
    return Review(
        schema_version=1,
        monitoring_report_sha256=hash_bytes(raw_report).hexdigest(),
        hard_samples_manifest_sha256=hash_bytes(raw_manifest).hexdigest(),
        reviewer="",
        entries=sorted(by_id.values(), key=lambda e: e.image_id),
    )


def queue_review(monitor_dir: Path, images: Path, output: Path) -> dict:
    queue = _monitored_images(monitor_dir, images).model_dump(mode="json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as out:
        out.write(_json_bytes(queue))
    return queue


def _yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    return data


def _classes(root: Path, *, training: bool) -> list[str]:
    cfg = _yaml(_member(root, "data.yaml"))
    # Only directory-based, self-contained datasets. No absolute paths, overrides,
    # YAML download hooks or file lists that could bypass the copied training split.
    splits = {"train", "val"} if training else {"test"}
    if training and (cfg.get("test") is not None or (root / "images/test").exists()):
        splits.add("test")
    if (
        (training and cfg.get("path") not in (None, "."))
        or not set(cfg) <= {"path", "train", "val", "test", "names", "nc"}
        or any(
            (training or cfg.get(s) is not None)
            and cfg.get(s) not in {f"images/{s}", f"./images/{s}"}
            for s in splits
        )
        or any(not (root / "images" / s).is_dir() for s in splits)
    ):
        raise ValueError("Expected a self-contained YOLO dataset with standard split directories.")
    names = cfg.get("names")
    if isinstance(names, dict) and set(names) == set(range(len(names))):
        names = [names[i] for i in range(len(names))]
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
        or cfg.get("nc", len(names)) != len(names)
    ):
        raise ValueError("data.yaml must contain nonempty, unique, ordered class names.")
    return names


def _labels_valid(label: Path, classes: list[str]) -> list:
    parsed = _targets(label)
    if any(category >= len(classes) for category, _ in parsed):
        raise ValueError(f"Label has a class outside data.yaml: {label}")
    return parsed


def _yolo_images(root: Path) -> Iterator[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def build_version(
    monitor_dir: Path, images: Path, labels: Path, review_path: Path, base: Path, output: Path
) -> dict:
    queue = _monitored_images(monitor_dir, images)
    review = Review.model_validate(_read_json(review_path))
    expected = {e.image_id: e.image_sha256 for e in queue.entries}
    actual = {e.image_id: e.image_sha256 for e in review.entries}
    has_pending = any(e.decision == "pending" for e in review.entries)
    if (
        not review.reviewer.strip()
        or review.monitoring_report_sha256 != queue.monitoring_report_sha256
        or review.hard_samples_manifest_sha256 != queue.hard_samples_manifest_sha256
        or actual != expected
        or len(actual) != len(review.entries)
        or has_pending
    ):
        raise ValueError("Every monitored image needs one completed review tied to current bytes.")

    if base.is_symlink():
        raise ValueError("Base dataset cannot be a symbolic link.")
    _separate(output, base, images, labels, monitor_dir)
    base_hash = dataset_digest(base)
    base_lineage = base.parent / "dataset-lineage.json"
    parent = (
        _verified_record(base_lineage, "dataset_version", "dataset")
        if (base.name == "dataset" and base_lineage.exists())
        else None
    )
    if parent and base_hash != parent["dataset_sha256"]:
        raise ValueError("Parent dataset changed since versioning.")
    classes = _classes(base, training=True)
    used = {sha256(path) for path in _yolo_images(base)}
    additions = []
    for entry in review.entries:
        if entry.decision == "exclude":
            if entry.label_sha256 is not None:
                raise ValueError(f"Excluded sample has a label hash: {entry.image_id}")
            continue
        if entry.image_sha256 in used:
            raise ValueError(f"Sample duplicates a base or reviewed image: {entry.image_id}")
        used.add(entry.image_sha256)
        image = _member(images, entry.image_id)
        label = _member(labels, Path(entry.image_id).with_suffix(".txt").as_posix())
        has_targets = bool(_labels_valid(label, classes))
        if not re.fullmatch(HASH_PATTERN, entry.label_sha256 or "") or (
            entry.label_sha256 != sha256(label)
        ):
            raise ValueError(f"Label differs from the reviewed bytes: {entry.image_id}")
        if has_targets != (entry.decision == "positive"):
            raise ValueError(f"Label content contradicts the review decision: {entry.image_id}")
        _verify_image(image)
        additions.append((entry, image, label))
    if not additions:
        raise ValueError("No accepted samples. No new dataset version was created.")

    with _new_dir(output):
        out = output / "dataset"
        _copy_dataset(base, out)
        if dataset_digest(out) != base_hash or dataset_digest(base) != base_hash:
            raise ValueError("Base dataset changed during snapshotting.")
        for name, expected_hash in (
            ("monitoring_report.json", review.monitoring_report_sha256),
            ("hard_samples_manifest.json", review.hard_samples_manifest_sha256),
        ):
            captured = output / name
            shutil.copyfile(_member(monitor_dir, name), captured)
            if sha256(captured) != expected_hash:
                raise ValueError("Monitoring artifacts changed while snapshotting.")
        destinations = []
        for entry, image, label in additions:
            name = f"{entry.image_sha256}{image.suffix.lower()}"
            target_image = out / "images" / "train" / "_feedback" / name
            target_label = out / "labels" / "train" / "_feedback" / f"{Path(name).stem}.txt"
            for source, dest, expected_hash in (
                (image, target_image, entry.image_sha256),
                (label, target_label, entry.label_sha256),
            ):
                dest.parent.mkdir(parents=True, exist_ok=True)
                with source.open("rb") as source_file, dest.open("xb") as dest_file:
                    shutil.copyfileobj(source_file, dest_file)
                if sha256(dest) != expected_hash:
                    raise ValueError(f"Reviewed sample changed while copying: {entry.image_id}")
            destinations.append({"image_id": entry.image_id, "train_image": name})
        return _record(
            output / "dataset-lineage.json",
            {
                "schema_version": 1,
                "kind": "dataset",
                "base_dataset_sha256": base_hash,
                "parent_dataset_version": parent["dataset_version"] if parent else None,
                "dataset_sha256": dataset_digest(out),
                "classes": classes,
                "review": review.model_dump(mode="json"),
                "additions": destinations,
            },
            id_key="dataset_version",
        )


def _copy_dataset(source: Path, destination: Path) -> None:
    def ignore_caches(folder: str, names: list[str]) -> list[str]:
        rel = Path(folder).relative_to(source)
        return [n for n in names if n.endswith(".cache") and rel.parts[:1] == ("labels",)]

    shutil.copytree(source, destination, ignore=ignore_caches, symlinks=True)


def _verify_image(path: Path) -> None:
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot decode reviewed image: {path.name}") from exc


def _version(version: Path) -> tuple[dict, Path]:
    data = _verified_record(version / "dataset-lineage.json", "dataset_version", "dataset")
    dataset = version / "dataset"
    if dataset.is_symlink() or dataset_digest(dataset) != data.get("dataset_sha256"):
        raise ValueError("Dataset changed since versioning.")
    return data, dataset


def _weight(path: Path) -> str:
    if path.is_symlink() or path.suffix.lower() != ".pt" or not path.is_file():
        raise ValueError(f"Expected a trusted local .pt checkpoint: {path}")
    return sha256(path)


def train_candidate(
    version: Path, training_config: Path, baseline: Path, baseline_id: str, output: Path
) -> dict:
    data, dataset = _version(version)
    _separate(output, version)
    if not baseline_id.strip():
        raise ValueError("A baseline run or model ID is required.")
    baseline_hash = _weight(baseline)
    config_bytes = training_config.read_bytes()
    raw_cfg = yaml.safe_load(config_bytes)
    if not isinstance(raw_cfg, dict):
        raise ValueError("Expected a training config mapping.")
    cfg = TrainingConfig.model_validate(
        {
            **raw_cfg,
            "model": str(baseline.resolve()),
            "mode": "local_train",
            "project": "yolo",
            "name": "feedback-candidate",
        }
    )

    with _new_dir(output):
        # Ultralytics may reuse or create label caches. Train from a clean,
        # isolated copy so untracked cache files cannot become training inputs.
        with TemporaryDirectory(prefix="train-inputs-", dir=output) as scratch:
            private = Path(scratch).resolve()
            staged = private / "dataset"
            _copy_dataset(dataset, staged)
            if dataset_digest(staged) != data["dataset_sha256"]:
                raise ValueError("Pinned dataset changed while preparing training.")
            checkpoint = private / "baseline.pt"
            shutil.copyfile(baseline, checkpoint)
            if _weight(checkpoint) != baseline_hash:
                raise ValueError("Baseline checkpoint changed while preparing training.")
            job_yaml = private / "data.yaml"
            job_yaml.write_text(
                yaml.safe_dump({**_yaml(staged / "data.yaml"), "path": str(staged)}),
                encoding="utf-8",
            )
            result = TrainingAgent(artifacts_dir=output).run(
                TrainingInput(
                    dataset_path=str(staged),
                    data_yaml_path=str(job_yaml),
                    training_config=cfg.model_copy(update={"model": str(checkpoint)}),
                    workflow_id=f"feedback-{data['dataset_version'][:12]}",
                )
            )
            if dataset_digest(staged) != data["dataset_sha256"]:
                raise ValueError("Staged dataset changed during training.")
            if _weight(checkpoint) != baseline_hash:
                raise ValueError("Staged baseline changed during training.")
        if (
            not result.success
            or result.mode != TrainingMode.LOCAL_TRAIN
            or result.job_status != TrainingJobStatus.COMPLETED
            or not result.job_id
            or not result.best_weights_path
            or Path(result.best_weights_path).resolve() != (output / "best.pt").resolve()
        ):
            raise ValueError(f"No successful local training checkpoint: {result.message}")
        _version(version)
        if _weight(baseline) != baseline_hash:
            raise ValueError("Baseline checkpoint changed while training.")
        return _record(
            output / "training-lineage.json",
            {
                "schema_version": 1,
                "kind": "training",
                "dataset_version": data["dataset_version"],
                "dataset_sha256": data["dataset_sha256"],
                "runner_job_id": result.job_id,
                "baseline_id": baseline_id,
                "baseline_sha256": baseline_hash,
                "candidate_sha256": _weight(output / "best.pt"),
                "training_config_sha256": hash_bytes(config_bytes).hexdigest(),
                "effective_config": cfg.model_dump(mode="json"),
            },
            id_key="run_id",
        )


def compare_run(
    version: Path,
    run: Path,
    baseline: Path,
    holdout: Path,
    policy_path: Path,
    output: Path,
    *,
    imgsz: int,
) -> dict:
    data, dataset = _version(version)
    _separate(output, version, run, holdout)
    training = _verified_record(run / "training-lineage.json", "run_id", "training")
    candidate = run / "best.pt"
    if (
        training.get("dataset_version") != data["dataset_version"]
        or training.get("dataset_sha256") != data["dataset_sha256"]
        or training.get("candidate_sha256") != _weight(candidate)
        or training.get("baseline_sha256") != _weight(baseline)
    ):
        raise ValueError("Training lineage does not match the supplied dataset and weights.")
    if holdout.is_symlink() or holdout.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Holdout must be independent of the training dataset.")
    holdout_hash = dataset_digest(holdout)
    classes = _classes(holdout, training=False)
    if classes != data["classes"]:
        raise ValueError("Holdout class ordering differs from the training dataset.")
    holdout_images = sorted(_yolo_images(holdout / "images/test"))
    if not holdout_images:
        raise ValueError("Holdout images/test is empty.")
    seen = {sha256(image) for image in _yolo_images(dataset)}
    for image in holdout_images:
        digest = sha256(image)
        if digest in seen:
            raise ValueError("A holdout image duplicates training data or another holdout image.")
        seen.add(digest)
        relative = image.relative_to(holdout / "images/test").with_suffix(".txt")
        _labels_valid(_member(holdout / "labels/test", relative.as_posix()), classes)
    raw_policy = policy_path.read_bytes()
    policy = OperatingPointPolicy.model_validate(yaml.safe_load(raw_policy))

    with _new_dir(output):
        outcomes = {}
        for name, weights in (("baseline", baseline), ("candidate", candidate)):
            report, latency = measure_holdout(
                holdout, dataset, weights, policy, imgsz=imgsz, expected_classes=classes
            )
            evidence_path = output / f"{name}-operating-point.json"
            evidence_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            outcome = assess_operating_point(policy, str(evidence_path), str(weights))
            outcomes[name] = {
                "model_sha256": report.model_sha256,
                "p95_cpu_ms": latency,
                "observations": report.model_dump(mode="json"),
                "rates": {
                    "miss_rate": report.missed_defects / report.labeled_defects
                    if report.labeled_defects
                    else None,
                    "false_positives_per_image": report.false_positives / report.images,
                    "negative_alert_rate": report.negative_images_with_detections
                    / report.negative_images
                    if report.negative_images
                    else None,
                },
                "missing": outcome.missing,
                "passed": outcome.passed,
                "failed": outcome.failed,
            }
        _version(version)
        if (
            dataset_digest(holdout) != holdout_hash
            or outcomes["baseline"]["model_sha256"] != training["baseline_sha256"]
            or outcomes["candidate"]["model_sha256"] != training["candidate_sha256"]
            or _weight(candidate) != training["candidate_sha256"]
            or _weight(baseline) != training["baseline_sha256"]
        ):
            raise ValueError("Holdout or model weights changed during comparison.")
        delta = {}
        status = "insufficient_evidence"
        if not any(result["missing"] for result in outcomes.values()):
            delta = {
                key: outcomes["candidate"]["rates"][key] - outcomes["baseline"]["rates"][key]
                for key in outcomes["candidate"]["rates"]
            }
            status = "policy_failed" if outcomes["candidate"]["failed"] else "needs_human_review"
        return _record(
            output / "comparison.json",
            {
                "schema_version": 1,
                "kind": "comparison",
                "dataset_version": data["dataset_version"],
                "dataset_sha256": data["dataset_sha256"],
                "training_run_id": training["run_id"],
                "baseline_id": training["baseline_id"],
                "holdout_sha256": holdout_hash,
                "policy_sha256": hash_bytes(raw_policy).hexdigest(),
                "policy": policy.model_dump(mode="json"),
                "imgsz": imgsz,
                "models": outcomes,
                "candidate_minus_baseline": delta,
                "status": status,
            },
            id_key="comparison_id",
        )
