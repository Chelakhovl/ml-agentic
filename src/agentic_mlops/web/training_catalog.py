"""Server-owned dataset profiles used by the dashboard and its run snapshots."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, TypeAdapter

from agentic_mlops.contracts.browser_training import BrowserTrainingSnapshot
from agentic_mlops.contracts.evaluation import EvaluationConfig
from agentic_mlops.contracts.training import TrainingConfig
from agentic_mlops.tools.browser_training_snapshot import dataset_digest, sha256
from agentic_mlops.workflows.policies import PromotionPolicy


class TrainingProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_path: Path
    data_yaml: Path
    training_config: Path
    promotion_policy: Path
    dataset_version: str | None = None
    evaluation_config: Path | None = None
    operating_point_report: Path | None = None
    operating_point_dataset: Path | None = None

    def validate_dataset_yaml(self) -> None:
        """Only permit YOLO split directories within the pinned local dataset."""
        data = yaml.safe_load(self.data_yaml.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("YOLO dataset YAML must be a mapping.")
        if not any(name in data for name in ("train", "val", "test")):
            # The ordinary validation step gives a useful error for an empty file.
            return
        root = self.dataset_path
        base = data.get("path")
        if base is None:
            if self.data_yaml.parent != root:
                raise ValueError("Set an absolute dataset root in data.yaml.")
        elif (
            not isinstance(base, str)
            or not Path(base).is_absolute()
            or Path(base).resolve() != root
        ):
            raise ValueError("data.yaml path must match the absolute dataset root.")
        for split in ("train", "val", "test"):
            raw = data.get(split)
            if raw in (None, ""):
                continue
            paths = raw if isinstance(raw, list) else [raw]
            for part in paths:
                if not isinstance(part, str):
                    raise ValueError("Dataset split must be a directory inside the dataset root.")
                target = (root / part).resolve()
                if not target.is_relative_to(root) or not target.is_dir():
                    raise ValueError("Dataset split must be a directory inside the dataset root.")

    def snapshot(self, name: str) -> BrowserTrainingSnapshot:
        self.validate_dataset_yaml()
        identity = dataset_digest(self.dataset_path)
        files = [
            self.data_yaml,
            self.training_config,
            self.promotion_policy,
            self.evaluation_config,
            self.operating_point_report,
        ]
        # Only absolute local checkpoint paths are independent of the two processes' cwd.
        model = Path(TrainingConfig.from_yaml(self.training_config).model)
        pinned = model.is_absolute() and model.is_file()
        if pinned:
            files.append(model)
        return BrowserTrainingSnapshot(
            profile=name,
            dataset_version=self.dataset_version or identity[:12],
            dataset_sha256=identity,
            dataset_path=str(self.dataset_path),
            file_hashes={str(p): sha256(p) for p in files if p is not None},
            holdout_path=str(self.operating_point_dataset)
            if self.operating_point_dataset
            else None,
            holdout_sha256=(
                dataset_digest(self.operating_point_dataset)
                if self.operating_point_dataset
                else None
            ),
            checkpoint_is_pinned=pinned,
        )


def load_catalog(path: Path) -> dict[str, TrainingProfile]:
    path = path.resolve()
    catalog = TypeAdapter(dict[str, TrainingProfile]).validate_python(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )
    if not catalog:
        raise ValueError("Training catalog must contain at least one profile.")
    for name, profile in catalog.items():
        fields = {
            key: (path.parent / value).resolve() if isinstance(value, Path) else value
            for key, value in profile.model_dump().items()
        }
        profile = TrainingProfile.model_validate(fields)
        required = (profile.data_yaml, profile.training_config, profile.promotion_policy)
        optional = (profile.evaluation_config, profile.operating_point_report)
        if (
            not profile.dataset_path.is_dir()
            or not all(p.is_file() for p in required)
            or not all(p is None or p.is_file() for p in optional)
        ):
            raise ValueError(f"Training profile {name!r} references missing local files.")
        TrainingConfig.from_yaml(profile.training_config)
        PromotionPolicy.from_yaml(profile.promotion_policy)
        config = (
            EvaluationConfig.from_yaml(profile.evaluation_config)
            if (profile.evaluation_config)
            else None
        )
        evidence = profile.operating_point_report or profile.operating_point_dataset
        if profile.operating_point_report and profile.operating_point_dataset:
            raise ValueError("Choose one operating-point evidence source per profile.")
        if evidence and (config is None or not config.operating_point):
            raise ValueError("An operating-point evidence source requires its matching policy.")
        if config and config.operating_point and evidence is None:
            raise ValueError("An operating-point policy requires a held-out dataset or report.")
        holdout = profile.operating_point_dataset
        if holdout and (
            not holdout.is_dir()
            or holdout.is_relative_to(profile.dataset_path)
            or profile.dataset_path.is_relative_to(holdout)
        ):
            raise ValueError("Use a separate local operating-point holdout directory.")
        profile.validate_dataset_yaml()
        catalog[name] = profile
    return catalog
