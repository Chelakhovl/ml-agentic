"""Frozen inputs for a single-host dashboard training job."""

from pydantic import BaseModel


class BrowserTrainingSnapshot(BaseModel):
    profile: str
    dataset_version: str
    dataset_sha256: str
    dataset_path: str
    file_hashes: dict[str, str]
    holdout_path: str | None = None
    holdout_sha256: str | None = None
    checkpoint_is_pinned: bool = False
    replay_of: str | None = None
