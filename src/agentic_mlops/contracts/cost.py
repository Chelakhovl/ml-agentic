"""Pydantic contracts for cost tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, Field


class ComputePricing(BaseModel):
    """Explicit hourly compute estimates by VM size or cluster name.

    Rates must match the workflow's recorded compute type. They represent the
    operator's chosen currency/rate and are not Azure billing data.
    """

    rates: dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        default_factory=dict
    )
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ComputePricing:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.model_validate(data)

    def rate_for(self, compute_type: str) -> float | None:
        """Return configured hourly rate, or None when it is unknown."""
        return self.rates.get(compute_type)


class CostEntry(BaseModel):
    """Cost record for one pipeline step."""

    step: str
    # Runner mode used: fake | local-yolo | azure-ml | azure-ml-pipeline | docker | aks
    runner: str
    # Azure ML instance type or cluster name, or "local" / "fake" for non-cloud.
    compute_type: str
    instance_count: int | None = Field(default=None, gt=0)
    duration_seconds: float | None = None
    hourly_rate: float | None = None
    estimated_cost: float | None = None
    estimate_status: str = "unknown"
    estimate_reason: str | None = None
    currency: str = "USD"
    notes: str = ""


class CostSummary(BaseModel):
    """Aggregated cost summary for a workflow run."""

    workflow_id: str
    total_cost: float | None = None
    known_subtotal: float | None = None
    unknown_entries: int = 0
    estimate_only: bool = True
    coverage: str = "Tracked job compute only; excludes Azure billed usage and other charges."
    currency: str
    entries: list[CostEntry] = Field(default_factory=list)
    generated_at: str = ""
