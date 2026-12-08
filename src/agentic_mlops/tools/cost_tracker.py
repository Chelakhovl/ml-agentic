"""CostTracker — accumulates per-step cost estimates for a workflow run.

Lightweight; no Azure SDK dependency.  Cost estimates are based on:
  - duration (parsed from ISO-format started_at / completed_at strings)
  - hourly rate for the compute type (ComputePricing)
  - instance count

Only operator-supplied rates and recorded job evidence are used. Missing
evidence leaves the estimate unknown rather than recording zero.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_mlops.contracts.cost import ComputePricing, CostEntry, CostSummary
from agentic_mlops.observability.logging import get_logger

logger = get_logger(__name__)


def _parse_duration(started_at: str | None, completed_at: str | None) -> float | None:
    if not started_at or not completed_at:
        return None
    try:
        t0 = datetime.fromisoformat(started_at)
        t1 = datetime.fromisoformat(completed_at)
        if t0.utcoffset() is None or t1.utcoffset() is None:
            return None
        seconds = (t1 - t0).total_seconds()
        return seconds if seconds >= 0 else None
    except (ValueError, TypeError):
        return None


class CostTracker:
    """Accumulates CostEntry records and writes a JSON cost summary."""

    def __init__(self, pricing: ComputePricing | None = None) -> None:
        self._pricing = pricing or ComputePricing()
        self._entries: list[CostEntry] = []

    def record(
        self,
        step: str,
        runner: str,
        *,
        compute_type: str = "fake",
        instance_count: int | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        notes: str = "",
    ) -> CostEntry:
        """Record cost for one completed step and return the entry."""
        duration = _parse_duration(started_at, completed_at)
        hourly_rate = self._pricing.rate_for(compute_type)
        instances = (
            instance_count
            if isinstance(instance_count, int)
            and not isinstance(instance_count, bool)
            and instance_count > 0
            else None
        )
        cost: float | None = None
        status, reason = "unknown", None
        if runner in {"local", "local-yolo", "fake"}:
            status, cost = "not_cloud_compute", 0.0
            hourly_rate = None
        elif runner not in {"azure-ml", "azure-ml-pipeline"}:
            reason = "Azure runner identity was not recorded."
        elif hourly_rate is None:
            reason = "No hourly rate configured for this compute type."
        elif duration is None:
            reason = "Valid timezone-aware remote job timestamps were not recorded."
        elif instances is None:
            reason = "Remote job instance count was not recorded."
        elif duration == 0:
            reason = "Remote job timestamps have no measurable duration."
        else:
            status = "estimated"
            cost = round((duration / 3600.0) * hourly_rate * instances, 6)

        entry = CostEntry(
            step=step,
            runner=runner,
            compute_type=compute_type,
            instance_count=instances,
            duration_seconds=duration,
            hourly_rate=hourly_rate,
            estimated_cost=cost,
            estimate_status=status,
            estimate_reason=reason,
            currency=self._pricing.currency,
            notes=notes,
        )
        self._entries.append(entry)
        logger.debug(
            "Cost recorded",
            extra={"step": step, "cost": cost, "currency": self._pricing.currency},
        )
        return entry

    @property
    def entries(self) -> list[CostEntry]:
        return list(self._entries)

    def summary(self, workflow_id: str) -> CostSummary:
        known = [e.estimated_cost for e in self._entries if e.estimated_cost is not None]
        subtotal = round(sum(known), 6) if known else None
        unknown = len(self._entries) - len(known)
        return CostSummary(
            workflow_id=workflow_id,
            total_cost=subtotal if unknown == 0 else None,
            known_subtotal=subtotal,
            unknown_entries=unknown,
            currency=self._pricing.currency,
            entries=list(self._entries),
            generated_at=datetime.now(tz=UTC).isoformat(),
        )

    def write_report(self, workflow_id: str, output_dir: Path) -> Path:
        """Serialise the cost summary to ``output_dir/cost_summary.json``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = self.summary(workflow_id).model_dump()
        path = output_dir / "cost_summary.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def record_tracked_job(tracker: CostTracker, step: str, output: Mapping[str, Any]) -> None:
    """Record persisted job evidence; never infer cloud cost from local workflow duration."""
    if not output or output.get("skipped"):
        return
    tracker.record(
        step=step,
        runner=output.get("runner") or "unknown",
        compute_type=output.get("compute_type") or "unknown",
        instance_count=output.get("instance_count"),
        started_at=output.get("started_at"),
        completed_at=output.get("completed_at"),
    )


class FakeCostTracker:
    """In-memory test double for CostTracker.

    Exposes the same public API without estimating cost.
    Recorded calls are stored in ``self.recorded`` for assertions.
    """

    def __init__(self) -> None:
        self.recorded: list[dict] = []
        self._entries: list[CostEntry] = []

    def record(
        self,
        step: str,
        runner: str,
        *,
        compute_type: str = "fake",
        instance_count: int | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        notes: str = "",
    ) -> CostEntry:
        self.recorded.append(
            dict(
                step=step,
                runner=runner,
                compute_type=compute_type,
                instance_count=instance_count,
                started_at=started_at,
                completed_at=completed_at,
                notes=notes,
            )
        )
        entry = CostEntry(
            step=step,
            runner=runner,
            compute_type=compute_type,
            instance_count=instance_count,
        )
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> list[CostEntry]:
        return list(self._entries)

    def summary(self, workflow_id: str) -> CostSummary:
        return CostSummary(
            workflow_id=workflow_id,
            total_cost=None,
            unknown_entries=len(self._entries),
            currency="USD",
            entries=list(self._entries),
            generated_at=datetime.now(tz=UTC).isoformat(),
        )

    def write_report(self, workflow_id: str, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "cost_summary.json"
        path.write_text(
            json.dumps(self.summary(workflow_id).model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path
