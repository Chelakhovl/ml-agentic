"""Dispatch the verified release_ready event to a staging receiver."""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING

from pydantic import ValidationError

from agentic_mlops.contracts.release import ReleaseCandidate

if TYPE_CHECKING:
    from agentic_mlops.contracts.github_actions import GithubActionsConfig

logger = logging.getLogger(__name__)

# GitHub REST API base URL; override in tests via GITHUB_API_BASE_URL env var.
_GITHUB_API_BASE = "https://api.github.com"


class GithubActionsClient:
    """Deliver immutable release identity; never send evidence paths or credentials."""

    def __init__(self, config: GithubActionsConfig) -> None:
        self._config = config

    def trigger(self, event_name: str, payload: dict) -> None:
        """Fire a workflow_dispatch if *event_name* is in ``trigger_on``.

        Never raises — logs a warning on any failure.
        """
        if not self._config.enabled:
            return
        if event_name != "release_ready" or event_name not in self._config.trigger_on:
            return
        try:
            candidate = ReleaseCandidate.model_validate(payload)
        except ValidationError:
            logger.warning("Refusing workflow dispatch without verified release identity")
            return
        token = self._config.token or os.environ.get("GITHUB_ACTIONS_TOKEN", "")
        if not token:
            logger.warning(
                "GithubActionsClient: no token configured — "
                "set GithubActionsConfig.token or GITHUB_ACTIONS_TOKEN env var"
            )
            return
        try:
            self._dispatch(candidate, token)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GitHub Actions workflow_dispatch failed: %s", exc)

    # ------------------------------------------------------------------

    def _dispatch(self, candidate: ReleaseCandidate, token: str) -> None:
        import urllib.request  # noqa: PLC0415

        cfg = self._config
        inputs = {key: str(value) for key, value in candidate.model_dump().items()}
        inputs["mlops_workflow_id"] = inputs.pop("workflow_id")
        if inputs.keys() & cfg.extra_inputs.keys():
            raise ValueError("extra_inputs must not override release identity")
        inputs.update(cfg.extra_inputs)
        if cfg.workflow_file == "mlops-deploy.yml":
            bundle_run_id = inputs.get("bundle_run_id", "")
            if not bundle_run_id.isdecimal() or not bundle_run_id.isascii():
                raise ValueError("bundled staging workflow requires a trusted bundle_run_id")

        api_base = os.environ.get("GITHUB_API_BASE_URL", _GITHUB_API_BASE).rstrip("/")
        url = (
            f"{api_base}/repos/{cfg.owner}/{cfg.repo}"
            f"/actions/workflows/{cfg.workflow_file}/dispatches"
        )
        body = json.dumps({"ref": cfg.ref, "inputs": inputs}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json; charset=utf-8",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310
            status_code = resp.status
            if status_code not in (200, 204):
                logger.warning(
                    "GitHub Actions dispatch returned HTTP %s for %s/%s",
                    status_code,
                    cfg.owner,
                    cfg.repo,
                )
            else:
                logger.info(
                    "GitHub Actions workflow dispatched: %s/%s @ %s (workflow_id=%s)",
                    cfg.owner,
                    cfg.repo,
                    cfg.ref,
                    candidate.workflow_id,
                )


class FakeGithubActionsClient:
    """In-memory test double. Records every trigger() call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def trigger(self, event_name: str, payload: dict) -> None:
        self.calls.append((event_name, dict(payload)))
