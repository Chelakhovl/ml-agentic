"""Pydantic contract for GitHub Actions CI/CD trigger configuration."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GithubActionsConfig(BaseModel):
    """Configuration for triggering a GitHub Actions workflow dispatch.

    Only the verified staging release_ready event can dispatch. The bundled
    receiver additionally requires an exact trusted bundle_run_id.

    Token requirements: the PAT (or Actions-generated ``GITHUB_TOKEN``) needs
    the ``actions:write`` permission on the target repo.  Store the token in
    ``GITHUB_ACTIONS_TOKEN`` env var or pass it at runtime — never commit it.
    """

    enabled: bool = True

    # GitHub PAT with actions:write scope.  Read from GITHUB_ACTIONS_TOKEN if
    # not set here (the field is optional so the contract can be constructed
    # from a YAML that omits it and falls back to the env var at call time).
    token: str = ""

    # Target repository (owner and repo name, e.g. "myorg" / "ml-pipeline").
    owner: str
    repo: str

    # Workflow to dispatch — may be the filename (e.g. "mlops-deploy.yml") or
    # the workflow ID (an integer) as a string.
    workflow_file: str = "mlops-deploy.yml"

    # Branch, tag, or SHA to run the dispatched workflow on.
    ref: str = "main"

    # Legacy workflow_completed configs intentionally stop dispatching.
    trigger_on: list[str] = Field(default_factory=lambda: ["release_ready"])

    # Receiver-specific inputs; release identity and target cannot be overridden.
    extra_inputs: dict[str, str] = Field(default_factory=dict)
