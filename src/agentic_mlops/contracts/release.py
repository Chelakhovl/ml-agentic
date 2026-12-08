"""Identity of a release candidate verified by the pipeline (not authorization for production)."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ReleaseCandidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    workflow_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    model_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    model_version: int = Field(gt=0, strict=True)
    registry_backend: Literal["local"] = "local"  # remote registered bytes not yet verified
    weights_sha256: Sha256
    evaluation_sha256: Sha256
    decision_sha256: Sha256
    approval_sha256: Sha256
    target: Literal["staging"] = "staging"
