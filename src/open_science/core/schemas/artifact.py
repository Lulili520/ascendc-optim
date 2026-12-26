"""Source patch bound to an immutable AscendC baseline."""

from __future__ import annotations

from typing import Literal

from open_science.core.schemas.common import Contract, DiffText, Identifier


class Patch(Contract):
    kind: Literal["patch"] = "patch"
    repo_ref: Identifier
    base_digest: Identifier
    diff: DiffText


Artifact = Patch
ArtifactKind = Literal["patch"]
