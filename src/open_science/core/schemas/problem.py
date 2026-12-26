"""Problem and evaluation contracts for source patches."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from open_science.core.schemas.artifact import ArtifactKind
from open_science.core.schemas.common import (
    Contract,
    Fidelity,
    Identifier,
    NonNegative,
    ShortText,
    TaskTypeId,
)


class CodebaseExtensionProfile(Contract):
    kind: Literal["codebase_extension"] = "codebase_extension"
    repo_ref: Identifier
    base_digest: Identifier
    test_split: Identifier = "dev"
    replication_tolerance: NonNegative = 0.0


class Problem(Contract):
    id: Identifier
    task_type: TaskTypeId
    description: ShortText
    task_profile: CodebaseExtensionProfile


class TaskTypeSpec(Contract):
    name: TaskTypeId
    artifact_kind: ArtifactKind
    terminal_fidelity: Fidelity
    supported_fidelities: tuple[Fidelity, ...]
    required_flags: tuple[str, ...]
    evaluator_id: Identifier
    evaluator_version: Identifier
    primary_metric: Identifier
    direction: Literal["maximize", "minimize"] = "maximize"

    @model_validator(mode="after")
    def validate_task_spec(self) -> Self:
        if self.terminal_fidelity not in self.supported_fidelities:
            raise ValueError("terminal fidelity must be supported")
        if not self.required_flags or len(set(self.required_flags)) != len(
            self.required_flags
        ):
            raise ValueError("required flags must be nonempty and unique")
        return self
