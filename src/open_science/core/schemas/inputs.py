"""Public research materials, separate from the task and evaluator-private data."""

from typing import Literal, Self

from pydantic import model_validator

from open_science.core.schemas.artifact import Artifact
from open_science.core.schemas.common import Contract, Identifier


class SourceRef(Contract):
    kind: Literal[
        "benchmark", "paper", "document", "candidate", "idea", "archive_entry"
    ]
    locator: Identifier
    digest: Identifier | None = None


class SeedArtifact(Contract):
    seed_id: Identifier
    artifact: Artifact
    provenance: SourceRef


class ResearchInputs(Contract):
    seeds: tuple[SeedArtifact, ...] = ()
    reference_materials: tuple[SourceRef, ...] = ()

    @model_validator(mode="after")
    def unique_seeds(self) -> Self:
        if len({seed.seed_id for seed in self.seeds}) != len(self.seeds):
            raise ValueError("duplicate seed ID")
        return self
