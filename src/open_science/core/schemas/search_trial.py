"""A search-visible execution attempt, including failed experiments."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from open_science.core.schemas.common import Identifier, Record


class SearchTrial(Record):
    run_id: Identifier
    round_index: Annotated[int, Field(ge=0)]
    operation_id: Identifier
    candidate_id: Identifier
    parent_ids: tuple[Identifier, ...] = ()
    status: Literal["measured", "failed"]
    evaluation_id: Identifier | None = None
    failure_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def coherent_outcome(self) -> Self:
        if self.status == "measured" and self.evaluation_id is None:
            raise ValueError("measured trial needs an evaluation")
        if self.status == "failed" and self.evaluation_id is not None:
            raise ValueError("failed trial cannot select an evaluation")
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("duplicate trial parent")
        if len(set(self.failure_ids)) != len(self.failure_ids):
            raise ValueError("duplicate trial failure")
        return self
