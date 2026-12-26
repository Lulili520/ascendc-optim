"""Per-attempt execution history: what ran, what it cost, and how it ended."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from open_science.core.schemas.common import Identifier, Record
from open_science.core.schemas.failure import FailureRecord


class Attempt(Record):
    """One implementation/evaluation attempt inside a candidate's result.

    Failed attempts stay in the history when a later attempt succeeds, so a
    repaired candidate keeps the evidence of what went wrong.
    """

    candidate_id: Identifier
    index: Annotated[int, Field(ge=0)]
    status: Literal["completed", "failed"]
    failure: FailureRecord | None = None
    implementation_ids: tuple[Identifier, ...] = ()
    evaluation_ids: tuple[Identifier, ...] = ()
    cost_event_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def failure_matches_status(self) -> Self:
        for references in (
            self.implementation_ids,
            self.evaluation_ids,
            self.cost_event_ids,
        ):
            if len(set(references)) != len(references):
                raise ValueError("duplicate attempt reference")
        if self.status == "completed" and (
            not self.implementation_ids or not self.evaluation_ids
        ):
            raise ValueError(
                "completed attempt requires implementations and evaluations"
            )
        if self.status == "failed" and self.failure is None:
            raise ValueError("failed attempt requires a failure record")
        if self.status == "completed" and self.failure is not None:
            raise ValueError("completed attempt cannot carry a failure record")
        if self.failure is not None and (
            self.failure.candidate_id != self.candidate_id
            or self.failure.attempt != self.index
        ):
            raise ValueError("failure record belongs to a different attempt")
        return self
