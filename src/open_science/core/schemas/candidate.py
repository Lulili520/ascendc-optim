"""Aggregate candidate: idea, implementation, evaluation, feedback, receipts."""

from typing import Self

from pydantic import model_validator

from open_science.core.schemas.common import Contract, Identifier, ShortText
from open_science.core.schemas.evaluation import Evaluation
from open_science.core.schemas.feedback import Feedback
from open_science.core.schemas.implementation import Implementation, Lineage


class Candidate(Contract):
    candidate_id: Identifier
    problem_id: Identifier
    idea_id: Identifier | None
    seed_id: Identifier | None = None
    idea_sketch: ShortText
    implementation: Implementation
    evaluation: Evaluation
    feedbacks: tuple[Feedback, ...]
    lineage: Lineage
    # Receipts are authoritative; amounts are recomputed from stored CostEvents.
    cost_event_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def origin(self) -> Self:
        if (self.idea_id is None) == (self.seed_id is None):
            raise ValueError("candidate requires exactly one of idea_id or seed_id")
        if self.implementation.idea_id != self.idea_id:
            raise ValueError("candidate implementation uses a different idea")
        return self
