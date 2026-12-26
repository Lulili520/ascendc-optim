"""Feedback records: insights, next steps, and their module drafts."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from open_science.core.schemas.common import (
    Contract,
    Identifier,
    Locus,
    Producer,
    Record,
    ShortText,
)


class InsightRef(Contract):
    """An insight cites this candidate's own measurements, never prior drafts."""

    kind: Literal["trace", "evaluation"]
    record_id: Identifier
    metric: Identifier | None = None

    @model_validator(mode="after")
    def metric_requires_evaluation(self) -> Self:
        if self.metric is not None and self.kind != "evaluation":
            raise ValueError("metric evidence must reference an evaluation")
        return self


class Insight(Record):
    kind: Literal["limitation", "opportunity"]
    locus: Locus
    target: ShortText
    text: ShortText
    evidence_refs: Annotated[tuple[InsightRef, ...], Field(min_length=1)]
    actionable: bool = True


class NextStep(Contract):
    text: ShortText
    insight_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]


class Feedback(Record):
    candidate_id: Identifier
    attribution: Locus
    insights: tuple[Insight, ...]
    next_steps: tuple[NextStep, ...]
    ablation_results: tuple[str, ...] = ()
    producer: Producer = Producer()

    @property
    def mode(self) -> Literal["mock", "real"]:
        return self.producer.mode

    @model_validator(mode="after")
    def referenced_insights_exist(self) -> Self:
        known = {item.id for item in self.insights}
        if any(not set(step.insight_ids) <= known for step in self.next_steps):
            raise ValueError("next step references an unknown insight")
        return self
