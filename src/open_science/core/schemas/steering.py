"""Shared next-round inputs and their measured candidate context."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from open_science.core.schemas.artifact import Artifact
from open_science.core.schemas.common import (
    DERIVATION_VERSION,
    Contract,
    Fidelity,
    Identifier,
    LongText,
    ShortText,
)
from open_science.core.schemas.evaluation import Metric, ValidityFlag
from open_science.core.schemas.failure import FailureRecord
from open_science.core.schemas.feedback import Feedback, Insight
from open_science.core.schemas.inputs import ResearchInputs
from open_science.core.schemas.method_context import MethodContext


class ImprovementRequest(Contract):
    """Module 3's research direction, not a finalized Idea or coding instruction."""

    goal: ShortText
    rationale: LongText = ""
    questions: tuple[ShortText, ...] = ()


class CandidateEvidence(Contract):
    """Complete source facts; prompt selection and text limits belong to modules."""

    candidate_id: Identifier
    problem_id: Identifier
    idea_id: Identifier | None
    idea_sketch: ShortText
    artifact: Artifact
    evaluation_id: Identifier
    trace_ref: Identifier
    execution_details: LongText = ""
    evaluator_id: Identifier
    evaluator_version: Identifier
    fidelity_level: Fidelity
    instance_set_digest: Identifier
    metrics: tuple[Metric, ...]
    validity_flags: tuple[ValidityFlag, ...]
    feedback_ids: tuple[Identifier, ...] = ()
    insights: tuple[Insight, ...] = ()
    evaluator_artifacts: dict[str, JsonValue] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def omit_empty_artifacts(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.evaluator_artifacts:
            data.pop("evaluator_artifacts", None)
        return data


class ImprovementContext(Contract):
    """Evidence-backed Module 3 -> Module 1 handoff, also available to Module 2."""

    problem_id: Identifier
    source_candidate_id: Identifier
    request: ImprovementRequest | None = None
    generation_guidance: str = ""
    parent_candidate_ids: tuple[Identifier, ...] = ()
    context_candidate_ids: tuple[Identifier, ...] = ()
    evidence: tuple[CandidateEvidence, ...]
    # A derivation from another host version is audited structurally, not by
    # byte-identical recomputation.
    derivation_version: Identifier = DERIVATION_VERSION

    method_context: MethodContext | None = None

    @property
    def source_feedback_ids(self) -> tuple[Identifier, ...]:
        return tuple(
            dict.fromkeys(fid for item in self.evidence for fid in item.feedback_ids)
        )

    @model_validator(mode="after")
    def grounded_sources(self) -> Self:
        references = self.parent_candidate_ids + self.context_candidate_ids
        ids = [item.candidate_id for item in self.evidence]
        if len(set(references)) != len(references) or len(set(ids)) != len(ids):
            raise ValueError("duplicate improvement source")
        if not set(references + (self.source_candidate_id,)) <= set(ids):
            raise ValueError("missing improvement evidence")
        if any(item.problem_id != self.problem_id for item in self.evidence):
            raise ValueError("improvement evidence belongs to another problem")
        if self.method_context is not None:
            generation = self.method_context
            if generation.problem_id != self.problem_id:
                raise ValueError("generation belongs to another problem")
            if not set(generation.source_ids) <= set(ids):
                raise ValueError(
                    "method context refers to missing improvement evidence"
                )
        return self


class IdeaBatchRequest(Contract):
    min_ideas: Annotated[int, Field(ge=1, le=16)] = 1
    max_ideas: Annotated[int, Field(ge=1, le=16)] = 1

    @model_validator(mode="after")
    def ordered_bounds(self) -> Self:
        if self.min_ideas > self.max_ideas:
            raise ValueError("minimum Idea count exceeds maximum")
        return self


class SteeringContext(Contract):
    evaluation_context: dict[str, JsonValue] = Field(default_factory=dict)
    research_inputs: ResearchInputs = ResearchInputs()
    latest_result_candidate_id: Identifier | None = None
    failures: tuple[FailureRecord, ...] = ()
    feedbacks: tuple[Feedback, ...] = ()
    improvement_context: ImprovementContext | None = None
    action_goal: ShortText | None = None
    idea_batch: IdeaBatchRequest = IdeaBatchRequest()

    @model_serializer(mode="wrap")
    def omit_absent_action_goal(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.action_goal is None:
            data.pop("action_goal", None)
        if self.idea_batch == IdeaBatchRequest():
            data.pop("idea_batch", None)
        if not self.evaluation_context:
            data.pop("evaluation_context", None)
        return data

    @property
    def source_feedback_ids(self) -> tuple[Identifier, ...]:
        return tuple(feedback.id for feedback in self.feedbacks)
