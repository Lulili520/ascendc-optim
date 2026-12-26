"""Formal ideas and module-generated proposals."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from open_science.core.cost import ResourceUsage
from open_science.core.schemas.artifact import Artifact
from open_science.core.schemas.common import (
    Contract,
    Finite,
    Identifier,
    Producer,
    Record,
    ShortText,
)
from open_science.core.schemas.extensions import ModuleExtension, validate_extensions
from open_science.core.schemas.inputs import SourceRef


class Idea(Record):
    problem_id: Identifier
    idea_sketch: ShortText
    implementation_instructions: ShortText
    inspiration_sources: tuple[SourceRef, ...] = ()
    novelty_score: Finite | None = None
    extensions: tuple[ModuleExtension, ...] = ()
    version: Annotated[int, Field(ge=1)] = 1
    producer: Producer = Producer()
    prompt_feedback_ids: tuple[Identifier, ...] | None = None
    used_feedback_ids: tuple[Identifier, ...] = ()

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        value: dict[str, Any] = handler(self)
        if self.prompt_feedback_ids is None:
            value.pop("prompt_feedback_ids", None)
        if not self.used_feedback_ids:
            value.pop("used_feedback_ids", None)
        return value

    @property
    def mode(self) -> Literal["mock", "real"]:
        return self.producer.mode

    @model_validator(mode="after")
    def valid_extensions(self) -> Self:
        validate_extensions(self.extensions)
        return self


class IdeaDraft(Contract):
    idea_sketch: ShortText
    implementation_instructions: ShortText
    usage: ResourceUsage = ResourceUsage()
    extensions: tuple[ModuleExtension, ...] = ()
    used_feedback_ids: tuple[Identifier, ...] = ()
    # None means the method does not expose its prompt window; () means empty.
    prompt_feedback_ids: tuple[Identifier, ...] | None = None

    @model_validator(mode="after")
    def valid_extensions(self) -> Self:
        validate_extensions(self.extensions)
        return self


class IdeaBatch(Contract):
    """One Module 1 invocation may produce several independently usable Ideas."""

    ideas: Annotated[tuple[IdeaDraft, ...], Field(min_length=1, max_length=16)]
    usage: ResourceUsage = ResourceUsage()

    @model_validator(mode="after")
    def batch_owns_usage(self) -> Self:
        if any(idea.usage != ResourceUsage() for idea in self.ideas):
            raise ValueError("Idea usage belongs to the batch invocation")
        return self


class IdeaBatchRecord(Record):
    """Durable association between one Module 1 call and its frozen Ideas."""

    operation_id: Identifier
    problem_id: Identifier
    idea_ids: Annotated[tuple[Identifier, ...], Field(min_length=1, max_length=16)]
    selected_idea_id: Identifier

    @model_validator(mode="after")
    def valid_selection(self) -> Self:
        if len(set(self.idea_ids)) != len(self.idea_ids):
            raise ValueError("batch contains duplicate Ideas")
        if self.selected_idea_id not in self.idea_ids:
            raise ValueError("selected Idea is outside the batch")
        return self


class ArtifactDraft(Contract):
    """Internal generation result; the public workflow returns ExperimentResult."""

    artifact: Artifact
    usage: ResourceUsage = ResourceUsage()
