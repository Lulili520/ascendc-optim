"""Method-independent extension envelopes and cross-module generation facts."""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from open_science.core.schemas.common import Contract, Identifier, LongText
from open_science.core.schemas.extensions import (
    MAX_METHOD_CONTEXT_BYTES,
    validate_json_payload,
)


class MethodContext(Contract):
    """The selected method owns payload validation; the host transports it intact."""

    method: Identifier
    version: int = Field(ge=1)
    problem_id: Identifier
    source_ids: tuple[Identifier, ...] = ()
    payload: dict[str, JsonValue]

    @model_validator(mode="after")
    def unique_sources(self) -> Self:
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("duplicate method context source")
        validate_json_payload(
            self.payload,
            label="method context",
            max_bytes=MAX_METHOD_CONTEXT_BYTES,
        )
        return self


class GenerationFacts(Contract):
    """Shared generation facts; evidence may explicitly lack generation receipts."""

    candidate_id: Identifier
    iteration: Annotated[int, Field(ge=0)] | None = None
    changes: LongText | None = None
    changes_source: Literal["recorded", "artifact_diff"] | None = None
    prompt_context_ids: tuple[Identifier, ...] | None = None
    used_feedback_ids: tuple[Identifier, ...] | None = None


class GenerationMetadata(GenerationFacts):
    iteration: Annotated[int, Field(ge=0)]
    changes: LongText
    changes_source: Literal["recorded", "artifact_diff"] = "recorded"
    prompt_context_ids: tuple[Identifier, ...] = ()
    used_feedback_ids: tuple[Identifier, ...] = ()
