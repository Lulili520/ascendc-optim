"""Execution failure facts shared by results and next-round contexts."""

from typing import Annotated

from pydantic import Field

from open_science.core.schemas.common import Identifier, LongText, Record


class FailureRecord(Record):
    """One durable failure; ``attempt`` is None for round/component failures."""

    candidate_id: Identifier
    stage: Identifier
    reason: LongText
    trace_ref: Identifier
    attempt: Annotated[int, Field(ge=0)] | None = None
