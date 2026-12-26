"""Optional module-owned history and attempt evidence for standalone search."""

from typing import Annotated

from pydantic import Field, JsonValue

from open_science.core.contracts import (
    Candidate,
    Contract,
    ExperimentResult,
    Metric,
    TraceRecord,
)
from open_science.core.schemas.method_context import GenerationFacts


class AttemptDetails(GenerationFacts):
    parent_metrics: tuple[Metric, ...] | None = None
    execution_details: str = ""
    artifacts: dict[str, JsonValue] = Field(default_factory=dict)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    parent_info: tuple[str, str] | None = None
    context_info: tuple[tuple[str, str], ...] = ()


class FailedAttempt(Contract):
    solution: str = ""
    error: str
    attempt_number: Annotated[int, Field(ge=1)] = 1
    traceback: str = ""
    llm_response: str = ""
    trace_ref: str | None = None


class SearchEvidence(Contract):
    """History order is insertion order, including candidates outside the archive.

    failed_attempts represents failures of the current retry, not all past failures.
    The module never invents missing change descriptions or execution receipts.
    """

    history: tuple[Candidate, ...] = ()
    attempts: tuple[AttemptDetails, ...] = ()
    failed_attempts: tuple[FailedAttempt, ...] = ()
    task_description: str = ""
    experiment_results: tuple[ExperimentResult, ...] = ()
    trace_records: tuple[TraceRecord, ...] = ()
