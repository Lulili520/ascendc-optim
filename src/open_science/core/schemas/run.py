"""Run configuration, checkpoints, per-round inputs, and run-level records."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from open_science.core.cost import Budget, CostLedger
from open_science.core.protocols.workflow import WorkflowSettings
from open_science.core.schemas.archive import Archive
from open_science.core.schemas.common import (
    SCHEMA_VERSION,
    Contract,
    Identifier,
    LongText,
    NonNegative,
    Producer,
    Record,
    ShortText,
)
from open_science.core.schemas.failure import FailureRecord as FailureRecord
from open_science.core.schemas.inputs import ResearchInputs
from open_science.core.schemas.problem import Problem
from open_science.core.schemas.search_control import AlgorithmState
from open_science.core.schemas.steering import ImprovementContext, SteeringContext


class ComponentChoices(Contract):
    idea: Literal["ascendc"] = "ascendc"
    execution: Literal["ascendc"] = "ascendc"
    evolve: Literal["ascendc"] = "ascendc"
    evaluator: Literal["ascendc"] = "ascendc"
    # Keep the empty fields in the digest of existing AscendC experiments.
    plugins: tuple[()] = ()
    options: tuple[()] = ()


class RunConfig(Contract):
    schema_version: Literal["0.6"] = SCHEMA_VERSION
    seed: int = 42
    max_rounds: Annotated[int, Field(ge=1)] = 20
    archive_max_entries: Annotated[int, Field(ge=1)] = 8
    archive_max_per_entry: Annotated[int, Field(ge=1)] = 4
    problem: Problem
    research_inputs: ResearchInputs = ResearchInputs()
    budget: Budget = Budget()
    components: ComponentChoices = ComponentChoices()
    workflow: WorkflowSettings = WorkflowSettings()


class TraceRecord(Record):
    operation_id: Identifier
    candidate_id: Identifier
    message: ShortText
    producer: Producer = Producer()
    details: LongText = ""

    @property
    def mode(self) -> Literal["mock", "real"]:
        return self.producer.mode


class RoundModuleInput(Contract):
    round_index: int
    problem_id: Identifier
    steering: SteeringContext


class Checkpoint(Contract):
    schema_version: Literal["0.6"] = SCHEMA_VERSION
    run_id: Identifier
    config_digest: Identifier
    next_round: Annotated[int, Field(ge=0)] = 0
    archive: Archive
    candidate_ids: tuple[Identifier, ...] = ()
    failure_ids: tuple[Identifier, ...] = ()
    cost_ledger: CostLedger = CostLedger()
    elapsed_s: NonNegative = 0.0
    status: Literal["ready", "paused", "completed", "stopped"] = "ready"
    stop_reason: str | None = None
    # Completed method-owned initialization record reused by resumed runs.
    initialization_id: Identifier | None = None
    next_improvement: ImprovementContext | None = None
    algorithm_state: AlgorithmState | None = None

    @property
    def next_parent_ids(self) -> tuple[Identifier, ...]:
        return (
            self.next_improvement.parent_candidate_ids if self.next_improvement else ()
        )

    @property
    def next_context_ids(self) -> tuple[Identifier, ...]:
        return (
            self.next_improvement.context_candidate_ids if self.next_improvement else ()
        )
