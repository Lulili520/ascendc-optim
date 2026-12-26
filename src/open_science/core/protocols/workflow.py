"""Side-effect free scheduling. The host validates and executes each transition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field, JsonValue

from open_science.core.cost import Budget, CostLedger
from open_science.core.schemas.archive import Archive
from open_science.core.schemas.common import Contract, Identifier, ShortText
from open_science.core.schemas.experiment_result import ExperimentResult
from open_science.core.schemas.failure import FailureRecord
from open_science.core.schemas.idea import Idea
from open_science.core.schemas.search_control import (
    BatchArchiveDirective,
    SearchBatch,
    SearchOperation,
    SearchOperationReceipt,
)


class WorkflowSettings(Contract):
    controller: Literal["ascendc"] = "ascendc"
    settings: dict[str, JsonValue] = Field(default_factory=dict)


class Message(Contract):
    id: Identifier
    text: str = Field(min_length=1, max_length=4000)
    target: Literal["all", "idea", "execution", "evolve", "workflow"] = "all"
    reply_to: str | None = None


class Delivery(Contract):
    round_index: int
    messages: tuple[Message, ...]


WorkflowPhase = Literal[
    "start",
    "prepared",
    "actions_ready",
    "controlled",
    "idea",
    "measured",
    "experiment_failed",
    "failed",
    "settled",
    "action",
    "batch",
]


class WorkflowView(Contract):
    """Frozen decision input. Persist only JSON state, never Python continuations.

    ``state`` is the last value a transition committed: the previous round's
    ``CompleteRound``/``Wait`` state, until a ``Dispatch`` replaces it.
    """

    run_id: str
    round_index: int
    max_rounds: int
    budget: Budget
    cost_ledger: CostLedger
    archive: Archive
    phase: WorkflowPhase = "start"
    candidate_ids: tuple[str, ...] = ()
    idea: Idea | None = None
    experiment: ExperimentResult | None = None
    batch_decision: BatchArchiveDirective | None = None
    failure: FailureRecord | None = None
    parent_ids: tuple[str, ...] = ()
    state: dict[str, JsonValue] = Field(default_factory=dict)
    messages: tuple[Message, ...] = ()
    receipts: tuple[SearchOperationReceipt, ...] = ()


class Dispatch(Contract):
    """Ask the host to run one operation.

    Omit ``state`` to keep the state carried by the current view. Pass ``{}``
    to clear it, or a mapping to replace it for the remaining phases.
    """

    operation: (
        Literal["prepare", "idea", "experiment", "evolve", "settle_actions", "recover"]
        | SearchOperation
        | SearchBatch
    )
    state: dict[str, JsonValue] | None = None


class CompleteRound(Contract):
    state: dict[str, JsonValue] = Field(default_factory=dict)


class Wait(CompleteRound):
    """Commit this round and pause until the matching reply arrives."""

    question: ShortText


class Finish(Contract):
    reason: ShortText


Transition = Dispatch | CompleteRound | Wait | Finish


class WorkflowController(Protocol):
    version: str

    def advance(self, view: WorkflowView) -> Transition: ...


@dataclass(frozen=True)
class WorkflowBinding:
    name: str
    controller: WorkflowController
    config_digest: str
