"""Optional cross-module actions outside the ordinary candidate cycle."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from open_science.core.cost import ResourceUsage
from open_science.core.schemas.archive import Admission, Archive, ArchiveDirective
from open_science.core.schemas.candidate import Candidate
from open_science.core.schemas.common import (
    BoundedText,
    ComponentRole,
    Contract,
    Identifier,
)
from open_science.core.schemas.experiment_result import ExperimentResult
from open_science.core.schemas.extensions import (
    MAX_METHOD_CONTEXT_BYTES,
    validate_json_payload,
)
from open_science.core.schemas.failure import FailureRecord
from open_science.core.schemas.idea import Idea
from open_science.core.schemas.method_context import MethodContext
from open_science.core.schemas.search import SearchContext
from open_science.core.schemas.steering import ImprovementContext


class SearchOperation(Contract):
    """A method decision; the host owns dispatch, budget and receipts."""

    kind: Identifier
    origin: ComponentRole | Literal["workflow"] = "evolve"
    version: Annotated[int, Field(ge=1)] = 1
    source_ids: tuple[Identifier, ...]
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    goal: BoundedText = ""
    operator_id: Identifier | None = None
    target_island: Annotated[int, Field(ge=0)] | None = None
    generation: Annotated[int, Field(ge=0)] | None = None
    generation_strategy: Identifier = "idea_then_exec"
    generation_options: dict[str, JsonValue] = Field(default_factory=dict)
    min_ideas: Annotated[int, Field(ge=1, le=16)] = 1
    max_ideas: Annotated[int, Field(ge=1, le=16)] = 1
    method_context: MethodContext | None = None

    @property
    def primary_source_id(self) -> Identifier | None:
        """The first source when the operation requires one primary input."""
        return self.source_ids[0] if self.source_ids else None

    @model_serializer(mode="wrap")
    def omit_empty_generation_options(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.generation_options:
            data.pop("generation_options", None)
        if self.min_ideas == 1:
            data.pop("min_ideas", None)
        if self.max_ideas == 1:
            data.pop("max_ideas", None)
        if self.method_context is None:
            data.pop("method_context", None)
        return data

    @model_validator(mode="after")
    def valid_sources(self) -> Self:
        if self.method_context is not None and (
            self.kind not in ("guidance", "guidance_batch", "experiment")
            or not set(self.method_context.source_ids) <= set(self.source_ids)
        ):
            raise ValueError("method context must belong to the action sources")
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("duplicate search operation sources")
        if self.kind in (
            "guidance",
            "guidance_batch",
            "experiment",
            "evaluate_idea",
            "population_copy",
        ):
            if self.version != 1 or (
                self.kind != "experiment" and len(self.source_ids) != 1
            ):
                raise ValueError(f"{self.kind} v1 has invalid source identifiers")
            if (self.kind == "population_copy") != (self.target_island is not None):
                raise ValueError("only population copies specify a target island")
            if self.payload:
                raise ValueError("built-in operations do not accept custom payload")
        if self.operator_id is not None and self.kind != "experiment":
            raise ValueError("only followup experiments specify an operator")
        if (
            self.generation_strategy != "idea_then_exec" or self.generation_options
        ) and self.kind != "experiment":
            raise ValueError("only followup experiments specify a generation strategy")
        if self.min_ideas > self.max_ideas:
            raise ValueError("minimum Idea count exceeds maximum")
        if self.kind != "guidance_batch" and (self.min_ideas, self.max_ideas) != (1, 1):
            raise ValueError("only guidance batches specify Idea counts")
        validate_json_payload(
            self.payload, label="search operation", max_bytes=MAX_METHOD_CONTEXT_BYTES
        )
        validate_json_payload(
            self.generation_options,
            label="generation options",
            max_bytes=MAX_METHOD_CONTEXT_BYTES,
        )
        return self


BUILTIN_SEARCH_OPERATION_KINDS = frozenset(
    {"guidance", "guidance_batch", "experiment", "evaluate_idea", "population_copy"}
)


class SearchOperationReceipt(Contract):
    operation_id: Identifier
    round_index: Annotated[int, Field(ge=0)]
    kind: Identifier
    origin: ComponentRole | Literal["workflow"] = "evolve"
    version: Annotated[int, Field(ge=1)] = 1
    source_ids: tuple[Identifier, ...]
    status: Literal["completed", "skipped", "failed"]
    primary_result_id: Identifier | None = None
    result_ids: tuple[Identifier, ...] = ()
    target_island: Annotated[int, Field(ge=0)] | None = None
    generation: Annotated[int, Field(ge=0)] | None = None
    reason: BoundedText = ""
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    action: SearchOperation | None = None

    @model_serializer(mode="wrap")
    def omit_empty_result_ids(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.result_ids:
            data.pop("result_ids", None)
        return data

    @model_validator(mode="after")
    def bounded_payloads(self) -> Self:
        if self.result_ids and (
            self.status != "completed"
            or self.primary_result_id not in self.result_ids
            or len(set(self.result_ids)) != len(self.result_ids)
        ):
            raise ValueError("invalid multiple-result receipt")
        validate_json_payload(
            self.payload,
            label="search operation result",
            max_bytes=MAX_METHOD_CONTEXT_BYTES,
        )
        return self


class SearchBatch(Contract):
    """A set of independent experiment branches for one logical round.

    Every action is an ``experiment``.  Branch execution is isolated and the
    host defaults to submission order. A rolling window admits on completion.
    """

    actions: Annotated[tuple[SearchOperation, ...], Field(min_length=1, max_length=32)]

    window: Annotated[int, Field(ge=1, le=32)] | None = None

    @model_serializer(mode="wrap")
    def serialize_batch(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if self.window is None:
            data.pop("window", None)
        return data

    @model_validator(mode="after")
    def experiment_branches(self) -> Self:
        if any(action.kind != "experiment" for action in self.actions):
            raise ValueError("a search batch contains only experiment actions")
        return self


class BatchAdmission(Contract):
    """One branch's outcome and method-owned next-round directive."""

    branch_index: Annotated[int, Field(ge=0)]
    status: Literal["completed", "failed", "skipped"]
    candidate_id: Identifier | None = None
    idea_id: Identifier | None = None
    directive: ArchiveDirective | None = None
    receipt_id: Identifier | None = None
    reason: BoundedText = ""

    @model_validator(mode="after")
    def coherent_outcome(self) -> Self:
        if self.status == "completed" and (
            self.candidate_id is None or self.idea_id is None
        ):
            raise ValueError("completed batch branch needs its candidate and Idea")
        return self


class BatchArchiveDirective(Contract):
    """The one aggregated directive produced by a round's branch batch."""

    batch_id: Identifier
    directive: ArchiveDirective
    branches: tuple[BatchAdmission, ...]
    selected_branch: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def selected_branch_exists(self) -> Self:
        if self.selected_branch not in {item.branch_index for item in self.branches}:
            raise ValueError("selected batch branch is missing")
        return self


class SearchOperationEffect(Contract):
    """A registered operation's measured output; the host seals its identity."""

    payload: dict[str, JsonValue] = Field(default_factory=dict)
    usage: ResourceUsage = ResourceUsage()

    @model_validator(mode="after")
    def bounded_payload(self) -> Self:
        validate_json_payload(
            self.payload,
            label="search operation result",
            max_bytes=MAX_METHOD_CONTEXT_BYTES,
        )
        return self


class AlgorithmState(Contract):
    """Versioned method-owned state, separate from the host archive."""

    method: Identifier
    version: Annotated[int, Field(ge=1)]
    problem_id: Identifier
    revision: Annotated[int, Field(ge=1)]
    payload: dict[str, JsonValue]

    @model_validator(mode="after")
    def bounded_payload(self) -> Self:
        validate_json_payload(
            self.payload, label="algorithm state", max_bytes=MAX_METHOD_CONTEXT_BYTES
        )
        return self


class AlgorithmStateUpdate(Contract):
    round_index: Annotated[int, Field(ge=0)]
    previous_revision: Annotated[int, Field(ge=0)]
    state: AlgorithmState
    operation_ids: tuple[Identifier, ...] = ()


class SearchPlacement(Contract):
    """Selected island for the next measured candidate, without copying evidence."""

    candidate_id: Identifier
    island: Annotated[int, Field(ge=0)]
    source_member_id: Identifier


class PopulationMember(Contract):
    """An island slot referring to one sealed, measured candidate."""

    member_id: Identifier
    candidate_id: Identifier
    island: Annotated[int, Field(ge=0)]
    source_member_id: Identifier | None = None
    created_round: Annotated[int, Field(ge=0)]


class SearchFollowupHandoff(Contract):
    operation_id: Identifier
    round_index: Annotated[int, Field(ge=0)]
    next_improvement: ImprovementContext


class SearchControlInput(Contract):
    round_index: Annotated[int, Field(ge=0)]
    archive: Archive
    candidate: Candidate
    search: SearchContext
    admission: Admission
    directive: ArchiveDirective
    previous_operations: tuple[SearchOperationReceipt, ...] = ()
    population_members: tuple[PopulationMember, ...] = ()
    measured_paradigm_id: Identifier | None = None
    algorithm_state: AlgorithmState | None = None


class PostRoundActionInput(Contract):
    """Sealed default-cycle facts available to every module's action hook."""

    control: SearchControlInput
    idea: Idea
    experiment: ExperimentResult


# Historical name retained for existing imports and third-party plugins.
ModuleActionInput = PostRoundActionInput


class SearchEventInput(Contract):
    """Facts available when an algorithm decides outside the default cycle."""

    phase: Literal[
        "before_round", "after_evaluation", "experiment_failed", "component_failed"
    ]
    round_index: Annotated[int, Field(ge=0)]
    archive: Archive
    search: SearchContext
    candidate: Candidate | None = None
    experiment: ExperimentResult | None = None
    failure: FailureRecord | None = None
    previous_operations: tuple[SearchOperationReceipt, ...] = ()
    population_members: tuple[PopulationMember, ...] = ()
    algorithm_state: AlgorithmState | None = None

    @model_validator(mode="after")
    def coherent_phase(self) -> Self:
        if self.phase == "before_round" and (
            self.experiment is not None or self.failure is not None
        ):
            raise ValueError("before-round event cannot carry a failure")
        if self.phase == "experiment_failed" and (
            self.experiment is None or self.experiment.status != "failed"
        ):
            raise ValueError("failed-experiment event requires a failed result")
        if self.phase == "after_evaluation" and (
            self.candidate is None
            or self.experiment is None
            or self.experiment.status != "completed"
        ):
            raise ValueError("after-evaluation event requires a completed experiment")
        if self.phase == "component_failed" and self.failure is None:
            raise ValueError("component-failure event requires a failure")
        return self


class SearchDecisionStep(Contract):
    """One resumable algorithm decision; the host dispatches requested actions."""

    status: Literal["actions", "complete"]
    actions: tuple[SearchOperation, ...] = ()
    directive: ArchiveDirective | None = None
    batch_directive: BatchArchiveDirective | None = None
    algorithm_state: AlgorithmState | None = None
    usage: ResourceUsage = ResourceUsage(operation_units=0)

    @model_validator(mode="after")
    def coherent_step(self) -> Self:
        if self.status == "actions":
            if not self.actions or self.directive is not None:
                raise ValueError("action step needs actions and no final directive")
            if self.batch_directive is not None:
                raise ValueError("action step cannot carry a completed batch")
        elif self.actions or (self.directive is None) == (self.batch_directive is None):
            raise ValueError(
                "completed step needs exactly one directive and no actions"
            )
        return self
