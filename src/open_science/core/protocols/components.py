"""Public extension bases shared by mock and production components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from pydantic import (
    Field,
    InstanceOf,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from open_science.core.cost import Budget, ResourceUsage
from open_science.core.extension_registry import (
    ExtensionKey,
    ExtensionSchemas,
    extension_schema,
)
from open_science.core.protocols.history import HistoryReader
from open_science.core.protocols.workflow import Delivery, Message, WorkflowBinding
from open_science.core.schemas.common import Contract, Identifier, Producer

if TYPE_CHECKING:
    from open_science.core.protocols.action_runtime import ActionRuntime
    from open_science.core.schemas.initialization import (
        InitializationInput,
        InitializationResult,
    )
    from open_science.core.schemas.search_control import (
        AlgorithmState,
        PostRoundActionInput,
        SearchControlInput,
        SearchDecisionStep,
        SearchEventInput,
        SearchOperation,
        SearchOperationEffect,
        SearchOperationReceipt,
        SearchPlacement,
    )
    from open_science.core.schemas.steering import ImprovementContext
    from open_science.engine.rounds.evolve_api import EvolveInput
    from open_science.engine.rounds.execution_api import ExecInput


class ComponentDescriptor(Contract):
    """Identity and capability record for receipts, fingerprints and audit checks."""

    name: Identifier
    version: Identifier
    mode: Literal["mock", "real"]
    replay_safe: bool
    usage_bound: ResourceUsage
    token_usage_bounded: bool = True
    llm_calls_bounded: bool = True
    settings_digest: str
    extensions_digest: str = "none"

    @model_serializer(mode="wrap")
    def serialize_descriptor(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        value: dict[str, Any] = handler(self)
        # Preserve fingerprints for existing bounded components and old runs.
        if self.llm_calls_bounded:
            value.pop("llm_calls_bounded", None)
        return value


class ProgressEvent(Contract):
    """Optional module diagnostics, never authoritative scores or budget charges."""

    name: Identifier = "progress"
    message: Annotated[str, Field(max_length=1000)] = ""
    level: Literal["debug", "info", "warning", "error"] = "info"
    completed: Annotated[int, Field(ge=0)] | None = None
    total: Annotated[int, Field(ge=0)] | None = None
    metrics: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_progress(self) -> ProgressEvent:
        if self.completed is not None and self.total is not None:
            if self.completed > self.total:
                raise ValueError("completed progress exceeds total")
        return self


class OperationContext(Contract):
    """Per-operation identity plus optional handles excluded from serialization."""

    run_id: str = "standalone"
    operation_id: str = "standalone"
    round_index: int = 0
    max_rounds: int | None = Field(default=None, exclude=True)
    seed: int = 0
    run_dir: str | None = Field(default=None, exclude=True)
    # Optional diagnostic handle; never part of the serialized operation identity.
    candidate_id: str | None = Field(default=None, exclude=True)
    budget: Budget | None = Field(default=None, exclude=True)
    reporter: SkipJsonSchema[
        Callable[[OperationContext, ProgressEvent], None] | None
    ] = Field(default=None, exclude=True, repr=False)
    history: SkipJsonSchema[InstanceOf[HistoryReader] | None] = Field(
        default=None, exclude=True, repr=False
    )

    def messages_for(self, role: str) -> tuple[Message, ...]:
        """Read immutable round advice on demand, including from custom operations."""
        if self.history is None:
            return ()
        return tuple(
            item
            for delivery in self.history("workflow_inputs", Delivery)
            if delivery.round_index == self.round_index
            for item in delivery.messages
            if item.target in ("all", role)
        )

    def report(
        self,
        message: str = "",
        *,
        name: str = "progress",
        level: Literal["debug", "info", "warning", "error"] = "info",
        completed: int | None = None,
        total: int | None = None,
        metrics: dict[str, JsonValue] | None = None,
    ) -> None:
        """Emit optional diagnostics through an injected sink; no runtime imports.

        A missing sink is a no-op. Sink failures must not change scientific results.
        """
        event = ProgressEvent(
            name=name,
            message=message,
            level=level,
            completed=completed,
            total=total,
            metrics=metrics or {},
        )
        if self.reporter is not None:
            try:
                self.reporter(self, event)
            except Exception:
                pass


class EmptySettings(Contract):
    pass


@dataclass(frozen=True)
class GenerationStrategySpec:
    """Module 2's validated input and whether generation needs Module 1."""

    parameters_model: type[Contract] = EmptySettings
    requires_idea: bool = True


@dataclass(frozen=True)
class RecoveryPolicy:
    """Method-declared retry policy for one recoverable stage.

    The host owns the retry loop and accounting; the method owns which
    failure categories are recoverable and how many attempts are allowed.
    """

    categories: frozenset[str] = frozenset()
    max_attempts: int = 0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("recovery policy requires at least one attempt")
        if not self.categories:
            raise ValueError("recovery policy requires failing categories")


@dataclass(frozen=True)
class StageRetryPolicy:
    """Controller-declared retry budget for classified stage failures.

    Categories use the host retry classes (``reply_invalid``,
    ``generation_invalid``, ``evaluation_transient``, ``evaluation_invalid``).
    Every attempt is journaled separately and its usage is booked by the host.
    """

    categories: frozenset[str] = frozenset()
    max_attempts: int = 0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("stage retry policy requires at least one attempt")
        if not self.categories:
            raise ValueError("stage retry policy requires retry categories")


class BaseComponent:
    """Override business methods and declare version, usage bound and replay policy."""

    version = "1"
    mode: Literal["mock", "real"] = "real"
    replay_safe = False
    usage_bound = ResourceUsage()
    # False means tokens are metered after the call, with no pre-call bound.
    token_usage_bounded = True
    llm_calls_bounded = True

    def operation_handlers(self) -> tuple[BaseSearchOperationHandler, ...]:
        """Custom metered actions owned by this component."""
        return ()

    def settings(self) -> Contract:
        """Return semantic constructor settings; never include secrets."""
        return EmptySettings()

    def recover(self, context: OperationContext) -> Contract | None:
        """Look up an external receipt by operation_id; never resubmit work."""
        return None

    def producer(self) -> Producer:
        """Project this component's identity onto the facts it records."""
        return Producer(
            name=f"{type(self).__module__}.{type(self).__qualname__}",
            version=self.version,
            mode=self.mode,
        )

    def describe(self) -> ComponentDescriptor:
        from open_science.core.ids import digest

        schemas: dict[str, Any] = {
            role: {
                f"{namespace}@{version}": extension_schema(model)
                for (namespace, version), model in getattr(self, role, {}).items()
            }
            for role in ("input_extensions", "output_extensions")
        }
        strategies = getattr(self, "generation_strategies", None)
        if callable(strategies):
            defaults = {
                "idea_then_exec": GenerationStrategySpec(),
            }
            changed = {
                name: {
                    "parameters": extension_schema(spec.parameters_model),
                    "requires_idea": spec.requires_idea,
                }
                for name, spec in strategies().items()
                if defaults.get(name) != spec
            }
            if changed:
                schemas["generation_strategies"] = changed
        max_ideas = getattr(self, "max_ideas_per_call", 1)
        if max_ideas != 1:
            schemas["idea_batch"] = {"max_ideas_per_call": max_ideas}
        identity = self.producer()
        return ComponentDescriptor(
            name=identity.name,
            version=identity.version,
            mode=identity.mode,
            replay_safe=self.replay_safe,
            usage_bound=self.usage_bound,
            token_usage_bounded=self.token_usage_bounded,
            llm_calls_bounded=self.llm_calls_bounded,
            settings_digest=self.settings().content_digest(),
            extensions_digest=digest(
                {
                    "schemas": schemas,
                    "required": sorted(getattr(self, "required_extensions", ())),
                }
            ),
        )


# Draft imports follow the small metadata models to keep schema imports acyclic.
from open_science.core.contracts import (  # noqa: E402
    Archive,
    ArchiveDirective,
    ArtifactDraft,
    Candidate,
    EvaluationDraft,
    ExperimentResult,
    FailureRecord,
    Fidelity,
    IdeaBatch,
    Implementation,
    Problem,
    SearchContext,
    SteeringContext,
    TaskTypeSpec,
)


class BaseResearchModule(BaseComponent):
    """Optional action hooks shared by all three research modules."""

    def on_search_event(
        self, request: SearchEventInput, *, context: OperationContext | None = None
    ) -> tuple[SearchOperation, ...]:
        return ()

    def continue_search_event(
        self,
        request: SearchEventInput,
        new_results: tuple[SearchOperationReceipt, ...],
        *,
        context: OperationContext | None = None,
    ) -> tuple[SearchOperation, ...]:
        return ()

    def plan_actions(
        self, request: PostRoundActionInput, *, context: OperationContext | None = None
    ) -> tuple[SearchOperation, ...]:
        """Optional actions after the ordinary round has committed its candidate."""
        return ()

    def continue_actions(
        self,
        request: PostRoundActionInput,
        new_results: tuple[SearchOperationReceipt, ...],
        *,
        context: OperationContext | None = None,
    ) -> tuple[SearchOperation, ...]:
        return ()


class IdeaModule(BaseResearchModule, ABC):
    """Produce Idea drafts; implementations own prompting and idea decomposition."""

    output_extensions: ExtensionSchemas = {}
    max_ideas_per_call = 1

    def prompt_feedback_ids(
        self, problem: Problem, steering: SteeringContext
    ) -> tuple[str, ...] | None:
        """Optional deterministic prompt window, also reproducible on recovery."""
        return None

    @abstractmethod
    def generate(
        self,
        problem: Problem,
        steering: SteeringContext,
        *,
        context: OperationContext | None = None,
    ) -> IdeaBatch: ...


class ExecModule(BaseResearchModule, ABC):
    """Execution module base; public methods implement the ExperimentRunner port.

    The framework validates ExecInput and ExperimentResult, without prescribing
    implementation, evaluation, retry or analysis steps. The optional artifact
    hook below is only for implementations that explicitly choose to use it.
    """

    input_extensions: ExtensionSchemas = {}
    required_extensions: frozenset[ExtensionKey] = frozenset()
    # Method-owned analysis output transported on ExperimentResult.
    output_extensions: ExtensionSchemas = {}

    def before_evaluation(
        self, request: ExecInput, draft: ArtifactDraft, *, context: OperationContext
    ) -> ResourceUsage:
        """Return total draft usage or reject via ComponentError with total usage.

        Runs inside the same journaled operation as generation. Implementations
        own screening policy and include its worst case in their usage bound.
        """
        return draft.usage

    def generation_strategies(self) -> dict[str, GenerationStrategySpec]:
        """Strategy schemas supported by this implementation."""
        return {"idea_then_exec": GenerationStrategySpec()}

    def implement(
        self, request: ExecInput, *, context: OperationContext | None = None
    ) -> ArtifactDraft:
        """Generate an artifact from the complete input, seeds and feedback."""
        raise NotImplementedError(
            "This method does not provide the optional implement() artifact hook"
        )


class BaseSearchOperationHandler(BaseComponent, ABC):
    """Metered custom action with typed input and a sealed result receipt."""

    kind: str
    parameter_model: type[Contract]
    result_model: type[Contract]

    @abstractmethod
    def execute(
        self,
        operation: SearchOperation,
        parameters: Contract,
        request: SearchControlInput | SearchEventInput,
        *,
        context: OperationContext,
    ) -> SearchOperationEffect: ...


class BaseInitializer(BaseComponent, ABC):
    """Optional method-owned round-0 lifecycle.

    The host invokes ``initialize`` once after the measured seed exists and
    before the first standard M1/M2/M3 round. Initializers own their internal
    procedure (including LLM/evaluator calls and reuse of method components).
    They declare their pre-call bound; the default bound is zero because the
    default initializer only delegates to the zero-cost ``bootstrap_search``.
    """

    usage_bound = ResourceUsage(operation_units=0)

    @abstractmethod
    def initialize(
        self,
        request: InitializationInput,
        *,
        context: OperationContext | None = None,
    ) -> InitializationResult: ...


class DefaultInitializer(BaseInitializer):
    """Zero-cost fallback preserving the historical ``bootstrap_search`` hook."""

    version = "1"
    replay_safe = True
    usage_bound = ResourceUsage(operation_units=0)

    def __init__(self, evolve: EvolveModule) -> None:
        self.evolve = evolve
        self.mode = evolve.mode
        # Delegated bootstrap is contractually zero-cost, including tokens.
        self.token_usage_bounded = True

    def settings(self) -> Contract:
        return self.evolve.settings()

    def describe(self) -> ComponentDescriptor:
        from open_science.core.ids import digest

        descriptor = super().describe()
        method = self.evolve.describe()
        return descriptor.model_copy(
            update={
                "settings_digest": digest(
                    {
                        "initializer": descriptor.settings_digest,
                        "method": method.name,
                        "method_version": method.version,
                    }
                )
            }
        )

    def initialize(
        self,
        request: InitializationInput,
        *,
        context: OperationContext | None = None,
    ) -> InitializationResult:
        from open_science.core.contracts import InitializationResult
        from open_science.core.rules.invariants import ContractViolation

        # Preserve the historical delegated operation identity and round.
        delegated = (
            context.model_copy(
                update={
                    "operation_id": (
                        f"{context.run_id}/{context.round_index}/bootstrap"
                    )
                }
            )
            if context is not None
            else None
        )
        directive = self.evolve.bootstrap_search(
            request.archive,
            request.seed_candidate,
            request.search,
            context=delegated,
        )
        if directive is None:
            return InitializationResult(
                seed_candidate_id=request.seed_candidate.candidate_id,
                usage=ResourceUsage(operation_units=0),
            )
        if directive.usage != ResourceUsage(operation_units=0):
            raise ContractViolation("bootstrap_search must be pure and zero cost")
        return InitializationResult(
            seed_candidate_id=request.seed_candidate.candidate_id,
            directive=directive,
            usage=directive.usage,
        )


class EvolveModule(BaseResearchModule, ABC):
    """Choose parents and emit ArchiveDirectives; implementations may be replay-safe."""

    def initializer(self) -> BaseInitializer | None:
        """Select a method-owned initializer; ``None`` keeps the default.

        Method packages override this getter to return a configured
        :class:`BaseInitializer`. Construction must be pure and deterministic:
        the controller may resolve it for validation as well as for invocation.
        """
        return None

    def supports_live_proposal(self) -> bool:
        return type(self).propose_live is not EvolveModule.propose_live

    async def propose_live(
        self,
        request: EvolveInput,
        runtime: ActionRuntime,
        *,
        context: OperationContext | None = None,
    ) -> ArchiveDirective:
        """Opt-in live proposal; request actions through runtime when needed."""
        return self.propose(request, context=context)

    async def run_event(
        self,
        request: SearchEventInput,
        runtime: ActionRuntime,
        *,
        context: OperationContext | None = None,
    ) -> SearchDecisionStep | None:
        """Optional live request/response session; legacy hooks remain supported."""
        return None

    def placement_for_selection(
        self,
        request: SearchEventInput,
        directive: ArchiveDirective,
        next_candidate_id: str,
        *,
        context: OperationContext | None = None,
    ) -> SearchPlacement | None:
        return None

    def use_default_cycle(self, request: SearchEventInput) -> bool:
        """Keep the usual Idea/Exec/Evolve cycle unless the method owns this step."""
        return True

    def reduce_event_state(
        self,
        request: SearchEventInput,
        new_results: tuple[SearchOperationReceipt, ...],
        *,
        context: OperationContext | None = None,
    ) -> AlgorithmState | None:
        """Optional state update when no default candidate was completed."""
        return request.algorithm_state

    def plan_actions(
        self, request: PostRoundActionInput, *, context: OperationContext | None = None
    ) -> tuple[SearchOperation, ...]:
        """Unified action hook; existing search policies retain plan_followups."""
        return self.plan_followups(request.control, context=context)

    def continue_actions(
        self,
        request: PostRoundActionInput,
        new_results: tuple[SearchOperationReceipt, ...],
        *,
        context: OperationContext | None = None,
    ) -> tuple[SearchOperation, ...]:
        return self.continue_followups(request.control, new_results, context=context)

    def plan_followups(
        self,
        request: SearchControlInput,
        *,
        context: OperationContext | None = None,
    ) -> tuple[SearchOperation, ...]:
        """Optional, pure post-admission decisions for extra search operations."""
        return ()

    def continue_followups(
        self,
        request: SearchControlInput,
        new_results: tuple[SearchOperationReceipt, ...],
        *,
        context: OperationContext | None = None,
    ) -> tuple[SearchOperation, ...]:
        """Optionally plan another bounded batch after seeing action outcomes."""
        return ()

    def algorithm_state_schema(self) -> tuple[str, int, type[Contract]] | None:
        """Optional namespace, version and payload model for checkpoint state."""
        return None

    def reduce_search_state(
        self,
        request: SearchControlInput,
        new_results: tuple[SearchOperationReceipt, ...],
        *,
        context: OperationContext | None = None,
    ) -> AlgorithmState | None:
        """Pure update after all followups; default preserves prior state."""
        return request.algorithm_state

    def next_candidate_placement(
        self,
        request: SearchControlInput,
        improvement: ImprovementContext | None,
        next_candidate_id: str,
        *,
        context: OperationContext | None = None,
    ) -> SearchPlacement | None:
        """Optional, pure placement decision for the next measured candidate."""
        return None

    def bootstrap_search(
        self,
        archive: Archive,
        candidate: Candidate,
        search: SearchContext,
        *,
        context: OperationContext | None = None,
    ) -> ArchiveDirective | None:
        """Optional pure, zero-cost initial selection from measured seed evidence."""
        return None

    def bootstrap_algorithm_state(
        self,
        directive: ArchiveDirective,
        prior: AlgorithmState | None,
        problem_id: str,
    ) -> AlgorithmState | None:
        """Persist a bootstrap selection before the first external generation."""
        return prior

    def reselect_after_failure(
        self,
        archive: Archive,
        candidate: Candidate,
        search: SearchContext,
        algorithm_state: AlgorithmState | None,
        *,
        context: OperationContext | None = None,
    ) -> ArchiveDirective | None:
        """Optional zero-cost next-parent selection after an unsuccessful round."""
        return None

    def supports_failure_observation(self) -> bool:
        return type(self).observe_failure is not EvolveModule.observe_failure

    def observe_failure(
        self,
        archive: Archive,
        candidate: Candidate,
        search: SearchContext,
        *,
        stage: str = "execution",
        failure: FailureRecord | None = None,
        result: ExperimentResult | None = None,
        failed_candidate_id: str,
        context: OperationContext | None = None,
    ) -> ArchiveDirective | None:
        """Optional next-round direction after any stage failed.

        The host passes a measured ``result`` when Module 2 produced one and a
        durable ``failure`` record otherwise. Implementations that keep a
        method-owned search state override this hook; the default leaves
        failure handling to the zero-cost ``reselect_after_failure`` fallback.
        """
        return None

    def proposal_recovery_policy(self) -> RecoveryPolicy | None:
        """Declare which Module 1 failures are recoverable and how often.

        ``None`` keeps the original failure. Modules that opt in return a
        policy; the host retries the Idea stage and calls
        :meth:`recover_empty_proposal` between attempts.
        """
        return None

    def stage_retry_policy(self) -> StageRetryPolicy | None:
        """Declare which classified stage failures the host may retry.

        ``None`` keeps today's single-attempt stages. Modules that opt in let
        the host retry the Idea, execution and non-live proposal stages with
        fresh operation ids, booking every attempt's usage.
        """
        return None

    def recover_empty_proposal(
        self,
        archive: Archive,
        candidate: Candidate,
        search: SearchContext,
        *,
        attempt: int = 0,
        reason: str = "no executable Proposal",
        context: OperationContext | None = None,
    ) -> ArchiveDirective | None:
        """Optional same-iteration fallback when Module 1 has no Proposal.

        The canonical controller explores new Problems and retries Proposal
        generation within the same iteration. The host retries Module 1 with the
        returned handoff; ``None`` keeps the original failure.
        """
        return None

    @abstractmethod
    def propose(
        self, request: EvolveInput, *, context: OperationContext | None = None
    ) -> ArchiveDirective: ...


class BaseEvaluator(BaseComponent, ABC):
    usage_bound = ResourceUsage(eval_units=1)
    primary_metric = "score"
    required_flags: tuple[str, ...] = ("valid",)
    direction: Literal["maximize", "minimize"] = "maximize"

    def generation_context(self) -> dict[str, JsonValue]:
        """Optional public scorer sources/specification for generation guidance.

        The engine falls back to registered class source. Private evaluators
        must override with a public specification and an explicit ``source``
        (possibly empty); wrappers can expose their underlying public scorer.
        Never include hidden inputs, answers or runtime credentials.
        """
        return {}

    @abstractmethod
    def evaluate(
        self,
        problem: Problem,
        implementation: Implementation,
        fidelity: Fidelity,
        *,
        context: OperationContext | None = None,
    ) -> EvaluationDraft: ...


class TaskRegistry(Protocol):
    """Resolve a task and its evaluator for the experiment engine."""

    def get(self, task_type: str) -> TaskTypeSpec: ...

    def evaluator(self, task_type: str) -> BaseEvaluator: ...


class ComponentSet(Protocol):
    """The engine receives these bindings from the experiment entry point."""

    @property
    def idea(self) -> IdeaModule: ...

    @property
    def execution(self) -> ExecModule: ...

    @property
    def evolve(self) -> EvolveModule: ...

    @property
    def registry(self) -> TaskRegistry: ...

    @property
    def initializer(self) -> BaseInitializer | None: ...

    @property
    def workflow(self) -> WorkflowBinding: ...

    def mode(self, task_type: str) -> str: ...
