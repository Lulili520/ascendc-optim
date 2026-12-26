"""Round-0 initialization lifecycle owned by the controller.

The method owns the internal procedure. This module owns when it runs, what
standard facts it receives, how its result is validated, accounted and
persisted, and how resumed runs reuse a completed initialization without
invoking the method again.
"""

from __future__ import annotations

from open_science.core.contracts import (
    Candidate,
    Checkpoint,
    CostEvent,
    ExperimentResult,
    InitializationInput,
    InitializationMethod,
    InitializationResult,
    ResourceUsage,
    RunConfig,
    SearchContext,
    TraceRecord,
    digest,
)
from open_science.core.protocols.components import (
    BaseInitializer,
    ComponentSet,
    OperationContext,
)
from open_science.core.protocols.errors import ComponentError
from open_science.core.rules.composition import resolve_initializer
from open_science.core.rules.invariants import (
    ContractViolation,
    ledger_for,
    validate_feedback_usage,
)
from open_science.engine.rounds.steering import improvement_from
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.runtime.telemetry import bind_reporter
from open_science.engine.storage.result_store import ResultStore

ZERO_USAGE = ResourceUsage(operation_units=0)
INITIALIZATIONS = "initializations"


def initialization_operation_id(run_id: str) -> str:
    """Stable operation identity for the once-per-run initialization stage."""
    return f"{run_id}/initialize"


def initialization_record_id(run_id: str) -> str:
    """Stable persistence key for the completed initialization result."""
    return digest({"run": run_id, "stage": "initialization"})


def initialization_required(store: ResultStore, state: Checkpoint) -> bool:
    """True only where the historical seed bootstrap could have run."""
    if state.initialization_id is not None:
        return False
    if state.next_round != 0 or state.next_improvement is not None:
        return False
    return bool(store.records("candidates", Candidate))


def _method_identity(components: ComponentSet) -> InitializationMethod:
    """Transport method configuration as opaque JSON; never interpret it."""
    evolve = components.evolve
    descriptor = evolve.describe()
    return InitializationMethod(
        component=descriptor.name,
        version=descriptor.version,
        mode=descriptor.mode,
        settings=evolve.settings().model_dump(mode="json"),
    )


def _input(
    store: ResultStore,
    config: RunConfig,
    components: ComponentSet,
    state: Checkpoint,
    candidates: tuple[Candidate, ...],
) -> InitializationInput:
    seed = candidates[-1]
    results = store.records_for_candidate(
        "experiment_results", seed.candidate_id, ExperimentResult
    )
    return InitializationInput(
        problem=config.problem,
        seed_candidate=seed,
        seed_result=results[-1] if results else None,
        archive=state.archive,
        search=SearchContext(
            candidates=candidates,
            task_spec=components.registry.get(config.problem.task_type),
            archive_max_entries=config.archive_max_entries,
            archive_max_per_entry=config.archive_max_per_entry,
        ),
        method=_method_identity(components),
        research_inputs=config.research_inputs,
    )


def _apply_result(
    store: ResultStore,
    state: Checkpoint,
    source: Candidate,
    result: InitializationResult,
    record_id: str,
) -> Checkpoint:
    """Resolve the directive into the existing M1 handoff shape."""
    if result.seed_candidate_id != source.candidate_id:
        raise ContractViolation("initialization result belongs to another seed")
    improvement = None
    if result.directive is not None:
        known = {c.candidate_id: c for c in store.records("candidates", Candidate)}
        references = (
            result.directive.next_parent_ids + result.directive.next_context_ids
        )
        if len(set(references)) != len(references) or not set(references) <= set(known):
            raise ContractViolation(
                "initialization directive has invalid parent/context references"
            )
        validate_feedback_usage(
            result.directive.used_feedback_ids,
            tuple(fb.id for candidate in known.values() for fb in candidate.feedbacks),
            label="initialization decision",
        )
        traces = {trace.id: trace for trace in store.records("traces", TraceRecord)}
        try:
            improvement = improvement_from(result.directive, source, known, traces)
        except ContractViolation:
            raise
        except (KeyError, ValueError) as exc:
            raise ContractViolation(f"invalid initialization directive: {exc}") from exc
        store.put("search_decisions", source.candidate_id, result.directive)
        if improvement is not None:
            store.put("improvement_contexts", source.candidate_id, improvement)
    return state.model_copy(
        update={
            "initialization_id": record_id,
            "next_improvement": improvement,
        }
    )


def _record_usage(
    store: ResultStore,
    run_id: str,
    source: Candidate,
    initializer: BaseInitializer,
    usage: ResourceUsage,
) -> tuple[CostEvent, ...]:
    events = store.records("cost_events", CostEvent)
    if usage == ZERO_USAGE:
        return events
    event = CostEvent(
        operation_id=initialization_operation_id(run_id),
        # Initialization is method-owned, so its cost belongs to the method's
        # evolve stage in the current role vocabulary.
        stage="evolve",
        owner_id=f"initialization:{source.candidate_id}",
        producer=initializer.producer(),
        **usage.model_dump(),
    )
    store.put("cost_events", event.id, event)
    return events + (event,)


def ensure_initialization(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet,
    journal: OperationJournal,
    *,
    initializer: BaseInitializer | None = None,
) -> Checkpoint:
    """Invoke or reuse initialization; caller owns the transaction and checkpoint.

    A completed record is always reused. The method is invoked at most once per
    run and only while the checkpoint cursor still points at round zero.
    """
    if state.initialization_id is not None:
        store.get(INITIALIZATIONS, state.initialization_id, InitializationResult)
        return state
    if not initialization_required(store, state):
        return state

    candidates = store.records("candidates", Candidate)
    record_id = initialization_record_id(state.run_id)
    if store.contains(INITIALIZATIONS, record_id):
        result = store.get(INITIALIZATIONS, record_id, InitializationResult)
        state = _apply_result(store, state, candidates[-1], result, record_id)
        return state.model_copy(
            update={"cost_ledger": ledger_for(store.records("cost_events", CostEvent))}
        )

    initializer = initializer or resolve_initializer(components)
    request = _input(store, config, components, state, candidates)
    context = bind_reporter(
        OperationContext(
            run_id=state.run_id,
            operation_id=initialization_operation_id(state.run_id),
            round_index=0,
            seed=config.seed,
            run_dir=str(store.root),
            budget=config.budget,
        )
    )
    result = journal.invoke(
        initializer,
        context,
        request.model_dump(mode="json"),
        InitializationResult,
        lambda: initializer.initialize(request, context=context),
    )
    if result.seed_candidate_id != candidates[-1].candidate_id:
        raise ContractViolation("initialization result belongs to another seed")
    events = _record_usage(
        store, state.run_id, candidates[-1], initializer, result.usage
    )
    store.put(INITIALIZATIONS, record_id, result)
    state = _apply_result(store, state, candidates[-1], result, record_id)
    return state.model_copy(update={"cost_ledger": ledger_for(events)})


def record_initialization_failure(
    store: ResultStore,
    state: Checkpoint,
    initializer: BaseInitializer,
    journal: OperationJournal,
    error: Exception,
) -> Checkpoint:
    """Persist spent usage and stop the run with an explicit initialization reason.

    The caller owns the transaction and must save the returned checkpoint.
    Usage is taken from the error when available, otherwise from a completed or
    failed journal receipt (validation can fail after the method returned).
    """
    operation_id = initialization_operation_id(state.run_id)
    entry = journal.entry(operation_id)
    uncertain = (
        entry is not None and entry.get("status") == "started" and "usage" not in entry
    )
    if isinstance(error, ComponentError):
        usage = error.usage
        reason = error.category
    elif entry is not None and "usage" in entry:
        usage = ResourceUsage.model_validate(entry["usage"])
        reason = (
            "contract_violation"
            if isinstance(error, ContractViolation)
            else type(error).__name__
        )
    else:
        usage = ZERO_USAGE
        # A started receipt without usage proves the call began but not what it
        # spent. Do not invent a charge; the `uncertain` flag and the journal
        # receipt/export (unresolved_usage_bounds) expose the unknown usage.
        if uncertain and isinstance(error, ContractViolation):
            reason = "contract_violation"
        elif uncertain:
            reason = "uncertain_usage"
        else:
            reason = type(error).__name__
    candidates = store.records("candidates", Candidate)
    if usage != ZERO_USAGE:
        owner = candidates[-1].candidate_id if candidates else "initialization"
        event = CostEvent(
            operation_id=operation_id,
            stage="evolve",
            owner_id=f"initialization:{owner}",
            producer=initializer.producer(),
            **usage.model_dump(),
        )
        store.put("cost_events", event.id, event)
    events = store.records("cost_events", CostEvent)
    store.log(
        {
            "event": "initialization_failed",
            "run_id": state.run_id,
            "category": reason,
            "reason": str(error),
            "uncertain": uncertain,
            "usage_bound": (entry or {}).get("usage_bound"),
        }
    )
    return state.model_copy(
        update={
            "status": "stopped",
            "stop_reason": f"initialization_failed:{reason}",
            "cost_ledger": ledger_for(events),
        }
    )
