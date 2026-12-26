"""Commit the terminal checkpoint before independently recoverable finishing work."""

from open_science.core.contracts import (
    Candidate,
    Checkpoint,
    CostEvent,
    ResourceUsage,
    SearchContext,
)
from open_science.core.protocols.components import ComponentSet, OperationContext
from open_science.core.protocols.errors import ComponentError
from open_science.core.protocols.lifecycle import (
    FinishResult,
    RunBoundary,
    RunLifecycle,
)
from open_science.core.rules.invariants import ledger_for
from open_science.engine.runtime.budget import BudgetExhausted, BudgetGuard
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.runtime.telemetry import bind_reporter
from open_science.engine.storage.result_store import ResultStore


def lifecycle(components: ComponentSet) -> RunLifecycle | None:
    factory = getattr(components.evolve, "run_lifecycle", None)
    return factory() if factory else None


def boundary_event(state: Checkpoint) -> RunBoundary:
    return RunBoundary(
        run_id=state.run_id,
        rounds=state.next_round,
        status=state.status,
        reason=state.stop_reason,
    )


def start_run(
    store: ResultStore, state: Checkpoint, hooks: RunLifecycle | None
) -> None:
    if (
        hooks is None
        or type(hooks).on_run_start is RunLifecycle.on_run_start
        or state.next_round
        or store.contains("run_started", state.run_id)
    ):
        return
    event = boundary_event(state)
    hooks.on_run_start(event)
    with store.transaction():
        store.put("run_started", state.run_id, event)


def finish_run(
    store: ResultStore,
    state: Checkpoint,
    components: ComponentSet,
    journal: OperationJournal,
    guard: BudgetGuard,
    hooks: RunLifecycle | None,
) -> None:
    if (
        hooks is None
        or (
            type(hooks).on_run_finishing is RunLifecycle.on_run_finishing
            and type(hooks).on_run_finished is RunLifecycle.on_run_finished
        )
        or state.status not in ("completed", "stopped")
        or store.contains("run_finalizations", state.run_id)
    ):
        return
    event = boundary_event(state)
    component = components.evolve
    op_id = f"{state.run_id}/finish"
    result = FinishResult(status="empty")
    if state.status == "stopped":
        result = FinishResult(status="deferred", reason=state.stop_reason)
    elif type(hooks).on_run_finishing is not RunLifecycle.on_run_finishing:
        config = store.config()
        context = bind_reporter(
            OperationContext(
                run_id=state.run_id,
                operation_id=op_id,
                round_index=max(0, state.next_round - 1),
                max_rounds=config.max_rounds,
                seed=config.seed,
                run_dir=str(store.root),
                budget=config.budget,
                history=store.records,
            )
        )
        search = SearchContext(
            candidates=store.records("candidates", Candidate),
            task_spec=components.registry.get(config.problem.task_type),
            archive_max_entries=config.archive_max_entries,
            archive_max_per_entry=config.archive_max_per_entry,
        )
        try:
            # A sealed receipt must be settled even if elapsed time now exceeds budget.
            prior = journal.entry(op_id)
            if prior is None or prior["status"] == "started":
                bound = journal.projected_usage(((op_id, component),))
                guard.check(state.cost_ledger, **bound.model_dump())
                if (
                    config.budget.tokens is not None
                    and not component.token_usage_bounded
                    and state.cost_ledger.tokens >= config.budget.tokens
                ):
                    raise BudgetExhausted("tokens")
            result = journal.invoke(
                component,
                context,
                {
                    "event": event.model_dump(mode="json"),
                    "candidates": state.candidate_ids,
                },
                FinishResult,
                lambda: hooks.on_run_finishing(event, search, context),
            )
        except BudgetExhausted as exc:
            result = FinishResult(status="deferred", reason=f"budget_exhausted:{exc}")
        except ComponentError as exc:
            result = FinishResult(status="failed", reason=exc.category, usage=exc.usage)

    with store.transaction():
        if result.usage != ResourceUsage(operation_units=0):
            cost = CostEvent(
                operation_id=op_id,
                stage="evolve",
                owner_id=f"finish:{state.run_id}",
                producer=component.producer(),
                **result.usage.model_dump(),
            )
            store.put("cost_events", cost.id, cost)
            archive = state.archive.model_copy(
                update={"cost_event_ids": (*state.archive.cost_event_ids, cost.id)}
            )
            state = state.model_copy(
                update={
                    "archive": archive,
                    "cost_ledger": ledger_for(store.records("cost_events", CostEvent)),
                }
            )
        store.put("run_finalizations", state.run_id, result)
        store.save_checkpoint(state.model_copy(update={"elapsed_s": guard.elapsed()}))
    # Pure notification, never a second model operation.
    hooks.on_run_finished(event, result)
