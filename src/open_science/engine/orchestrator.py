"""Own run creation, round scheduling, transactions and stopping behavior."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from time import monotonic
from typing import Any

from pydantic import Field

from open_science import __version__
from open_science.core.contracts import (
    SCHEMA_VERSION,
    Archive,
    Checkpoint,
    Contract,
    ResourceUsage,
    RunConfig,
)
from open_science.core.protocols.components import (
    BaseComponent,
    ComponentSet,
    OperationContext,
)
from open_science.core.protocols.errors import ComponentError
from open_science.core.protocols.workflow import (
    Delivery,
    Dispatch,
    Finish,
    WorkflowController,
    WorkflowView,
)
from open_science.core.rules.composition import (
    component_digest,
    validate_components,
    versions,
)
from open_science.core.schemas.search_control import (
    AlgorithmStateUpdate,
    SearchBatch,
    SearchOperation,
)
from open_science.engine.actions.followups import standard_calls
from open_science.engine.audit import audit_store as audit_store
from open_science.engine.interaction import (
    InboxEntry,
    WorkflowProgress,
    boundary,
    freeze,
    pending,
)
from open_science.engine.lifecycle import finish_run, lifecycle, start_run
from open_science.engine.rounds.executor import (
    record_component_failure,
    run_round,
)
from open_science.engine.runtime.budget import BudgetExhausted, BudgetGuard
from open_science.engine.runtime.locking import run_lock
from open_science.engine.runtime.operation_journal import OperationJournal, add_usage
from open_science.engine.runtime.session import WorkflowSession
from open_science.engine.runtime.telemetry import emit, runtime_observation
from open_science.engine.storage.result_store import ResultStore


class RoundIntent(Contract):
    """Durable dispatch and budget reservation before external work begins."""

    run_id: str
    round_index: int = Field(ge=0)
    checkpoint_revision: int = Field(ge=0)
    planned_calls: tuple[str, ...]
    reserved_usage: ResourceUsage


def _controller(config: RunConfig, components: ComponentSet) -> WorkflowController:
    binding = components.workflow
    if (
        binding.config_digest != config.workflow.content_digest()
        or binding.name != config.workflow.controller
    ):
        raise ValueError("Workflow configuration differs from assembled controller")
    return binding.controller


def _planned_calls(
    config: RunConfig, state: Checkpoint, components: ComponentSet, step: Dispatch
) -> list[tuple[str, BaseComponent]]:
    """Reserve the first indivisible operation. Followups check their own bounds."""
    prefix = f"{state.run_id}/{state.next_round}"
    operation = step.operation
    task_type = config.problem.task_type
    if isinstance(operation, (SearchBatch, SearchOperation)):
        action = (
            operation.actions[0] if isinstance(operation, SearchBatch) else operation
        )
        branch = "batch/0/" if isinstance(operation, SearchBatch) else ""
        prefix += f"/action/workflow/{branch}0/{action.kind}"
        if action.kind not in (
            "experiment",
            "evaluate_idea",
            "guidance",
            "guidance_batch",
        ):
            return []
        strategy = components.execution.generation_strategies().get(
            action.generation_strategy
        )
        return standard_calls(
            components,
            task_type,
            prefix,
            action,
            direct_rewrite=strategy is not None and not strategy.requires_idea,
        )
    if operation != "prepare":
        raise ValueError("Start a workflow with prepare or a host operation")
    return standard_calls(components, task_type, prefix)


def create_run(
    root: Path,
    config: RunConfig,
    *,
    components: ComponentSet,
) -> ResultStore:
    config = RunConfig.model_validate_json(config.model_dump_json())
    validate_components(components)
    controller = _controller(config, components)
    task_spec = components.registry.get(config.problem.task_type)
    store = ResultStore(root, create=True)
    try:
        run_id = uuid.uuid4().hex
        state = Checkpoint(
            run_id=run_id,
            config_digest=config.content_digest(),
            archive=Archive(problem_id=config.problem.id),
        )
        with store.transaction():
            store.set_meta("config", config)
            store.set_meta(
                "manifest",
                {
                    "run_id": run_id,
                    "schema_version": SCHEMA_VERSION,
                    "mode": components.mode(config.problem.task_type),
                    "framework_version": __version__,
                    "seed": config.seed,
                    "config_digest": config.content_digest(),
                    "workflow": {
                        "name": config.workflow.controller,
                        "version": controller.version,
                    },
                    "component_digest": component_digest(
                        components, config.problem.task_type
                    ),
                    "task_spec": task_spec.model_dump(mode="json"),
                    "versions": versions(),
                    "notice": "Component modes and versions are recorded individually.",
                    "components": [
                        c.describe().model_dump(mode="json")
                        for c in (
                            components.idea,
                            components.execution,
                            components.evolve,
                            components.registry.evaluator(config.problem.task_type),
                        )
                    ],
                },
            )
            store.put("problems", config.problem.id, config.problem)
            store.save_checkpoint(state)
            store.log(
                {
                    "event": "run_created",
                    "run_id": run_id,
                    "mode": components.mode(config.problem.task_type),
                }
            )
        journal = OperationJournal(store.root)
        journal.close()
        store.export()
        return store
    except BaseException:
        store.close()
        raise


def _execute_locked(
    store: ResultStore,
    *,
    steps: int | None = None,
    components: ComponentSet,
    after_round: Callable[[int], None] | None = None,
    journal: OperationJournal,
) -> dict[str, Any]:
    """Execute outside the authoritative write transaction, then seal atomically."""
    if steps is not None and steps < 1:
        raise ValueError("steps must be positive")
    config = store.config()
    validate_components(components)
    audit_store(store, components)
    controller = _controller(config, components)
    descriptor = store.meta("manifest").get("workflow")
    if descriptor and descriptor != {
        "name": config.workflow.controller,
        "version": controller.version,
    }:
        raise ValueError("Workflow version differs from the frozen run")
    state = store.checkpoint()
    hooks = lifecycle(components)
    guard = BudgetGuard(config.budget, state.elapsed_s)
    if state.status in ("completed", "stopped"):
        finish_run(store, state, components, journal, guard, hooks)
        audit_store(store, components)
        return store.export()
    start_run(store, state, hooks)
    performed = 0
    commands: tuple[InboxEntry, ...] = ()
    terminal_input: Delivery | None = None
    try:
        while state.next_round < config.max_rounds:
            fatal_error: str | None = None
            intent_id = f"{state.run_id}/{state.next_round}"
            entries = pending(store)
            reason, delivery = boundary(store, state.next_round, entries)
            if reason:
                commands = tuple(item for item in entries if item.command)
                state = state.model_copy(
                    update={
                        "status": "stopped" if reason == "user_stop" else "paused",
                        "stop_reason": reason,
                    }
                )
                break
            state = state.model_copy(update={"status": "ready", "stop_reason": None})
            prior = store.latest("workflow_progress", WorkflowProgress)
            view = WorkflowView(
                run_id=state.run_id,
                round_index=state.next_round,
                max_rounds=config.max_rounds,
                budget=config.budget,
                cost_ledger=state.cost_ledger,
                archive=state.archive,
                candidate_ids=state.candidate_ids,
                parent_ids=state.next_parent_ids,
                state=prior.state if prior else {},
                messages=delivery.messages,
            )
            if store.contains("workflow_dispatch", intent_id):
                step = store.get("workflow_dispatch", intent_id, Dispatch)
            else:
                first = controller.advance(view.model_copy(deep=True))
                if isinstance(first, Finish):
                    terminal_input = delivery
                    state = state.model_copy(
                        update={"status": "completed", "stop_reason": first.reason}
                    )
                    break
                if not isinstance(first, Dispatch):
                    raise ValueError(
                        "Workflow must dispatch work or finish at round start"
                    )
                step = first
            try:
                calls = _planned_calls(config, state, components, step)
                if (
                    config.budget.tokens is not None
                    and state.cost_ledger.tokens >= config.budget.tokens
                    and any(not component.token_usage_bounded for _, component in calls)
                ):
                    raise BudgetExhausted("tokens")
                if (
                    config.budget.llm_calls is not None
                    and state.cost_ledger.llm_calls >= config.budget.llm_calls
                    and any(not component.llm_calls_bounded for _, component in calls)
                ):
                    raise BudgetExhausted("llm_calls")
                bound = journal.projected_usage(calls)
                guard.check(state.cost_ledger, **bound.model_dump())
            except BudgetExhausted as exc:
                state = state.model_copy(
                    update={
                        "status": "stopped",
                        "stop_reason": f"budget_exhausted:{exc}",
                    }
                )
                break
            revision = store.checkpoint_revision()
            intended = RoundIntent(
                run_id=state.run_id,
                round_index=state.next_round,
                checkpoint_revision=revision,
                planned_calls=tuple(op for op, _ in calls),
                # An intent identifies the original reservation. Journal receipts
                # refine the guard's projection, never the sealed dispatch plan.
                reserved_usage=add_usage(
                    component.usage_bound for _, component in calls
                ),
            )
            if store.contains("round_intents", intent_id):
                previous = store.get("round_intents", intent_id, RoundIntent)
                if (
                    previous.run_id != intended.run_id
                    or previous.round_index != intended.round_index
                    or previous.planned_calls != intended.planned_calls
                    or previous.reserved_usage != intended.reserved_usage
                ):
                    raise ValueError("pending round intent differs from this run")
            else:
                with store.transaction(expected_revision=revision):
                    store.put("round_intents", intent_id, intended)
                    freeze(store, delivery)
                    store.put("workflow_dispatch", intent_id, step)
            workflow = WorkflowSession(controller, view, step)
            staged = store.snapshot()
            try:
                with staged.transaction():
                    try:
                        state = run_round(
                            staged,
                            config,
                            state,
                            components,
                            journal,
                            workflow=workflow,
                        )
                    except ComponentError as exc:
                        latest_state = staged.latest(
                            "search_state_updates", AlgorithmStateUpdate
                        )
                        if latest_state is not None and (
                            state.algorithm_state is None
                            or latest_state.state.revision
                            > state.algorithm_state.revision
                        ):
                            state = state.model_copy(
                                update={"algorithm_state": latest_state.state}
                            )
                        state = record_component_failure(
                            staged, config, state, components, journal, exc
                        )
                        if exc.fatal:
                            fatal_error = exc.category
                        else:
                            state = workflow.component_failed(staged, state)
                    if state.status in ("stopped", "completed", "paused"):
                        # Preserve a method-owned stop such as an initialization
                        # failure; the loop stops after this checkpoint lands.
                        state = state.model_copy(update={"elapsed_s": guard.elapsed()})
                    else:
                        state = state.model_copy(
                            update={
                                "elapsed_s": guard.elapsed(),
                                "status": "ready",
                                "stop_reason": None,
                            }
                        )
                    state = Checkpoint.model_validate_json(state.model_dump_json())
                    if fatal_error:
                        state = state.model_copy(
                            update={
                                "status": "stopped",
                                "stop_reason": f"fatal:{fatal_error}",
                            }
                        )
                with store.transaction(expected_revision=revision):
                    store.apply_snapshot(staged, expected_revision=revision)
                    store.save_checkpoint(state)
            finally:
                staged.close()
            observation = OperationContext(
                run_id=state.run_id,
                operation_id=f"{state.run_id}/observer",
                round_index=state.next_round - 1,
                run_dir=str(store.root),
            )
            try:
                store.export()
            except Exception:
                emit(observation, "export_failed", category="observer_failure")
            performed += 1
            if after_round is not None:
                try:
                    after_round(state.next_round)
                except Exception:
                    emit(observation, "progress_failed", category="observer_failure")
            if fatal_error or state.status in ("stopped", "paused", "completed"):
                break
            if journal.exceeded_bounds():
                state = state.model_copy(
                    update={
                        "status": "stopped",
                        "stop_reason": "component_usage_bound_exceeded",
                    }
                )
                break
            if guard.elapsed() >= config.budget.wall_clock_s:
                state = state.model_copy(
                    update={
                        "status": "stopped",
                        "stop_reason": "budget_exhausted:wall_clock",
                    }
                )
                break
            if steps is not None and performed >= steps:
                break
        if state.status == "ready":
            finished = state.next_round >= config.max_rounds
            state = state.model_copy(
                update={
                    "status": "completed" if finished else "paused",
                    "stop_reason": "max_rounds" if finished else "step_limit",
                }
            )
    except KeyboardInterrupt:
        commands = ()
        terminal_input = None
        state = store.checkpoint().model_copy(
            update={
                "status": "paused",
                "stop_reason": "cancelled",
            }
        )
    with store.transaction():
        if terminal_input is not None:
            freeze(store, terminal_input)
            store.put(
                "workflow_progress",
                f"{state.run_id}/{state.next_round}",
                WorkflowProgress(
                    round_index=state.next_round, finish=state.stop_reason
                ),
            )
        for item in commands:
            store.put("inbox_consumed", item.message.id, item)
        state = state.model_copy(update={"elapsed_s": guard.elapsed()})
        store.save_checkpoint(state)
        store.log(
            {
                "event": "run_stopped",
                "run_id": state.run_id,
                "status": state.status,
                "stop_reason": state.stop_reason,
            }
        )
    finish_run(store, state, components, journal, guard, hooks)
    audit_store(store, components)
    return store.export()


def execute(
    store: ResultStore,
    *,
    steps: int | None = None,
    components: ComponentSet,
    after_round: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    with run_lock(store.root):
        journal = OperationJournal(store.root)
        try:
            remaining = max(
                0.0, store.config().budget.wall_clock_s - store.checkpoint().elapsed_s
            )
            with runtime_observation(
                console=after_round is not None, deadline=monotonic() + remaining
            ):
                return _execute_locked(
                    store,
                    steps=steps,
                    components=components,
                    after_round=after_round,
                    journal=journal,
                )
        finally:
            journal.close()
