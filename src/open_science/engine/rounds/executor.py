"""Dispatch controller transitions and settle failures in the host transaction."""

from __future__ import annotations

import asyncio
from typing import Any, cast

from open_science.core.contracts import (
    Admission,
    ArchiveDirective,
    Candidate,
    Checkpoint,
    CostEvent,
    CostStage,
    ExperimentResult,
    FailureRecord,
    Idea,
    ImprovementContext,
    ResourceUsage,
    RunConfig,
    SearchContext,
    TraceRecord,
    digest,
)
from open_science.core.protocols.components import (
    BaseComponent,
    ComponentSet,
    OperationContext,
)
from open_science.core.protocols.errors import (
    ComponentError,
)
from open_science.core.protocols.workflow import (
    CompleteRound,
    Dispatch,
    Finish,
    Transition,
)
from open_science.core.rules.invariants import (
    ContractViolation,
    ledger_for,
)
from open_science.core.schemas.search_control import (
    PopulationMember,
    SearchBatch,
    SearchEventInput,
    SearchOperation,
    SearchOperationReceipt,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.actions.events import run_search_event
from open_science.engine.actions.followups import FollowupState
from open_science.engine.actions.runtime import SearchActionRuntime
from open_science.engine.rounds import evolve_api
from open_science.engine.rounds.generation import (
    _generate_round_idea_with_recovery,
    _run_round_experiment_with_retry,
)
from open_science.engine.rounds.settlement import (
    _admit_candidate,
    _build_candidate,
    _commit_round,
    _propose_round_directive_with_retry,
    _run_post_round_actions,
)
from open_science.engine.rounds.state import (
    _action_controlled_checkpoint,
    _apply_batch_decision,
    _apply_followup_state,
    _apply_live_decision,
    _archive_with_costs,
    _before_round_event,
    _controlled_event,
    _cost,
    _ensure_population_members,
    _failure_ids,
    _initialize_first_round,
    _LiveProposal,
    _persist_selection,
    _put_cost,
    _require_directive,
    _reselect_after_failure,
    _retain_cursor,
    _RoundRun,
    _run_before_round_actions,
    _run_live_proposal,
    _save_algorithm_state,
)
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.runtime.session import WorkflowSession
from open_science.engine.runtime.telemetry import bind_reporter
from open_science.engine.storage.result_store import ResultStore


def _observe_failure(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet,
    journal: OperationJournal,
    context: OperationContext,
    *,
    stage: str,
    cid: str,
    known: tuple[Candidate, ...],
    failure: FailureRecord | None = None,
    result: ExperimentResult | None = None,
) -> ImprovementContext | None:
    """Let Module 3 record a stage failure and prepare the next round.

    Observation is optional and best-effort: a failing observation must not
    replace the original stage failure, so it is logged and the caller falls
    back to the zero-cost reselection hook.
    """
    evolve = components.evolve
    if not known or not evolve.supports_failure_observation():
        # Methods without the hook keep the zero-cost reselection fallback.
        return None
    source = known[-1]
    search = SearchContext(
        candidates=known,
        trials=store.records("search_trials", SearchTrial),
        task_spec=components.registry.get(config.problem.task_type),
        archive_max_entries=config.archive_max_entries,
        archive_max_per_entry=config.archive_max_per_entry,
    )
    request = evolve_api.EvolveInput(
        archive=state.archive, candidate=source, search=search
    )
    try:
        directive = journal.invoke(
            evolve,
            context,
            request.model_dump(mode="json"),
            ArchiveDirective,
            lambda: _require_directive(
                evolve.observe_failure(
                    state.archive,
                    source,
                    search,
                    stage=stage,
                    failure=failure,
                    result=result,
                    failed_candidate_id=cid,
                    context=context,
                )
            ),
        )
        directive = evolve_api.validate_result(request, directive, evolve)
    except (ComponentError, ContractViolation, ValueError) as exc:
        usage = exc.usage if isinstance(exc, ComponentError) else ResourceUsage()
        _put_cost(
            store,
            state.run_id,
            context.round_index,
            "evolve",
            f"archive:{config.problem.id}",
            evolve,
            usage,
            operation_id=context.operation_id,
        )
        store.log(
            {
                "event": "failure_observation_failed",
                "round": context.round_index,
                "candidate_id": cid,
                "error": str(exc),
            }
        )
        return None
    _put_cost(
        store,
        state.run_id,
        context.round_index,
        "evolve",
        f"archive:{config.problem.id}",
        evolve,
        directive.usage,
        operation_id=context.operation_id,
    )
    return _persist_selection(
        store,
        state,
        directive,
        source,
        known,
        context.operation_id,
        context.round_index,
    )


def _failed_experiment_checkpoint(
    work: _RoundRun,
    result: ExperimentResult,
    candidates: tuple[Candidate, ...],
    operations: tuple[SearchOperationReceipt, ...],
) -> Checkpoint:
    trial = SearchTrial(
        run_id=work.state.run_id,
        round_index=work.index,
        operation_id=f"{work.state.run_id}/{work.index}/execution",
        candidate_id=work.cid,
        parent_ids=work.state.next_parent_ids,
        status="failed",
        failure_ids=tuple(item.id for item in result.failures),
    )
    work.store.put("search_trials", trial.id, trial)
    work.store.log(
        {
            "event": "experiment_failed",
            "round": work.index,
            "candidate_id": work.cid,
            "stage": result.failures[-1].stage if result.failures else "evaluator",
            "termination_reason": result.termination_reason,
        }
    )
    event = SearchEventInput(
        phase="experiment_failed",
        round_index=work.index,
        archive=work.state.archive,
        search=work.search(candidates),
        candidate=candidates[-1] if candidates else None,
        experiment=result,
        previous_operations=work.store.records(
            "search_operations", SearchOperationReceipt
        ),
        population_members=work.store.records("population_members", PopulationMember),
        algorithm_state=work.state.algorithm_state,
    )
    recovered, failed_operations = run_search_event(
        work.store,
        work.config,
        work.state.run_id,
        work.components,
        work.journal,
        event,
        FollowupState(
            work.state.archive, work.state.next_improvement, work.state.candidate_ids
        ),
    )
    all_operations = operations + failed_operations
    algorithm_state = work.components.evolve.reduce_event_state(
        event, all_operations, context=work.context("evolve/failed_state")
    )
    _save_algorithm_state(
        work.store,
        work.config,
        work.state,
        work.components,
        algorithm_state,
        all_operations,
    )
    work.state = work.state.model_copy(
        update={
            "archive": recovered.archive,
            "next_improvement": recovered.next_improvement,
            "candidate_ids": recovered.candidate_ids,
            "algorithm_state": algorithm_state,
        }
    )
    observed = _observe_failure(
        work.store,
        work.config,
        work.state,
        work.components,
        work.journal,
        work.context("evolve/failure"),
        stage="execution",
        cid=work.cid,
        known=work.candidates(),
        result=result,
    )
    if observed is None:
        work.state = _reselect_after_failure(
            work.store, work.config, work.state, work.components, event.search
        )
    work.state = work.state.model_copy(
        update={"archive": _archive_with_costs(work.store, work.state)}
    )
    return work.state.model_copy(
        update={
            "next_round": work.index + 1,
            "failure_ids": _failure_ids(work.store),
            "cost_ledger": ledger_for(work.store.records("cost_events", CostEvent)),
            "candidate_ids": recovered.candidate_ids,
        }
    )


def _prepare_cycle(work: _RoundRun) -> tuple[_LiveProposal, SearchEventInput]:
    candidates = work.candidates()
    before = _before_round_event(work, candidates)
    state, operations, candidates = _run_before_round_actions(work, before, candidates)
    live = _run_live_proposal(work, before, state, operations, candidates)
    _apply_live_decision(work, live)
    return live, _controlled_event(work, before, live.candidates)


def _settle_measurement(
    work: _RoundRun, idea: Idea, result: ExperimentResult, live: _LiveProposal
) -> Checkpoint:
    """The host owns provenance, admissions and state, even for custom workflows."""
    candidate, search = _build_candidate(work, work.cid, idea, result, live.candidates)
    directive, search, operations, evolve_stage = _propose_round_directive_with_retry(
        work, candidate, search, result, live.operations
    )
    archive, admission, improvement = _admit_candidate(
        work, candidate, idea, search, directive, stage=evolve_stage
    )
    followup, algorithm_state = _run_post_round_actions(
        work,
        candidate,
        idea,
        result,
        search,
        archive,
        admission,
        directive,
        improvement,
        operations,
    )
    return _commit_round(work, followup, algorithm_state)


def _action_session(work: _RoundRun) -> SearchActionRuntime:
    return SearchActionRuntime(
        work.store,
        work.config,
        work.state.run_id,
        work.components,
        work.journal,
        _before_round_event(work, work.candidates()),
        FollowupState(
            work.state.archive, work.state.next_improvement, work.state.candidate_ids
        ),
        round_candidate_id=work.cid,
        phase="workflow",
        origin="workflow",
    )


MAX_TRANSITIONS_PER_ROUND = 514


def run_round(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet,
    journal: OperationJournal,
    *,
    workflow: WorkflowSession,
) -> Checkpoint:
    """Dispatch one bounded workflow. A measured result cannot skip settlement."""
    index = state.next_round
    work = _RoundRun(
        store=store,
        config=config,
        components=components,
        journal=journal,
        state=state,
        index=index,
        spec=components.registry.get(config.problem.task_type),
        cid=digest({"run": state.run_id, "seed": config.seed, "round": index}),
    )
    _ensure_population_members(work)
    if not _initialize_first_round(work, work.candidates()):
        return work.state
    live = None
    idea = None
    steering = None
    result = None
    runtime = None
    checkpoint = None
    event = None
    aggregate = None
    step: Transition = workflow.pending
    for _ in range(MAX_TRANSITIONS_PER_ROUND):
        if isinstance(step, (CompleteRound, Finish)):
            if runtime is not None:
                checkpoint = _action_controlled_checkpoint(
                    work, runtime.event, runtime.state, runtime.results
                )
            if checkpoint is None:
                raise ContractViolation("Cannot commit an incomplete workflow round")
            return workflow.complete(store, checkpoint, step)
        if not isinstance(step, Dispatch):
            raise ContractViolation("Unknown workflow transition")
        op = step.operation
        phase = workflow.view.phase
        if op == "prepare" and phase == "start":
            live, event = _prepare_cycle(work)
            aggregate = live.step.batch_directive if live.step else None
            # A sealed batch owns the round. Older plugins may still claim a
            # non-batch round through their original pre-round action hook.
            phase = (
                "actions_ready"
                if aggregate is not None
                or not work.components.evolve.use_default_cycle(event)
                else "prepared"
            )
        elif op == "settle_actions" and phase == "actions_ready" and live and event:
            checkpoint = _action_controlled_checkpoint(
                work, event, live.state, live.operations
            )
            phase = "controlled"
        elif op == "idea" and phase == "prepared" and live:
            idea, steering = _generate_round_idea_with_recovery(work, live.candidates)
            phase = "idea"
        elif op == "experiment" and phase == "idea" and idea and steering and live:
            result = _run_round_experiment_with_retry(work, idea, steering)
            phase = "experiment_failed" if result.status == "failed" else "measured"
        elif op == "recover" and phase == "experiment_failed" and result and live:
            checkpoint = _failed_experiment_checkpoint(
                work, result, live.candidates, live.operations
            )
            phase = "failed"
        elif op == "evolve" and phase == "measured" and idea and result and live:
            checkpoint = _settle_measurement(work, idea, result, live)
            phase = "settled"
        elif isinstance(op, SearchOperation) and phase in ("start", "action"):
            runtime = runtime or _action_session(work)
            asyncio.run(runtime.request(op))
            _apply_followup_state(work, runtime.state)
            phase = "action"
        elif isinstance(op, SearchBatch) and phase == "start":
            runtime = _action_session(work)
            aggregate = asyncio.run(runtime.request_batch(op))
            _apply_followup_state(work, runtime.state)
            batch_live = _LiveProposal(
                None, runtime, runtime.state, runtime.results, work.candidates()
            )
            _apply_batch_decision(work, batch_live, aggregate)
            runtime.state = batch_live.state
            phase = "batch"
        else:
            raise ContractViolation(f"Invalid workflow transition from {phase}")
        step = workflow.advance(
            store,
            checkpoint or work.state,
            phase=phase,
            receipts=runtime.results if runtime else live.operations if live else (),
            batch_decision=aggregate,
            idea=idea,
            experiment=result,
            failure=result.failures[-1]
            if result and result.failures and phase == "failed"
            else None,
        )
    raise ContractViolation("Workflow exceeded the round transition limit")


def record_component_failure(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet,
    journal: OperationJournal,
    error: ComponentError,
) -> Checkpoint:
    """Persist an expected failure from any stage without discarding spent usage."""
    cid = digest({"run": state.run_id, "seed": config.seed, "round": state.next_round})
    stages: dict[str, BaseComponent] = {
        "idea": components.idea,
        "execution": components.execution,
        "evaluator": components.registry.evaluator(config.problem.task_type),
        "evolve": components.evolve,
    }
    # Recovery keeps each attempt in the journal under ``stage/suffix`` ids, so
    # the failed stage is the latest failed entry below this round's prefix.
    prefix = f"{state.run_id}/{state.next_round}/"
    failed: tuple[str, BaseComponent, str, dict[str, Any]] | None = None
    for op, entry in reversed(tuple(journal.entries().items())):
        if not op.startswith(prefix) or entry.get("status") != "failed":
            continue
        stage = op[len(prefix) :].split("/", 1)[0]
        component = stages.get(stage)
        if component is not None:
            failed = (stage, component, op, entry)
            break
    if failed is None:
        raise ContractViolation("component failure has no durable operation record")
    stage, component, op, entry = failed
    owner = f"archive:{config.problem.id}" if stage == "evolve" else cid
    usage = ResourceUsage.model_validate(entry["usage"])
    event = _cost(
        state.run_id,
        state.next_round,
        cast(CostStage, stage),
        owner,
        component,
        usage,
        operation_id=op,
    )
    store.put("cost_events", event.id, event)
    trace = TraceRecord(
        operation_id=op,
        candidate_id=cid,
        message=str(error),
        details=error.details,
        producer=component.producer(),
    )
    store.put("traces", trace.id, trace)
    failure = FailureRecord(
        candidate_id=cid, stage=stage, reason=str(error), trace_ref=trace.id
    )
    store.put("failures", failure.id, failure)
    candidate_ids = state.candidate_ids
    if store.contains("candidates", cid):
        candidate_ids += (cid,)
        store.put(
            "admissions",
            cid,
            Admission(candidate_id=cid, outcome="rejected", reason="component_failure"),
        )
    archive = _archive_with_costs(store, state)
    known = store.records("candidates", Candidate)
    failed_event = SearchEventInput(
        phase="component_failed",
        round_index=state.next_round,
        archive=archive,
        search=SearchContext(
            candidates=known,
            trials=store.records("search_trials", SearchTrial),
            task_spec=components.registry.get(config.problem.task_type),
            archive_max_entries=config.archive_max_entries,
            archive_max_per_entry=config.archive_max_per_entry,
        ),
        candidate=known[-1] if known else None,
        failure=failure,
        previous_operations=store.records("search_operations", SearchOperationReceipt),
        population_members=store.records("population_members", PopulationMember),
        algorithm_state=state.algorithm_state,
    )
    recovered, failed_operations = run_search_event(
        store,
        config,
        state.run_id,
        components,
        journal,
        failed_event,
        FollowupState(archive, state.next_improvement, candidate_ids),
    )
    algorithm_state = components.evolve.reduce_event_state(
        failed_event,
        failed_operations,
        context=OperationContext(
            run_id=state.run_id,
            round_index=state.next_round,
            seed=config.seed,
            operation_id=f"{state.run_id}/{state.next_round}/evolve/failed_state",
            history=store.records,
        ),
    )
    _save_algorithm_state(
        store, config, state, components, algorithm_state, failed_operations
    )
    state = state.model_copy(update={"algorithm_state": algorithm_state})
    state = state.model_copy(
        update={
            "archive": recovered.archive,
            "next_improvement": recovered.next_improvement,
            "candidate_ids": recovered.candidate_ids,
        }
    )
    context = bind_reporter(
        OperationContext(
            run_id=state.run_id,
            operation_id=f"{state.run_id}/{state.next_round}/evolve/failure",
            round_index=state.next_round,
            seed=config.seed,
            run_dir=str(store.root),
            budget=config.budget,
            history=store.records,
        )
    )
    observed: ImprovementContext | None = None
    if not error.fatal:
        observed = _observe_failure(
            store,
            config,
            state,
            components,
            journal,
            context,
            stage=stage,
            cid=cid,
            known=known,
            failure=failure,
        )
    if observed is None:
        state = _reselect_after_failure(
            store, config, state, components, failed_event.search
        )
    if state.next_improvement is None:
        retained = _retain_cursor(store, state, known)
        if retained is not None:
            state = state.model_copy(update={"next_improvement": retained})
    next_improvement = state.next_improvement
    store.log(
        {
            "event": "component_failed",
            "stage": stage,
            "candidate_id": cid,
            "trace_ref": trace.id,
        }
    )
    state = state.model_copy(
        update={
            "next_round": state.next_round + 1,
            "candidate_ids": recovered.candidate_ids,
            "failure_ids": _failure_ids(store),
            "archive": recovered.archive,
            "next_improvement": next_improvement,
            "algorithm_state": state.algorithm_state,
            "cost_ledger": ledger_for(store.records("cost_events", CostEvent)),
        }
    )
    return state.model_copy(update={"archive": _archive_with_costs(store, state)})
