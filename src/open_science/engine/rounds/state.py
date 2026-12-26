"""Shared round state, initialization, live proposals and selection."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from open_science.core.contracts import (
    Archive,
    ArchiveDirective,
    Candidate,
    Checkpoint,
    CostEvent,
    CostStage,
    FailureRecord,
    ImprovementContext,
    ResourceUsage,
    RunConfig,
    SearchContext,
    TaskTypeSpec,
    TraceRecord,
    canonical_json,
    digest,
)
from open_science.core.protocols.components import (
    BaseComponent,
    ComponentSet,
    DefaultInitializer,
    OperationContext,
)
from open_science.core.rules.composition import resolve_initializer
from open_science.core.rules.invariants import (
    ContractViolation,
    ledger_for,
    validate_feedback_usage,
)
from open_science.core.schemas.search_control import (
    AlgorithmState,
    AlgorithmStateUpdate,
    BatchArchiveDirective,
    PopulationMember,
    SearchDecisionStep,
    SearchEventInput,
    SearchFollowupHandoff,
    SearchOperationReceipt,
    SearchPlacement,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.actions.events import run_search_event
from open_science.engine.actions.followups import FollowupState
from open_science.engine.actions.runtime import SearchActionRuntime
from open_science.engine.rounds import evolve_api
from open_science.engine.rounds.initialization import (
    ensure_initialization,
    record_initialization_failure,
)
from open_science.engine.rounds.steering import improvement_from
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.runtime.telemetry import bind_reporter
from open_science.engine.storage.result_store import ResultStore


@dataclass
class _RoundRun:
    """Everything one round shares, including the checkpoint it advances."""

    store: ResultStore
    config: RunConfig
    components: ComponentSet
    journal: OperationJournal
    state: Checkpoint
    index: int
    spec: TaskTypeSpec
    cid: str

    def context(self, stage: str) -> OperationContext:
        return bind_reporter(
            OperationContext(
                run_id=self.state.run_id,
                operation_id=f"{self.state.run_id}/{self.index}/{stage}",
                round_index=self.index,
                max_rounds=self.config.max_rounds,
                seed=self.config.seed,
                run_dir=str(self.store.root),
                candidate_id=self.cid,
                budget=self.config.budget,
                history=self.store.records,
            )
        )

    def candidates(self) -> tuple[Candidate, ...]:
        return self.store.records("candidates", Candidate)

    def search(
        self, candidates: tuple[Candidate, ...], *, with_trials: bool = True
    ) -> SearchContext:
        return SearchContext(
            candidates=candidates,
            trials=(
                self.store.records("search_trials", SearchTrial) if with_trials else ()
            ),
            task_spec=self.spec,
            archive_max_entries=self.config.archive_max_entries,
            archive_max_per_entry=self.config.archive_max_per_entry,
        )


@dataclass
class _LiveProposal:
    """Outcome of the optional live event session, before its decision lands."""

    step: SearchDecisionStep | None
    runtime: SearchActionRuntime | None
    state: FollowupState
    operations: tuple[SearchOperationReceipt, ...]
    candidates: tuple[Candidate, ...]


def _cost(
    run_id: str,
    round_index: int,
    stage: CostStage,
    owner: str,
    component: BaseComponent,
    usage: ResourceUsage,
    *,
    operation_id: str | None = None,
) -> CostEvent:
    return CostEvent(
        operation_id=operation_id or f"{run_id}/{round_index}/{stage}",
        stage=stage,
        owner_id=owner,
        producer=component.producer(),
        **usage.model_dump(),
    )


def _put_cost(
    store: ResultStore,
    run_id: str,
    round_index: int,
    stage: CostStage,
    owner: str,
    component: BaseComponent,
    usage: ResourceUsage,
    *,
    operation_id: str,
) -> None:
    """Record one journaled attempt, omitting no-op usage."""
    if usage == ResourceUsage(operation_units=0):
        return
    event = _cost(
        run_id,
        round_index,
        stage,
        owner,
        component,
        usage,
        operation_id=operation_id,
    )
    store.put("cost_events", event.id, event)


def _archive_with_costs(store: ResultStore, state: Checkpoint) -> Archive:
    """Keep archive receipts equal to residents plus every Module 3 event."""
    events = store.records("cost_events", CostEvent)
    resident_costs = {
        event_id
        for entry in state.archive.entries
        for member in entry.candidate_ids
        for event_id in store.get("candidates", member, Candidate).cost_event_ids
    }
    return state.archive.model_copy(
        update={
            "cost_event_ids": tuple(
                sorted(
                    event.id
                    for event in events
                    if event.id in resident_costs or event.stage == "evolve"
                )
            )
        }
    )


def _persist_selection(
    store: ResultStore,
    state: Checkpoint,
    directive: ArchiveDirective,
    source: Candidate,
    known: tuple[Candidate, ...],
    operation_id: str,
    round_index: int,
) -> ImprovementContext | None:
    """Persist a recovery handoff so the checkpoint cursor stays auditable."""
    improvement = improvement_from(
        directive,
        source,
        {candidate.candidate_id: candidate for candidate in known},
        {trace.id: trace for trace in store.records("traces", TraceRecord)},
    )
    if improvement is not None:
        handoff = SearchFollowupHandoff(
            operation_id=operation_id,
            round_index=round_index,
            next_improvement=improvement,
        )
        store.put("search_followup_handoffs", operation_id, handoff)
    return improvement


def _retain_cursor(
    store: ResultStore,
    state: Checkpoint,
    known: tuple[Candidate, ...],
) -> ImprovementContext | None:
    """Keep the previous decision when a failed round produced no new one."""
    decided = [
        candidate
        for candidate in known
        if store.contains("search_decisions", candidate.candidate_id)
    ]
    if not decided:
        return None
    source = decided[-1]
    directive = store.get("search_decisions", source.candidate_id, ArchiveDirective)
    improvement = improvement_from(
        directive,
        source,
        {candidate.candidate_id: candidate for candidate in known},
        {trace.id: trace for trace in store.records("traces", TraceRecord)},
    )
    if improvement is not None:
        operation_id = f"{state.run_id}/{state.next_round}/failure_cursor"
        store.put(
            "search_followup_handoffs",
            operation_id,
            SearchFollowupHandoff(
                operation_id=operation_id,
                round_index=state.next_round,
                next_improvement=improvement,
            ),
        )
    return improvement


def _failure_ids(store: ResultStore) -> tuple[str, ...]:
    return tuple(failure.id for failure in store.records("failures", FailureRecord))


def _save_algorithm_state(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet,
    algorithm_state: AlgorithmState | None,
    operations: tuple[SearchOperationReceipt, ...],
) -> None:
    if algorithm_state is not None:
        algorithm_state = AlgorithmState.model_validate(algorithm_state)
        schema = components.evolve.algorithm_state_schema()
        if schema is None:
            raise ContractViolation("Module 3 returned unregistered algorithm state")
        method, version, model = schema
        if (
            algorithm_state.method != method
            or algorithm_state.version != version
            or algorithm_state.problem_id != config.problem.id
        ):
            raise ContractViolation("algorithm state schema or problem mismatch")
        model.model_validate_json(canonical_json(algorithm_state.payload))
    if algorithm_state == state.algorithm_state:
        return
    if algorithm_state is None or algorithm_state.revision != (
        state.algorithm_state.revision + 1 if state.algorithm_state else 1
    ):
        raise ContractViolation("algorithm state revision must advance once")
    store.put(
        "search_state_updates",
        str(algorithm_state.revision),
        AlgorithmStateUpdate(
            round_index=state.next_round,
            previous_revision=state.algorithm_state.revision
            if state.algorithm_state
            else 0,
            state=algorithm_state,
            operation_ids=tuple(item.operation_id for item in operations),
        ),
    )


def _reselect_after_failure(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet,
    search: SearchContext,
) -> Checkpoint:
    """Advance prepared selections after either a failed component or experiment."""
    next_improvement = state.next_improvement
    known = store.records("candidates", Candidate)
    if known:
        search = search.model_copy(
            update={
                "candidates": known,
                "trials": store.records("search_trials", SearchTrial),
            }
        )
        reselection = components.evolve.reselect_after_failure(
            state.archive,
            known[-1],
            search,
            state.algorithm_state,
            context=OperationContext(
                run_id=state.run_id,
                operation_id=f"{state.run_id}/{state.next_round}/failed_selection",
                round_index=state.next_round,
                seed=config.seed,
                run_dir=str(store.root),
                history=store.records,
            ),
        )
        if reselection is not None:
            if reselection.usage != ResourceUsage(operation_units=0):
                raise ContractViolation("failure reselection must have zero cost")
            reselection = evolve_api.validate_result(
                evolve_api.EvolveInput(
                    archive=state.archive,
                    candidate=known[-1],
                    search=search,
                    algorithm_state=state.algorithm_state,
                    population_members=store.records(
                        "population_members", PopulationMember
                    ),
                ),
                reselection,
                components.evolve,
            )
            failed_id = digest(
                {"run": state.run_id, "seed": config.seed, "round": state.next_round}
            )
            store.put("failed_selections", failed_id, reselection)
            next_improvement = improvement_from(
                reselection,
                known[-1],
                {item.candidate_id: item for item in known},
                {item.id: item for item in store.records("traces", TraceRecord)},
            )
            if next_improvement is not None:
                handoff = SearchFollowupHandoff(
                    operation_id=f"{state.run_id}/{state.next_round}/failed_selection",
                    round_index=state.next_round,
                    next_improvement=next_improvement,
                )
                store.put("search_followup_handoffs", handoff.operation_id, handoff)
            next_state = components.evolve.bootstrap_algorithm_state(
                reselection, state.algorithm_state, config.problem.id
            )
            _save_algorithm_state(store, config, state, components, next_state, ())
            state = state.model_copy(update={"algorithm_state": next_state})
            next_id = digest(
                {
                    "run": state.run_id,
                    "seed": config.seed,
                    "round": state.next_round + 1,
                }
            )
            placement = components.evolve.placement_for_selection(
                SearchEventInput(
                    phase="before_round",
                    round_index=state.next_round + 1,
                    archive=state.archive,
                    search=search,
                    candidate=known[-1],
                    algorithm_state=next_state,
                    population_members=store.records(
                        "population_members", PopulationMember
                    ),
                ),
                reselection,
                next_id,
            )
            if placement is not None:
                store.put("search_placements", next_id, placement)
    return state.model_copy(update={"next_improvement": next_improvement})


def _apply_followup_state(work: _RoundRun, state: FollowupState) -> None:
    work.state = work.state.model_copy(
        update={
            "archive": state.archive,
            "next_improvement": state.next_improvement,
            "candidate_ids": state.candidate_ids,
        }
    )


def _ensure_population_members(work: _RoundRun) -> None:
    """Backfill older runs, then guarantee every benchmark seed has a member."""
    candidates = work.candidates()
    _backfill_population_members(work.store, work.state, work.config, candidates)
    for seed_candidate in candidates:
        if (
            seed_candidate.lineage.operator.operator_id == "BenchmarkSeed"
            and not work.store.contains(
                "population_members", seed_candidate.candidate_id
            )
        ):
            work.store.put(
                "population_members",
                seed_candidate.candidate_id,
                PopulationMember(
                    member_id=seed_candidate.candidate_id,
                    candidate_id=seed_candidate.candidate_id,
                    island=0,
                    created_round=0,
                ),
            )


def _initialize_first_round(work: _RoundRun, candidates: tuple[Candidate, ...]) -> bool:
    """Run a method-owned initializer before the historical seed bootstrap.

    Returns ``False`` when initialization stopped the run; the caller must
    return the stopped checkpoint without entering the normal round.
    """
    if work.index != 0 or not candidates or work.state.next_improvement is not None:
        return True
    initializer = resolve_initializer(work.components)
    if type(initializer) is DefaultInitializer:
        # Preserve the historical, receipt-free bootstrap path exactly.
        _bootstrap_first_round(work, candidates)
        return True
    try:
        work.state = ensure_initialization(
            work.store,
            work.config,
            work.state,
            work.components,
            work.journal,
            initializer=initializer,
        )
    except Exception as exc:  # noqa: BLE001 - persisted as a method failure
        work.state = record_initialization_failure(
            work.store, work.state, initializer, work.journal, exc
        )
        return False
    return True


def _bootstrap_first_round(work: _RoundRun, candidates: tuple[Candidate, ...]) -> None:
    """Let Module 3 select its initial parent from measured seed evidence."""
    if work.index != 0 or not candidates or work.state.next_improvement is not None:
        return
    source = candidates[-1]
    initial = work.components.evolve.bootstrap_search(
        work.state.archive,
        source,
        SearchContext(
            candidates=candidates,
            task_spec=work.spec,
            archive_max_entries=work.config.archive_max_entries,
            archive_max_per_entry=work.config.archive_max_per_entry,
        ),
        context=work.context("bootstrap"),
    )
    if initial is None:
        return
    if initial.usage != ResourceUsage(operation_units=0):
        raise ContractViolation("bootstrap_search must be pure and zero cost")
    validate_feedback_usage(
        initial.used_feedback_ids,
        tuple(fb.id for candidate in candidates for fb in candidate.feedbacks),
        label="bootstrap search decision",
    )
    improvement = improvement_from(
        initial,
        source,
        {candidate.candidate_id: candidate for candidate in candidates},
        {trace.id: trace for trace in work.store.records("traces", TraceRecord)},
    )
    work.store.put("search_decisions", source.candidate_id, initial)
    if improvement is not None:
        work.store.put("improvement_contexts", source.candidate_id, improvement)
    work.state = work.state.model_copy(update={"next_improvement": improvement})
    bootstrap_state = work.components.evolve.bootstrap_algorithm_state(
        initial, work.state.algorithm_state, work.config.problem.id
    )
    _save_algorithm_state(
        work.store, work.config, work.state, work.components, bootstrap_state, ()
    )
    work.state = work.state.model_copy(update={"algorithm_state": bootstrap_state})


def _before_round_event(
    work: _RoundRun, candidates: tuple[Candidate, ...]
) -> SearchEventInput:
    return SearchEventInput(
        phase="before_round",
        round_index=work.index,
        archive=work.state.archive,
        search=work.search(candidates),
        candidate=candidates[-1] if candidates else None,
        previous_operations=work.store.records(
            "search_operations", SearchOperationReceipt
        ),
        population_members=work.store.records("population_members", PopulationMember),
        algorithm_state=work.state.algorithm_state,
    )


def _run_before_round_actions(
    work: _RoundRun,
    event: SearchEventInput,
    candidates: tuple[Candidate, ...],
) -> tuple[FollowupState, tuple[SearchOperationReceipt, ...], tuple[Candidate, ...]]:
    state, operations = run_search_event(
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
    if operations:
        _apply_followup_state(work, state)
        candidates = work.candidates()
    return state, operations, candidates


def _run_live_proposal(
    work: _RoundRun,
    event: SearchEventInput,
    state: FollowupState,
    operations: tuple[SearchOperationReceipt, ...],
    candidates: tuple[Candidate, ...],
) -> _LiveProposal:
    """Open Module 3's optional request/response session for this boundary."""
    if not candidates:
        return _LiveProposal(None, None, state, operations, candidates)
    live_event = event.model_copy(
        update={
            "archive": work.state.archive,
            "search": event.search.model_copy(update={"candidates": candidates}),
            "candidate": candidates[-1],
            "previous_operations": work.store.records(
                "search_operations", SearchOperationReceipt
            ),
            "population_members": work.store.records(
                "population_members", PopulationMember
            ),
            "algorithm_state": work.state.algorithm_state,
        }
    )
    runtime = SearchActionRuntime(
        work.store,
        work.config,
        work.state.run_id,
        work.components,
        work.journal,
        live_event,
        state,
        round_candidate_id=work.cid,
    )
    step = asyncio.run(
        work.components.evolve.run_event(
            live_event, runtime, context=work.context("evolve/runtime")
        )
    )
    if step is not None:
        step = SearchDecisionStep.model_validate(step)
    if runtime.results:
        state = runtime.state
        operations += runtime.results
        candidates = work.candidates()
        _apply_followup_state(work, state)
    return _LiveProposal(step, runtime, state, operations, candidates)


def _apply_batch_decision(
    work: _RoundRun, live: _LiveProposal, aggregate: BatchArchiveDirective
) -> None:
    """Seal one round-level batch: its selected directive becomes the handoff."""
    assert live.runtime is not None
    batch_id = aggregate.batch_id
    stored = (
        work.store.get("search_batches", batch_id, BatchArchiveDirective)
        if work.store.contains("search_batches", batch_id)
        else None
    )
    if stored != aggregate:
        raise ContractViolation("live batch differs from its stored decision")
    selected = next(
        item
        for item in aggregate.branches
        if item.branch_index == aggregate.selected_branch
    )
    if selected.candidate_id is None:
        raise ContractViolation("selected batch branch has no candidate")
    known = {item.candidate_id: item for item in live.runtime.event.search.candidates}
    source = known.get(selected.candidate_id) or work.store.get(
        "candidates", selected.candidate_id, Candidate
    )
    directive = aggregate.directive
    work.store.put("round_selections", f"{work.state.run_id}/{work.index}", directive)
    traces = {
        known[cid].evaluation.trace_ref: work.store.get(
            "traces", known[cid].evaluation.trace_ref, TraceRecord
        )
        for cid in (source.candidate_id,)
        + directive.next_parent_ids
        + directive.next_context_ids
        if cid in known
    }
    improvement = improvement_from(directive, source, known, traces)
    if improvement is not None:
        work.store.put("improvement_contexts", source.candidate_id, improvement)
    work.state = work.state.model_copy(update={"next_improvement": improvement})
    live.state = FollowupState(
        live.state.archive, improvement, live.state.candidate_ids
    )


def _apply_live_decision(work: _RoundRun, live: _LiveProposal) -> None:
    """Seal a completed live decision and its optional next-candidate placement."""
    if live.step is None:
        return
    assert live.runtime is not None
    if (
        live.step.status != "complete"
        or (live.step.directive is None) == (live.step.batch_directive is None)
        or live.step.usage != ResourceUsage(operation_units=0)
    ):
        raise ContractViolation("live search must finish with a zero-cost decision")
    event = live.runtime.event
    if live.step.algorithm_state is not None:
        _save_algorithm_state(
            work.store,
            work.config,
            work.state,
            work.components,
            live.step.algorithm_state,
            live.runtime.results,
        )
        work.state = work.state.model_copy(
            update={"algorithm_state": live.step.algorithm_state}
        )
    if live.step.batch_directive is not None:
        _apply_batch_decision(work, live, live.step.batch_directive)
        return
    source = live.candidates[-1]
    directive = evolve_api.validate_result(
        evolve_api.EvolveInput(
            archive=work.state.archive,
            candidate=source,
            search=event.search,
            algorithm_state=event.algorithm_state,
            population_members=event.population_members,
        ),
        _require_directive(live.step.directive),
        work.components.evolve,
    )
    work.store.put("round_selections", f"{work.state.run_id}/{work.index}", directive)
    known = {item.candidate_id: item for item in live.candidates}
    selected_ids = (
        source.candidate_id,
        *directive.next_parent_ids,
        *directive.next_context_ids,
    )
    traces = {
        known[item_id].evaluation.trace_ref: work.store.get(
            "traces", known[item_id].evaluation.trace_ref, TraceRecord
        )
        for item_id in selected_ids
    }
    improvement = improvement_from(directive, source, known, traces)
    if improvement is not None:
        work.store.put(
            "improvement_contexts",
            f"{source.candidate_id}/round/{work.index}",
            improvement,
        )
    placement = work.components.evolve.placement_for_selection(
        event, directive, work.cid, context=work.context("evolve/runtime")
    )
    if placement is not None:
        placement = SearchPlacement.model_validate(placement)
        member_ids = {
            member.member_id
            for member in work.store.records("population_members", PopulationMember)
        }
        if (
            placement.candidate_id != work.cid
            or placement.source_member_id not in member_ids
        ):
            raise ContractViolation("invalid live search placement")
        work.store.put("search_placements", work.cid, placement)
    work.state = work.state.model_copy(update={"next_improvement": improvement})
    live.state = FollowupState(
        live.state.archive, improvement, live.state.candidate_ids
    )


def _controlled_event(
    work: _RoundRun,
    event: SearchEventInput,
    candidates: tuple[Candidate, ...],
) -> SearchEventInput:
    """Facts available when Module 3 decides whether the default cycle runs."""
    return event.model_copy(
        update={
            "archive": work.state.archive,
            "search": event.search.model_copy(
                update={
                    "candidates": candidates,
                    "trials": work.store.records("search_trials", SearchTrial),
                }
            ),
            "previous_operations": work.store.records(
                "search_operations", SearchOperationReceipt
            ),
            "population_members": work.store.records(
                "population_members", PopulationMember
            ),
            "algorithm_state": work.state.algorithm_state,
        }
    )


def _action_controlled_checkpoint(
    work: _RoundRun,
    event: SearchEventInput,
    state: FollowupState,
    operations: tuple[SearchOperationReceipt, ...],
) -> Checkpoint:
    if not operations:
        raise ContractViolation("action-controlled round must request an action")
    algorithm_state = work.components.evolve.reduce_event_state(
        event, operations, context=work.context("evolve/action_state")
    )
    _save_algorithm_state(
        work.store,
        work.config,
        work.state,
        work.components,
        algorithm_state,
        operations,
    )
    work.store.log(
        {
            "event": "action_controlled_round",
            "run_id": work.state.run_id,
            "round": work.index,
            "operation_ids": [item.operation_id for item in operations],
        }
    )
    return work.state.model_copy(
        update={
            "next_round": work.index + 1,
            "archive": state.archive,
            "candidate_ids": state.candidate_ids,
            "failure_ids": _failure_ids(work.store),
            "cost_ledger": ledger_for(work.store.records("cost_events", CostEvent)),
            "next_improvement": state.next_improvement,
            "algorithm_state": algorithm_state,
        }
    )


def _require_directive(value: ArchiveDirective | None) -> ArchiveDirective:
    """Journal a module answer only when the optional hook produced a directive."""
    if value is None:
        raise ContractViolation("Module 3 returned no archive directive")
    return value


def _backfill_population_members(
    store: ResultStore,
    state: Checkpoint,
    config: RunConfig,
    candidates: tuple[Candidate, ...],
) -> None:
    """Upgrade a pre-ledger run inside the next round's transaction."""
    if store.records("population_members", PopulationMember):
        return
    operations = store.records("search_operations", SearchOperationReceipt)
    if not operations:
        return
    known = {candidate.candidate_id: candidate for candidate in candidates}

    def measured(candidate_id: str, round_index: int) -> None:
        if candidate_id not in known or store.contains(
            "population_members", candidate_id
        ):
            return
        placement = (
            store.get("search_placements", candidate_id, SearchPlacement)
            if store.contains("search_placements", candidate_id)
            else None
        )
        store.put(
            "population_members",
            candidate_id,
            PopulationMember(
                member_id=candidate_id,
                candidate_id=candidate_id,
                island=placement.island if placement else 0,
                source_member_id=placement.source_member_id if placement else None,
                created_round=round_index,
            ),
        )

    for candidate in candidates:
        if candidate.lineage.operator.operator_id == "BenchmarkSeed":
            measured(candidate.candidate_id, 0)
    for round_index in range(state.next_round):
        measured(
            digest({"run": state.run_id, "seed": config.seed, "round": round_index}),
            round_index,
        )
        for operation in operations:
            if operation.round_index != round_index or operation.status != "completed":
                continue
            if operation.kind in {"experiment", "evaluate_idea"}:
                if operation.primary_result_id is not None:
                    measured(operation.primary_result_id, round_index)
            elif operation.kind == "population_copy" and operation.primary_result_id:
                source_id = operation.source_ids[0]
                measured(source_id, round_index)
                source = store.get("population_members", source_id, PopulationMember)
                assert operation.target_island is not None
                store.put(
                    "population_members",
                    operation.primary_result_id,
                    PopulationMember(
                        member_id=operation.primary_result_id,
                        candidate_id=source.candidate_id,
                        island=operation.target_island,
                        source_member_id=source_id,
                        created_round=round_index,
                    ),
                )
    for candidate in candidates:
        measured(candidate.candidate_id, 0)
