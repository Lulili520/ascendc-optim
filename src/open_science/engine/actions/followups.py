"""Execute optional cross-module actions through the normal host ports."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

from pydantic import JsonValue

from open_science.core.contracts import (
    Archive,
    ArchiveDirective,
    Candidate,
    CostEvent,
    CostStage,
    ExperimentResult,
    Idea,
    IdeaBatch,
    IdeaBatchRecord,
    IdeaBatchRequest,
    ImprovementContext,
    ImprovementRequest,
    Lineage,
    OperatorCall,
    RunConfig,
    SearchContext,
    SourceRef,
    SteeringContext,
    TraceRecord,
    digest,
)
from open_science.core.protocols.components import (
    BaseComponent,
    BaseSearchOperationHandler,
    ComponentSet,
    OperationContext,
)
from open_science.core.protocols.errors import ComponentError
from open_science.core.rules.composition import (
    operation_handler_owners,
    operation_handlers,
)
from open_science.core.rules.invariants import ContractViolation, ledger_for
from open_science.core.rules.scoring import get_score
from open_science.core.schemas.common import Contract
from open_science.core.schemas.search_control import (
    BUILTIN_SEARCH_OPERATION_KINDS,
    BatchAdmission,
    BatchArchiveDirective,
    PopulationMember,
    SearchBatch,
    SearchControlInput,
    SearchEventInput,
    SearchFollowupHandoff,
    SearchOperation,
    SearchOperationEffect,
    SearchOperationReceipt,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.evaluation.context import generation_context
from open_science.engine.evaluation.resources import ExperimentRuntime
from open_science.engine.rounds import evolve_api, execution_api, idea_api
from open_science.engine.rounds.steering import improvement_from, steering_from
from open_science.engine.runtime.budget import BudgetExhausted, BudgetGuard
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.runtime.ordered_parallel import OrderedParallelExecutor
from open_science.engine.storage.archive_service import ArchiveService
from open_science.engine.storage.result_store import ResultStore

ReceiptStatus = Literal["completed", "skipped", "failed"]


@dataclass(frozen=True)
class FollowupState:
    archive: Archive
    next_improvement: ImprovementContext | None
    candidate_ids: tuple[str, ...]


@dataclass(frozen=True)
class _BranchResult:
    candidate: Candidate
    idea: Idea
    directive: ArchiveDirective
    receipt_id: str


@dataclass
class _ActionRunner:
    """Shared host services and request facts for one action batch."""

    store: ResultStore
    config: RunConfig
    run_id: str
    index: int
    components: ComponentSet
    journal: OperationJournal
    control: SearchControlInput | SearchEventInput
    known: dict[str, Candidate]
    custom_handlers: dict[str, BaseSearchOperationHandler]
    handler_owners: dict[str, CostStage]
    offset: int
    phase: str
    branch: int | None = None
    seed: int | None = None

    def operation_id(self, position: int, action: SearchOperation) -> tuple[str, str]:
        base = f"{self.offset + position}/{action.kind}"
        if self.branch is not None:
            base = f"batch/{self.branch}/{base}"
        if self.phase:
            base = f"{self.phase}/{base}"
        return f"{self.run_id}/{self.index}/action/{base}", base

    def context(self, base: str) -> OperationContext:
        context = _context(self.store, self.config, self.run_id, self.index, base)
        return context.model_copy(
            update={
                "seed": self.seed if self.seed is not None else context.seed,
                "candidate_id": (
                    self.control.candidate.candidate_id
                    if self.control.candidate is not None
                    else None
                ),
            }
        )

    def budget_allows(self, calls: list[tuple[str, BaseComponent]]) -> bool:
        return _budget_allows(self.store, self.config, self.journal, calls)

    def put(self, receipt: SearchOperationReceipt) -> None:
        self.store.put("search_operations", receipt.operation_id, receipt)


def _context(
    store: ResultStore, config: RunConfig, run_id: str, index: int, path: str
) -> OperationContext:
    return OperationContext(
        run_id=run_id,
        operation_id=f"{run_id}/{index}/action/{path}",
        round_index=index,
        seed=config.seed,
        run_dir=str(store.root),
        budget=config.budget,
        history=store.records,
    )


def _receipt(
    action: SearchOperation,
    operation_id: str,
    index: int,
    status: ReceiptStatus,
    *,
    reason: str = "",
    primary_result_id: str | None = None,
    result_ids: tuple[str, ...] = (),
    target_island: int | None = None,
    generation: int | None = None,
    payload: dict[str, JsonValue] | None = None,
) -> SearchOperationReceipt:
    """Build one sealed receipt from the action's immutable request identity."""
    return SearchOperationReceipt(
        operation_id=operation_id,
        round_index=index,
        kind=action.kind,
        origin=action.origin,
        version=action.version,
        source_ids=action.source_ids,
        status=status,
        primary_result_id=primary_result_id,
        result_ids=result_ids,
        target_island=target_island,
        generation=generation,
        reason=reason,
        payload=payload or {},
        action=action,
    )


def _improvement(
    store: ResultStore,
    action: SearchOperation,
    current: Candidate,
    known: dict[str, Candidate],
) -> ImprovementContext:
    directive = ArchiveDirective(
        accept=False,
        niche_key=(0,),
        improvement_request=(
            ImprovementRequest(goal=action.goal) if action.goal else None
        ),
        next_parent_ids=action.source_ids[:1],
        next_context_ids=action.source_ids[1:],
        method_context=action.method_context,
    )
    needed = {current.candidate_id, *action.source_ids}
    traces = {
        known[cid].evaluation.trace_ref: store.get(
            "traces", known[cid].evaluation.trace_ref, TraceRecord
        )
        for cid in needed
    }
    result = improvement_from(directive, current, known, traces)
    assert result is not None
    return result


def _budget_allows(
    store: ResultStore,
    config: RunConfig,
    journal: OperationJournal,
    calls: list[tuple[str, BaseComponent]],
) -> bool:
    bound = journal.projected_usage(calls)
    spent = ledger_for(store.records("cost_events", CostEvent))
    try:
        BudgetGuard(config.budget, store.checkpoint().elapsed_s).check(
            spent, **bound.model_dump()
        )
    except BudgetExhausted:
        return False
    return True


def _record_failure(
    store: ResultStore,
    component: BaseComponent,
    context: OperationContext,
    stage: CostStage,
    owner_id: str,
    error: ComponentError,
) -> None:
    event = CostEvent(
        operation_id=context.operation_id,
        stage=stage,
        owner_id=owner_id,
        producer=component.producer(),
        **error.usage.model_dump(),
    )
    store.put("cost_events", event.id, event)


def _execute_custom(
    handler: BaseSearchOperationHandler,
    action: SearchOperation,
    parameters: Contract,
    control: SearchControlInput | SearchEventInput,
    context: OperationContext,
) -> SearchOperationEffect:
    effect = SearchOperationEffect.model_validate(
        handler.execute(action, parameters, control, context=context)
    )
    handler.result_model.model_validate(effect.payload)
    return effect


def _members(store: ResultStore) -> dict[str, PopulationMember]:
    return {
        member.member_id: member
        for member in store.records("population_members", PopulationMember)
    }


def _validate_sources(
    store: ResultStore, action: SearchOperation, known: dict[str, Candidate]
) -> dict[str, PopulationMember] | None:
    if action.kind == "population_copy":
        members = _members(store)
        if action.source_ids[0] not in members:
            raise ContractViolation("population copy refers to an unknown member")
        return members
    if not set(action.source_ids) <= known.keys():
        raise ContractViolation("module action refers to an unknown candidate")
    return None


def _run_custom_action(
    runner: _ActionRunner, action: SearchOperation, operation_id: str, base: str
) -> None:
    handler = runner.custom_handlers.get(action.kind)
    if handler is None or action.version != int(handler.version):
        raise ContractViolation("unregistered search operation kind or version")
    parameters = handler.parameter_model.model_validate(action.payload)
    op_context = runner.context(base)
    if not runner.budget_allows([(op_context.operation_id, handler)]):
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "skipped",
                reason="budget_exhausted",
            )
        )
        return
    try:
        effect = runner.journal.invoke(
            handler,
            op_context,
            {
                "operation": action.model_dump(mode="json"),
                "parameters": parameters.model_dump(mode="json"),
                "control": runner.control.model_dump(mode="json"),
            },
            SearchOperationEffect,
            partial(
                _execute_custom, handler, action, parameters, runner.control, op_context
            ),
        )
    except ComponentError as exc:
        _record_failure(
            runner.store,
            handler,
            op_context,
            runner.handler_owners[action.kind],
            operation_id,
            exc,
        )
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "failed",
                reason=str(exc),
            )
        )
        return
    effect = SearchOperationEffect.model_validate(effect)
    handler.result_model.model_validate(effect.payload)
    event = CostEvent(
        operation_id=operation_id,
        stage=runner.handler_owners[action.kind],
        owner_id=operation_id,
        producer=handler.producer(),
        **effect.usage.model_dump(),
    )
    runner.store.put("cost_events", event.id, event)
    runner.put(
        _receipt(
            action,
            operation_id,
            runner.index,
            "completed",
            primary_result_id=digest(
                {
                    "operation": operation_id,
                    "request": action.model_dump(mode="json"),
                    "payload": effect.payload,
                }
            ),
            payload=effect.payload,
        )
    )


def _run_population_copy(
    runner: _ActionRunner,
    action: SearchOperation,
    operation_id: str,
    members: dict[str, PopulationMember],
) -> None:
    source_member = members[action.source_ids[0]]
    copy_id = digest(
        {
            "operation": operation_id,
            "source": action.source_ids[0],
            "target": action.target_island,
        }
    )
    runner.put(
        _receipt(
            action,
            operation_id,
            runner.index,
            "completed",
            primary_result_id=copy_id,
            target_island=action.target_island,
            generation=action.generation,
        )
    )
    assert action.target_island is not None
    runner.store.put(
        "population_members",
        copy_id,
        PopulationMember(
            member_id=copy_id,
            candidate_id=source_member.candidate_id,
            island=action.target_island,
            source_member_id=source_member.member_id,
            created_round=runner.index,
        ),
    )


def standard_calls(
    components: ComponentSet,
    task_type: str,
    prefix: str,
    action: SearchOperation | None = None,
    *,
    direct_rewrite: bool = False,
) -> list[tuple[str, BaseComponent]]:
    """Use identical operation IDs and budgets at intent and dispatch time."""
    calls: list[tuple[str, BaseComponent]] = []
    if action is None or (action.kind != "evaluate_idea" and not direct_rewrite):
        calls.append((f"{prefix}/idea", components.idea))
    if action is None or action.kind in ("experiment", "evaluate_idea"):
        calls.extend(
            (
                (f"{prefix}/execution", components.execution),
                (f"{prefix}/evaluator", components.registry.evaluator(task_type)),
                (f"{prefix}/evolve", components.evolve),
            )
        )
    return calls


def _steering(
    runner: _ActionRunner,
    action: SearchOperation,
    improvement: ImprovementContext | None,
) -> SteeringContext:
    return steering_from(tuple(runner.known.values()), improvement).model_copy(
        update={
            "evaluation_context": generation_context(
                runner.components.registry.evaluator(runner.config.problem.task_type)
            ),
            "research_inputs": runner.config.research_inputs,
            "action_goal": (
                action.goal if not action.source_ids and action.goal else None
            ),
            "idea_batch": IdeaBatchRequest(
                min_ideas=action.min_ideas,
                max_ideas=action.max_ideas,
            ),
        }
    )


def _reuse_idea(runner: _ActionRunner, action: SearchOperation) -> Idea:
    source_idea_id = runner.known[action.source_ids[0]].idea_id
    if source_idea_id is None:
        raise ContractViolation("source candidate has no reusable Idea")
    return runner.store.get("ideas", source_idea_id, Idea)


def _direct_rewrite_idea(runner: _ActionRunner, action: SearchOperation) -> Idea:
    source_idea_id = (
        runner.known[action.source_ids[0]].idea_id if action.source_ids else None
    )
    source_idea = (
        runner.store.get("ideas", source_idea_id, Idea) if source_idea_id else None
    )
    idea = Idea(
        problem_id=runner.config.problem.id,
        idea_sketch=(
            source_idea.idea_sketch if source_idea else "Direct program rewrite"
        ),
        implementation_instructions=(
            source_idea.implementation_instructions
            if source_idea
            else action.goal or "Rewrite the source implementations."
        ),
        inspiration_sources=tuple(
            SourceRef(kind="candidate", locator=cid) for cid in action.source_ids
        ),
    )
    runner.store.put("ideas", idea.id, idea)
    return idea


def _generate_idea(
    runner: _ActionRunner,
    action: SearchOperation,
    idea_context: OperationContext,
    steering: SteeringContext,
) -> tuple[Idea, tuple[Idea, ...]]:
    idea_input = idea_api.IdeaInput(problem=runner.config.problem, steering=steering)

    def generate(
        request: idea_api.IdeaInput = idea_input,
        op: OperationContext = idea_context,
    ) -> IdeaBatch:
        return idea_api.run(request, runner.components.idea, context=op)

    batch = runner.journal.invoke(
        runner.components.idea,
        idea_context,
        idea_input.model_dump(mode="json"),
        IdeaBatch,
        generate,
    )
    batch = idea_api.validate_result(idea_input, batch, runner.components.idea)
    ideas = tuple(
        Idea(
            problem_id=runner.config.problem.id,
            idea_sketch=draft.idea_sketch,
            implementation_instructions=draft.implementation_instructions,
            extensions=draft.extensions,
            producer=runner.components.idea.producer(),
            prompt_feedback_ids=draft.prompt_feedback_ids,
            used_feedback_ids=draft.used_feedback_ids,
            inspiration_sources=tuple(
                SourceRef(kind="candidate", locator=cid) for cid in action.source_ids
            ),
        )
        for draft in batch.ideas
    )
    if len({item.id for item in ideas}) != len(ideas):
        raise ContractViolation("Module 1 returned duplicate Ideas")
    for item in ideas:
        runner.store.put("ideas", item.id, item)
    # AdaEvolve's paradigm batch uses the first Idea first, as SkyDiscover's
    # tracker does; the batch record points at the same Idea.
    idea = ideas[0]
    batch_record = IdeaBatchRecord(
        operation_id=idea_context.operation_id,
        problem_id=runner.config.problem.id,
        idea_ids=tuple(item.id for item in ideas),
        selected_idea_id=idea.id,
    )
    runner.store.put("idea_batches", batch_record.id, batch_record)
    cost = CostEvent(
        operation_id=idea_context.operation_id,
        stage="idea",
        owner_id=batch_record.id,
        producer=runner.components.idea.producer(),
        **batch.usage.model_dump(),
    )
    runner.store.put("cost_events", cost.id, cost)
    return idea, ideas


def _prepare_idea(
    runner: _ActionRunner,
    action: SearchOperation,
    operation_id: str,
    base: str,
    steering: SteeringContext,
    improvement: ImprovementContext | None,
    state: FollowupState,
    direct_rewrite: bool,
) -> tuple[Idea, tuple[Idea, ...], FollowupState]:
    if action.kind == "evaluate_idea":
        idea = _reuse_idea(runner, action)
        return idea, (idea,), state
    if direct_rewrite:
        idea = _direct_rewrite_idea(runner, action)
        return idea, (idea,), state
    idea_context = runner.context(f"{base}/idea")
    idea, ideas = _generate_idea(runner, action, idea_context, steering)
    if action.kind not in ("guidance", "guidance_batch"):
        return idea, ideas, state
    if improvement is None:
        raise ContractViolation("guidance action requires a source candidate")
    next_request = ImprovementRequest(
        goal=f"{action.goal} {idea.idea_sketch}",
        rationale=idea.implementation_instructions,
    )
    state = FollowupState(
        state.archive,
        improvement.model_copy(update={"request": next_request}),
        state.candidate_ids,
    )
    assert state.next_improvement is not None
    runner.store.put(
        "search_followup_handoffs",
        operation_id,
        SearchFollowupHandoff(
            operation_id=operation_id,
            round_index=runner.index,
            next_improvement=state.next_improvement,
        ),
    )
    return idea, ideas, state


def _source_assessments(
    action: SearchOperation, known: dict[str, Candidate]
) -> tuple[execution_api.SourceAssessment, ...]:
    return tuple(
        execution_api.SourceAssessment(
            candidate_id=source_id,
            metrics={
                metric.name: metric.value
                for metric in known[source_id].evaluation.metrics
            },
            limitations=tuple(
                insight.text
                for feedback in known[source_id].feedbacks
                for insight in feedback.insights
                if insight.kind == "limitation"
            ),
        )
        for source_id in action.source_ids
    )


def _candidate(
    runner: _ActionRunner,
    action: SearchOperation,
    candidate_id: str,
    idea: Idea,
    execution_context: OperationContext,
    result: ExperimentResult,
) -> Candidate:
    implementation = next(
        item
        for item in result.implementations
        if item.id == result.final_implementation_id
    )
    selected = result.search_evaluation_id or result.official_evaluation_id
    if selected is None:
        raise ContractViolation("followup experiment has no primary evaluation")
    evaluation = next(item for item in result.evaluations if item.id == selected)
    trial = SearchTrial(
        run_id=runner.run_id,
        round_index=runner.index,
        operation_id=execution_context.operation_id,
        candidate_id=candidate_id,
        parent_ids=action.source_ids,
        status="measured",
        evaluation_id=evaluation.id,
        failure_ids=tuple(item.id for item in result.failures),
    )
    runner.store.put("search_trials", trial.id, trial)
    candidate = Candidate(
        candidate_id=candidate_id,
        problem_id=runner.config.problem.id,
        idea_id=idea.id,
        idea_sketch=idea.idea_sketch,
        implementation=implementation,
        evaluation=evaluation,
        feedbacks=result.feedbacks,
        lineage=Lineage(
            parent_ids=action.source_ids[:1],
            context_ids=action.source_ids[1:],
            operator=OperatorCall(
                operator_id=action.operator_id or "FollowupExperiment"
            ),
        ),
        cost_event_ids=result.cost_event_ids,
    )
    runner.known[candidate_id] = candidate
    return candidate


def _failed_trial(
    runner: _ActionRunner,
    action: SearchOperation,
    candidate_id: str,
    execution_context: OperationContext,
    result: ExperimentResult,
) -> None:
    trial = SearchTrial(
        run_id=runner.run_id,
        round_index=runner.index,
        operation_id=execution_context.operation_id,
        candidate_id=candidate_id,
        parent_ids=action.source_ids,
        status="failed",
        failure_ids=tuple(item.id for item in result.failures),
    )
    runner.store.put("search_trials", trial.id, trial)


def _propose_directive(
    runner: _ActionRunner,
    action: SearchOperation,
    base: str,
    candidate: Candidate,
    search: SearchContext,
    result: ExperimentResult,
    state: FollowupState,
) -> ArchiveDirective | None:
    evolve_input = evolve_api.experiment_input(
        state.archive, candidate, search, result, runner.control.algorithm_state
    )
    evolve_context = runner.context(f"{base}/evolve")

    def evolve_followup(
        request: evolve_api.EvolveInput = evolve_input,
        op: OperationContext = evolve_context,
    ) -> ArchiveDirective:
        return evolve_api.run(request, runner.components.evolve, context=op)

    try:
        directive = runner.journal.invoke(
            runner.components.evolve,
            evolve_context,
            evolve_input.model_dump(mode="json"),
            ArchiveDirective,
            evolve_followup,
        )
    except ComponentError as exc:
        _record_failure(
            runner.store,
            runner.components.evolve,
            evolve_context,
            "evolve",
            f"archive:{runner.config.problem.id}",
            exc,
        )
        return None
    return evolve_api.validate_result(evolve_input, directive, runner.components.evolve)


def _run_experiment(
    runner: _ActionRunner,
    action: SearchOperation,
    operation_id: str,
    base: str,
    idea: Idea,
    steering: SteeringContext,
    state: FollowupState,
    *,
    candidate_id: str | None = None,
    defer_admission: bool = False,
) -> tuple[FollowupState, _BranchResult | None]:
    candidate_id = candidate_id or digest(
        {"operation": operation_id, "candidate": True}
    )
    execution_context = runner.context(f"{base}/execution")
    try:
        result = execution_api.run(
            execution_api.ExecInput(
                problem=runner.config.problem,
                idea=idea,
                steering=steering,
                generation_strategy=action.generation_strategy,
                generation_options=action.generation_options,
                source_assessments=_source_assessments(action, runner.known),
            ),
            runner.components.execution,
            runtime=ExperimentRuntime(
                runner.store,
                runner.components.registry,
                runner.journal,
                candidate_id,
                runner.context(f"{base}/evaluator"),
            ),
            context=execution_context,
        )
    except ComponentError as exc:
        _record_failure(
            runner.store,
            runner.components.execution,
            execution_context,
            "execution",
            candidate_id,
            exc,
        )
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "failed",
                reason=str(exc),
            )
        )
        return state, None
    if result.status == "failed":
        _failed_trial(runner, action, candidate_id, execution_context, result)
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "failed",
                reason=result.termination_reason or "experiment_failed",
            )
        )
        return state, None
    candidate = _candidate(
        runner, action, candidate_id, idea, execution_context, result
    )
    search = SearchContext(
        candidates=tuple(runner.known.values()),
        trials=runner.store.records("search_trials", SearchTrial),
        task_spec=runner.control.search.task_spec,
        archive_max_entries=runner.control.search.archive_max_entries,
        archive_max_per_entry=runner.control.search.archive_max_per_entry,
    )
    directive = _propose_directive(
        runner, action, base, candidate, search, result, state
    )
    if directive is None:
        del runner.known[candidate_id]
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "failed",
                reason="evolve_failed",
            )
        )
        return state, None
    runner.store.put("candidates", candidate_id, candidate)
    island, source_member_id = _placement_facts(action)
    runner.store.put(
        "population_members",
        candidate_id,
        PopulationMember(
            member_id=candidate_id,
            candidate_id=candidate_id,
            island=island,
            source_member_id=source_member_id,
            created_round=runner.index,
        ),
    )
    cost3 = CostEvent(
        operation_id=runner.context(f"{base}/evolve").operation_id,
        stage="evolve",
        owner_id=f"archive:{runner.config.problem.id}",
        producer=runner.components.evolve.producer(),
        **directive.usage.model_dump(),
    )
    runner.store.put("cost_events", cost3.id, cost3)
    runner.store.put("search_decisions", candidate_id, directive)
    if defer_admission:
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "completed",
                primary_result_id=candidate_id,
            )
        )
        return state, _BranchResult(candidate, idea, directive, operation_id)
    archive, admission = ArchiveService(runner.store).admit(
        state.archive,
        candidate,
        idea,
        problem=runner.config.problem,
        spec=search.task_spec,
        directive=directive,
        config=runner.config,
    )
    runner.store.put("admissions", candidate_id, admission)
    traces = {
        item.evaluation.trace_ref: runner.store.get(
            "traces", item.evaluation.trace_ref, TraceRecord
        )
        for item in runner.known.values()
        if item.candidate_id
        in (candidate_id,) + directive.next_parent_ids + directive.next_context_ids
    }
    next_improvement = improvement_from(directive, candidate, runner.known, traces)
    if next_improvement is not None:
        runner.store.put("improvement_contexts", candidate_id, next_improvement)
    runner.put(
        _receipt(
            action,
            operation_id,
            runner.index,
            "completed",
            primary_result_id=candidate_id,
        )
    )
    return (
        FollowupState(archive, next_improvement, state.candidate_ids + (candidate_id,)),
        _BranchResult(candidate, idea, directive, operation_id),
    )


def _run_standard_action(
    runner: _ActionRunner,
    action: SearchOperation,
    operation_id: str,
    base: str,
    state: FollowupState,
    *,
    candidate_id: str | None = None,
    defer_admission: bool = False,
) -> tuple[FollowupState, _BranchResult | None]:
    strategy = runner.components.execution.generation_strategies().get(
        action.generation_strategy
    )
    if action.kind == "experiment" and strategy is None:
        raise ContractViolation(
            "Module 2 does not support the requested generation strategy"
        )
    direct_rewrite = strategy is not None and not strategy.requires_idea
    idea_context = runner.context(f"{base}/idea")
    calls = standard_calls(
        runner.components,
        runner.config.problem.task_type,
        operation_id,
        action,
        direct_rewrite=direct_rewrite,
    )
    if not runner.budget_allows(calls):
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "skipped",
                target_island=action.target_island,
                generation=action.generation,
                reason="budget_exhausted",
            )
        )
        return state, None
    current = runner.control.candidate or (
        runner.known[action.source_ids[0]] if action.source_ids else None
    )
    improvement = (
        _improvement(runner.store, action, current, runner.known)
        if current is not None and action.source_ids
        else None
    )
    steering = _steering(runner, action, improvement)
    try:
        idea, ideas, state = _prepare_idea(
            runner,
            action,
            operation_id,
            base,
            steering,
            improvement,
            state,
            direct_rewrite,
        )
    except ComponentError as exc:
        _record_failure(
            runner.store,
            runner.components.idea,
            idea_context,
            "idea",
            operation_id,
            exc,
        )
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "failed",
                reason=str(exc),
            )
        )
        return state, None
    if action.kind in ("guidance", "guidance_batch"):
        runner.put(
            _receipt(
                action,
                operation_id,
                runner.index,
                "completed",
                primary_result_id=idea.id,
                result_ids=(
                    tuple(item.id for item in ideas)
                    if action.kind == "guidance_batch"
                    else ()
                ),
            )
        )
        return state, None
    return _run_experiment(
        runner,
        action,
        operation_id,
        base,
        idea,
        steering,
        state,
        candidate_id=candidate_id,
        defer_admission=defer_admission,
    )


def _finalize_followups(store: ResultStore, state: FollowupState) -> FollowupState:
    module3_receipts = {
        event.id
        for event in store.records("cost_events", CostEvent)
        if event.stage == "evolve"
    }
    return FollowupState(
        state.archive.model_copy(
            update={
                "cost_event_ids": tuple(
                    sorted(set(state.archive.cost_event_ids) | module3_receipts)
                )
            }
        ),
        state.next_improvement,
        state.candidate_ids,
    )


def _placement_facts(action: SearchOperation) -> tuple[int, str | None]:
    """Best-effort island facts carried by a controller-selected experiment."""
    context = action.method_context
    statistics = (
        context.payload.get("statistics")
        if context is not None and isinstance(context.payload, dict)
        else None
    )
    if not isinstance(statistics, dict):
        return 0, action.source_ids[0] if action.source_ids else None
    island = statistics.get("island")
    member_id = statistics.get("selected_member_id")
    fallback = action.source_ids[0] if action.source_ids else None
    return (
        island
        if isinstance(island, int) and not isinstance(island, bool) and island >= 0
        else 0,
        member_id if isinstance(member_id, str) else fallback,
    )


def _branch_seed(config: RunConfig, run_id: str, index: int, branch: int) -> int:
    """Branch zero keeps the round seed; other branches get stable, disjoint seeds."""
    if branch == 0:
        return config.seed
    raw = digest({"run": run_id, "seed": config.seed, "round": index, "branch": branch})
    return int(raw[:12], 16) % (2**31 - 1)


def _branch_candidate_id(
    config: RunConfig,
    run_id: str,
    index: int,
    branch: int,
    round_candidate_id: str | None,
) -> str:
    """Branch zero reuses the default-cycle identity when the round owns a batch."""
    if branch == 0 and round_candidate_id is not None:
        return round_candidate_id
    return digest(
        {"run": run_id, "seed": config.seed, "round": index, "branch": branch}
    )


def _branch_score(candidate: Candidate) -> float:
    return get_score(
        {metric.name: metric.value for metric in candidate.evaluation.metrics}
    )


def _branch_runner(
    base: _ActionRunner,
    store: ResultStore,
    branch: int,
    seed: int,
    known: dict[str, Candidate],
) -> _ActionRunner:
    """One branch owns a private store view and its own copy of measured history."""
    return _ActionRunner(
        store=store,
        config=base.config,
        run_id=base.run_id,
        index=base.index,
        components=base.components,
        journal=base.journal,
        control=base.control,
        known=known,
        custom_handlers=base.custom_handlers,
        handler_owners=base.handler_owners,
        offset=base.offset,
        phase=base.phase,
        branch=branch,
        seed=seed,
    )


def _batch_allowed(
    runner: _ActionRunner,
    actions: tuple[SearchOperation, ...],
    branch_runners: tuple[_ActionRunner, ...],
) -> set[int]:
    """Keep the longest branch prefix the budget can hold, never fewer than one."""
    allowed: set[int] = set()
    calls: list[tuple[str, BaseComponent]] = []
    for position, (action, branch_runner) in enumerate(
        zip(actions, branch_runners, strict=True)
    ):
        strategy = runner.components.execution.generation_strategies().get(
            action.generation_strategy
        )
        if strategy is None:
            raise ContractViolation(
                "Module 2 does not support the requested generation strategy"
            )
        operation_id, _ = branch_runner.operation_id(position, action)
        branch_calls = standard_calls(
            runner.components,
            runner.config.problem.task_type,
            operation_id,
            action,
            direct_rewrite=not strategy.requires_idea,
        )
        calls.extend(branch_calls)
        if position == 0 or runner.budget_allows(calls):
            allowed.add(position)
        else:
            break
    return allowed


def _branch_traces(
    store: ResultStore,
    candidate: Candidate,
    directive: ArchiveDirective,
    known: dict[str, Candidate],
) -> dict[str, TraceRecord]:
    ids = (
        (candidate.candidate_id,)
        + directive.next_parent_ids
        + directive.next_context_ids
    )
    return {
        known[cid].evaluation.trace_ref: store.get(
            "traces", known[cid].evaluation.trace_ref, TraceRecord
        )
        for cid in ids
    }


def run_search_batch(
    store: ResultStore,
    config: RunConfig,
    run_id: str,
    index: int,
    components: ComponentSet,
    journal: OperationJournal,
    control: SearchControlInput | SearchEventInput,
    batch: SearchBatch,
    state: FollowupState,
    *,
    round_candidate_id: str | None = None,
    offset: int = 0,
    phase: str = "",
    workers: int = 4,
) -> tuple[FollowupState, tuple[SearchOperationReceipt, ...], BatchArchiveDirective]:
    """Freeze ordered batches or replenish a rolling window after each admission."""
    if not store.in_transaction:
        raise RuntimeError("search batches require the round transaction")
    actions = batch.actions
    if not actions:
        raise ContractViolation("search batch has no branches")
    if len(actions) > 32:
        raise ContractViolation("search batch has too many branches")
    if any(action.kind != "experiment" for action in actions):
        raise ContractViolation("search batch actions must be experiments")
    base_runner = _ActionRunner(
        store=store,
        config=config,
        run_id=run_id,
        index=index,
        components=components,
        journal=journal,
        control=control,
        known={item.candidate_id: item for item in control.search.candidates},
        custom_handlers=operation_handlers(components),
        handler_owners=operation_handler_owners(components),
        offset=offset,
        phase=phase,
    )
    known = dict(base_runner.known)
    for action in actions:
        _validate_sources(store, action, known)
    if round_candidate_id is not None and round_candidate_id in known:
        raise ContractViolation("round batch candidate already exists")
    seeds = tuple(
        _branch_seed(config, run_id, index, branch) for branch in range(len(actions))
    )
    candidate_ids = tuple(
        _branch_candidate_id(config, run_id, index, branch, round_candidate_id)
        for branch in range(len(actions))
    )
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ContractViolation("search batch candidate identities collide")
    branch_runners = tuple(
        _branch_runner(base_runner, store, branch, seeds[branch], dict(known))
        for branch in range(len(actions))
    )
    allowed = _batch_allowed(base_runner, actions, branch_runners)
    operation_ids = tuple(
        branch_runners[branch].operation_id(branch, actions[branch])[0]
        for branch in range(len(actions))
    )

    archive = state.archive
    candidate_ids_seen = list(state.candidate_ids)
    improvements: dict[int, ImprovementContext | None] = {}
    branches: list[BatchAdmission] = []
    completed: dict[int, _BranchResult] = {}

    def task(
        position: int, action: SearchOperation
    ) -> Callable[[ResultStore], tuple[FollowupState, _BranchResult | None]]:
        history = dict(known)
        branch_state = FollowupState(
            archive, state.next_improvement, tuple(candidate_ids_seen)
        )

        def run(staged: ResultStore) -> tuple[FollowupState, _BranchResult | None]:
            branch_runner = _branch_runner(
                base_runner, staged, position, seeds[position], history
            )
            operation_id, branch_base = branch_runner.operation_id(position, action)
            if position not in allowed:
                branch_runner.put(
                    _receipt(
                        action,
                        operation_id,
                        index,
                        "skipped",
                        target_island=action.target_island,
                        generation=action.generation,
                        reason="budget_exhausted",
                    )
                )
                return state, None
            return _run_standard_action(
                branch_runner,
                action,
                operation_id,
                branch_base,
                branch_state,
                candidate_id=candidate_ids[position],
                defer_admission=True,
            )

        return run

    def admit(position: int, value: tuple[FollowupState, _BranchResult | None]) -> None:
        nonlocal archive
        receipt = store.get(
            "search_operations", operation_ids[position], SearchOperationReceipt
        )
        _, result = value
        if result is None:
            branches.append(
                BatchAdmission(
                    branch_index=position,
                    status="skipped" if receipt.status == "skipped" else "failed",
                    receipt_id=receipt.operation_id,
                    reason=receipt.reason,
                )
            )
            return
        completed[position] = result
        known[result.candidate.candidate_id] = result.candidate
        candidate, directive = result.candidate, result.directive
        archive, admission = ArchiveService(store).admit(
            archive,
            candidate,
            result.idea,
            problem=config.problem,
            spec=control.search.task_spec,
            directive=directive,
            config=config,
        )
        store.put("admissions", candidate.candidate_id, admission)
        improvement = improvement_from(
            directive,
            candidate,
            known,
            _branch_traces(store, candidate, directive, known),
        )
        improvements[position] = improvement
        if improvement is not None:
            store.put("improvement_contexts", candidate.candidate_id, improvement)
        candidate_ids_seen.append(candidate.candidate_id)
        branches.append(
            BatchAdmission(
                branch_index=position,
                status="completed",
                candidate_id=candidate.candidate_id,
                idea_id=result.idea.id,
                directive=directive,
                receipt_id=receipt.operation_id,
            )
        )

    executor: OrderedParallelExecutor[tuple[FollowupState, _BranchResult | None]] = (
        OrderedParallelExecutor(
            store, workers=batch.window or max(1, min(workers, len(actions)))
        )
    )
    if batch.window:
        key = digest([operation_ids, batch.window])
        executor.run_window(
            len(actions),
            lambda pos: task(pos, actions[pos]),
            admit,
            replay=journal.branch_order(key),
            record=lambda pos: journal.record_branch(key, pos),
        )
    else:
        outcomes = executor.run_in_transaction(
            tuple(task(pos, action) for pos, action in enumerate(actions))
        )
        for outcome in outcomes:
            if outcome.error is not None:
                raise outcome.error
            assert outcome.value is not None
            admit(outcome.index, outcome.value)
    receipts = tuple(
        store.get("search_operations", op, SearchOperationReceipt)
        for op in operation_ids
    )
    if not completed:
        raise ContractViolation("search batch produced no completed branch")
    selected_position = min(
        completed,
        key=lambda position: (-_branch_score(completed[position].candidate), position),
    )
    selected = completed[selected_position]
    batch_id = digest(
        {
            "run": run_id,
            "seed": config.seed,
            "round": index,
            "actions": [action.model_dump(mode="json") for action in actions],
        }
    )
    aggregate = BatchArchiveDirective(
        batch_id=batch_id,
        directive=selected.directive,
        branches=tuple(branches),
        selected_branch=selected_position,
    )
    store.put("search_batches", batch_id, aggregate)
    finalized = _finalize_followups(
        store,
        FollowupState(
            archive,
            improvements.get(selected_position),
            tuple(candidate_ids_seen),
        ),
    )
    return finalized, receipts, aggregate


def run_followups(
    store: ResultStore,
    config: RunConfig,
    run_id: str,
    index: int,
    components: ComponentSet,
    journal: OperationJournal,
    control: SearchControlInput | SearchEventInput,
    actions: tuple[SearchOperation, ...],
    state: FollowupState,
    *,
    offset: int = 0,
    phase: str = "",
) -> FollowupState:
    """Each requested action receives an independent receipt and budget check."""
    if len(actions) > 512:
        raise ContractViolation("modules requested too many followup operations")
    runner = _ActionRunner(
        store=store,
        config=config,
        run_id=run_id,
        index=index,
        components=components,
        journal=journal,
        control=control,
        known={item.candidate_id: item for item in control.search.candidates},
        custom_handlers=operation_handlers(components),
        handler_owners=operation_handler_owners(components),
        offset=offset,
        phase=phase,
    )
    for position, action in enumerate(actions):
        operation_id, base = runner.operation_id(position, action)
        members = _validate_sources(store, action, runner.known)
        if action.kind not in BUILTIN_SEARCH_OPERATION_KINDS:
            _run_custom_action(runner, action, operation_id, base)
        elif action.kind == "population_copy":
            assert members is not None
            _run_population_copy(runner, action, operation_id, members)
        else:
            state, _ = _run_standard_action(runner, action, operation_id, base, state)
    return _finalize_followups(store, state)
