"""Candidate admission, evolution and post-round actions."""

from __future__ import annotations

import asyncio

from open_science.core.contracts import (
    Admission,
    Archive,
    ArchiveDirective,
    Candidate,
    Checkpoint,
    CostEvent,
    ExperimentResult,
    Idea,
    ImprovementContext,
    Lineage,
    OperatorCall,
    SearchContext,
    TraceRecord,
    digest,
)
from open_science.core.protocols.errors import (
    ComponentError,
    stage_retry_category,
)
from open_science.core.rules.invariants import (
    ContractViolation,
    ledger_for,
)
from open_science.core.schemas.search_control import (
    AlgorithmState,
    PopulationMember,
    PostRoundActionInput,
    SearchControlInput,
    SearchEventInput,
    SearchOperationReceipt,
    SearchPlacement,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.actions.followups import FollowupState
from open_science.engine.actions.module_actions import run_module_actions
from open_science.engine.actions.runtime import SearchActionRuntime
from open_science.engine.rounds import evolve_api
from open_science.engine.rounds.generation import (
    _book_failed_attempt,
    _stage_label,
    _stage_retry_allows,
)
from open_science.engine.rounds.state import (
    _cost,
    _failure_ids,
    _RoundRun,
    _save_algorithm_state,
)
from open_science.engine.rounds.steering import improvement_from
from open_science.engine.storage.archive_service import ArchiveService


def _build_candidate(
    work: _RoundRun,
    candidate_id: str,
    idea: Idea,
    result: ExperimentResult,
    candidates: tuple[Candidate, ...],
) -> tuple[Candidate, SearchContext]:
    implementation = next(
        item
        for item in result.implementations
        if item.id == result.final_implementation_id
    )
    selected = result.search_evaluation_id or result.official_evaluation_id
    if selected is None:
        raise ContractViolation(
            "A discovery candidate requires Module 2's explicit primary evaluation"
        )
    evaluation = next(item for item in result.evaluations if item.id == selected)
    improvement = work.state.next_improvement
    parents = improvement.parent_candidate_ids if improvement else ()
    references = improvement.context_candidate_ids if improvement else ()
    resolver = getattr(work.components.execution, "resolved_sources", None)
    if resolver and improvement and improvement.method_context:
        resolved = resolver(improvement.method_context, result)
        if resolved is not None:
            actual, used = resolved
            sources = actual + used
            if (
                not actual
                or len(set(sources)) != len(sources)
                or not set(sources) <= set(parents + references)
                or not set(sources)
                <= {item.candidate_id for item in improvement.evidence}
            ):
                raise ContractViolation(
                    "Resolved sources exceed frozen proposal evidence"
                )
            parents, references = actual, used
    trial = SearchTrial(
        run_id=work.state.run_id,
        round_index=work.index,
        operation_id=f"{work.state.run_id}/{work.index}/execution",
        candidate_id=candidate_id,
        parent_ids=parents,
        status="measured",
        evaluation_id=evaluation.id,
        failure_ids=tuple(item.id for item in result.failures),
    )
    work.store.put("search_trials", trial.id, trial)
    operator = OperatorCall(operator_id="FeedbackIdeation" if improvement else "seed")
    candidate = Candidate(
        candidate_id=candidate_id,
        problem_id=work.config.problem.id,
        idea_id=idea.id,
        idea_sketch=idea.idea_sketch,
        implementation=implementation,
        evaluation=evaluation,
        feedbacks=result.feedbacks,
        lineage=Lineage(
            parent_ids=parents,
            context_ids=references,
            operator=operator,
        ),
        cost_event_ids=result.cost_event_ids,
    )
    work.store.put("candidates", candidate_id, candidate)
    placement = (
        work.store.get("search_placements", candidate_id, SearchPlacement)
        if work.store.contains("search_placements", candidate_id)
        else None
    )
    work.store.put(
        "population_members",
        candidate_id,
        PopulationMember(
            member_id=candidate_id,
            candidate_id=candidate_id,
            island=placement.island if placement else 0,
            source_member_id=placement.source_member_id if placement else None,
            created_round=work.index,
        ),
    )
    return candidate, work.search(candidates + (candidate,))


def _propose_round_directive_with_retry(
    work: _RoundRun,
    candidate: Candidate,
    search: SearchContext,
    result: ExperimentResult,
    operations: tuple[SearchOperationReceipt, ...],
) -> tuple[
    ArchiveDirective,
    SearchContext,
    tuple[SearchOperationReceipt, ...],
    str,
]:
    """Retry a classified non-live proposal failure with a fresh journal id.

    Live proposals may already have executed follow-up operations, so their
    state changes are never replayed; only the plain directive path retries.
    Returns the journal stage that produced the accepted directive so its usage
    is booked against the receipt that actually carries it.
    """
    if work.components.evolve.supports_live_proposal():
        return (
            *_propose_round_directive(work, candidate, search, result, operations),
            "evolve",
        )
    attempt = 0
    while True:
        stage = _stage_label("evolve", attempt)
        try:
            return (
                *_propose_round_directive(
                    work, candidate, search, result, operations, stage=stage
                ),
                stage,
            )
        except ComponentError as exc:
            if not _stage_retry_allows(work, stage_retry_category(exc)):
                raise
            policy = work.components.evolve.stage_retry_policy()
            if policy is None or attempt + 1 >= policy.max_attempts:
                raise
            _book_failed_attempt(
                work, "evolve", work.components.evolve, exc.usage, label=stage
            )
            attempt += 1


def _propose_round_directive(
    work: _RoundRun,
    candidate: Candidate,
    search: SearchContext,
    result: ExperimentResult,
    operations: tuple[SearchOperationReceipt, ...],
    *,
    stage: str = "evolve",
) -> tuple[ArchiveDirective, SearchContext, tuple[SearchOperationReceipt, ...]]:
    evolve_request = evolve_api.experiment_input(
        work.state.archive,
        candidate,
        search,
        result,
        work.state.algorithm_state,
        work.store.records("population_members", PopulationMember),
    )
    if not work.components.evolve.supports_live_proposal():
        directive = work.journal.invoke(
            work.components.evolve,
            work.context(stage),
            evolve_request.model_dump(mode="json"),
            ArchiveDirective,
            lambda: evolve_api.run(
                evolve_request,
                work.components.evolve,
                context=work.context(stage),
            ),
        )
        return (
            evolve_api.validate_result(
                evolve_request, directive, work.components.evolve
            ),
            search,
            operations,
        )
    proposal_event = SearchEventInput(
        phase="after_evaluation",
        round_index=work.index,
        archive=work.state.archive,
        search=search,
        candidate=candidate,
        experiment=result,
        previous_operations=work.store.records(
            "search_operations", SearchOperationReceipt
        ),
        population_members=work.store.records("population_members", PopulationMember),
        algorithm_state=work.state.algorithm_state,
    )
    runtime = SearchActionRuntime(
        work.store,
        work.config,
        work.state.run_id,
        work.components,
        work.journal,
        proposal_event,
        FollowupState(
            work.state.archive, work.state.next_improvement, work.state.candidate_ids
        ),
        phase="proposal",
    )
    proposed = asyncio.run(
        work.components.evolve.propose_live(
            evolve_request,
            runtime,
            context=work.context("evolve"),
        )
    )
    if runtime.results:
        operations += runtime.results
        work.state = work.state.model_copy(
            update={
                "archive": runtime.state.archive,
                "candidate_ids": runtime.state.candidate_ids,
            }
        )
        search = runtime.event.search
        evolve_request = evolve_request.model_copy(
            update={
                "archive": work.state.archive,
                "search": search,
                "population_members": runtime.event.population_members,
            }
        )
    generated = ArchiveDirective.model_validate(proposed)
    directive = work.journal.invoke(
        work.components.evolve,
        work.context("evolve"),
        evolve_request.model_dump(mode="json"),
        ArchiveDirective,
        lambda: generated,
    )
    if directive != generated:
        raise ContractViolation("live proposal differs from its stored decision")
    return (
        evolve_api.validate_result(evolve_request, directive, work.components.evolve),
        search,
        operations,
    )


def _admit_candidate(
    work: _RoundRun,
    candidate: Candidate,
    idea: Idea,
    search: SearchContext,
    directive: ArchiveDirective,
    *,
    stage: str = "evolve",
) -> tuple[Archive, Admission, ImprovementContext | None]:
    event = _cost(
        work.state.run_id,
        work.index,
        "evolve",
        f"archive:{work.config.problem.id}",
        work.components.evolve,
        directive.usage,
        operation_id=work.context(stage).operation_id,
    )
    work.store.put("cost_events", event.id, event)
    work.store.put("search_decisions", work.cid, directive)
    archive, admission = ArchiveService(work.store).admit(
        work.state.archive,
        candidate,
        idea,
        problem=work.config.problem,
        spec=work.spec,
        directive=directive,
        config=work.config,
    )
    work.store.put("admissions", work.cid, admission)
    known = {item.candidate_id: item for item in search.candidates}
    next_improvement = improvement_from(
        directive,
        candidate,
        known,
        {
            source.evaluation.trace_ref: work.store.get(
                "traces", source.evaluation.trace_ref, TraceRecord
            )
            for source in search.candidates
            if source.candidate_id
            in (work.cid,) + directive.next_parent_ids + directive.next_context_ids
        },
    )
    if next_improvement is not None:
        work.store.put("improvement_contexts", work.cid, next_improvement)
    return archive, admission, next_improvement


def _measured_paradigm_id(work: _RoundRun) -> str | None:
    return next(
        (
            operation.primary_result_id
            for operation in reversed(
                work.store.records("search_operations", SearchOperationReceipt)
            )
            if operation.round_index == work.index - 1
            and operation.origin == "evolve"
            and operation.kind in {"guidance", "guidance_batch"}
            and operation.status == "completed"
            and operation.primary_result_id is not None
        ),
        None,
    )


def _run_post_round_actions(
    work: _RoundRun,
    candidate: Candidate,
    idea: Idea,
    experiment: ExperimentResult,
    search: SearchContext,
    archive: Archive,
    admission: Admission,
    directive: ArchiveDirective,
    improvement: ImprovementContext | None,
    operations: tuple[SearchOperationReceipt, ...],
) -> tuple[FollowupState, AlgorithmState | None]:
    control = SearchControlInput(
        round_index=work.index,
        archive=archive,
        candidate=candidate,
        search=search,
        admission=admission,
        directive=directive,
        previous_operations=work.store.records(
            "search_operations", SearchOperationReceipt
        ),
        population_members=work.store.records("population_members", PopulationMember),
        measured_paradigm_id=_measured_paradigm_id(work),
        algorithm_state=work.state.algorithm_state,
    )
    action_input = PostRoundActionInput(
        control=control, idea=idea, experiment=experiment
    )
    outcome = run_module_actions(
        work.store,
        work.config,
        work.state.run_id,
        work.components,
        work.journal,
        action_input,
        FollowupState(archive, improvement, work.state.candidate_ids + (work.cid,)),
        work.context,
        operations,
    )
    algorithm_state = work.components.evolve.reduce_search_state(
        outcome.control,
        tuple(item for item in outcome.operations if item.origin == "evolve"),
        context=work.context("evolve/search_state"),
    )
    _save_algorithm_state(
        work.store,
        work.config,
        work.state,
        work.components,
        algorithm_state,
        outcome.operations,
    )
    next_id = digest(
        {
            "run": work.state.run_id,
            "seed": work.config.seed,
            "round": work.index + 1,
        }
    )
    placement = work.components.evolve.next_candidate_placement(
        outcome.control.model_copy(update={"algorithm_state": algorithm_state}),
        outcome.state.next_improvement,
        next_id,
        context=work.context("evolve/placement"),
    )
    if placement is not None:
        placement = SearchPlacement.model_validate(placement)
        sources = {
            item.candidate_id for item in work.store.records("candidates", Candidate)
        }
        sources.update(
            item.primary_result_id
            for item in work.store.records("search_operations", SearchOperationReceipt)
            if item.kind == "population_copy"
            and item.status == "completed"
            and item.primary_result_id is not None
        )
        if (
            placement.candidate_id != next_id
            or placement.source_member_id not in sources
        ):
            raise ContractViolation("Module 3 returned an invalid search placement")
        work.store.put("search_placements", next_id, placement)
    work.store.log(
        {
            "event": "round_committed",
            "run_id": work.state.run_id,
            "round": work.index,
            "candidate_id": work.cid,
            "outcome": admission.outcome,
            "reason": admission.reason,
        }
    )
    return outcome.state, algorithm_state


def _commit_round(
    work: _RoundRun,
    followup: FollowupState,
    algorithm_state: AlgorithmState | None,
) -> Checkpoint:
    return work.state.model_copy(
        update={
            "next_round": work.index + 1,
            "archive": followup.archive,
            "candidate_ids": followup.candidate_ids,
            "failure_ids": _failure_ids(work.store),
            "cost_ledger": ledger_for(work.store.records("cost_events", CostEvent)),
            "next_improvement": followup.next_improvement,
            "algorithm_state": algorithm_state,
        }
    )
