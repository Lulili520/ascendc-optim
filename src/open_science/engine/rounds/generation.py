"""Idea generation and experiment execution with bounded retries."""

from __future__ import annotations

from open_science.core.contracts import (
    ArchiveDirective,
    Candidate,
    CostStage,
    ExperimentResult,
    FailureRecord,
    Idea,
    IdeaBatch,
    IdeaBatchRecord,
    ResourceUsage,
    RoundModuleInput,
    SourceRef,
    SteeringContext,
)
from open_science.core.extension_registry import validate_payloads
from open_science.core.protocols.components import (
    BaseComponent,
)
from open_science.core.protocols.errors import (
    ComponentError,
    stage_retry_category,
)
from open_science.core.rules.invariants import (
    ContractViolation,
)
from open_science.engine.evaluation.resources import ExperimentRuntime
from open_science.engine.rounds import evolve_api, execution_api, idea_api
from open_science.engine.rounds.state import (
    _cost,
    _persist_selection,
    _put_cost,
    _require_directive,
    _RoundRun,
)
from open_science.engine.rounds.steering import steering_from


def _round_steering(
    work: _RoundRun, candidates: tuple[Candidate, ...]
) -> tuple[RoundModuleInput, SteeringContext]:
    latest = work.store.latest("experiment_results", ExperimentResult)
    steering = steering_from(
        candidates,
        work.state.next_improvement,
        latest.feedbacks if latest else (),
    ).model_copy(
        update={
            "research_inputs": work.config.research_inputs,
            "latest_result_candidate_id": latest.candidate_id if latest else None,
            "failures": tuple(work.store.records("failures", FailureRecord)),
        }
    )
    return (
        RoundModuleInput(
            round_index=work.index,
            problem_id=work.config.problem.id,
            steering=steering,
        ),
        steering,
    )


def _generate_round_idea(
    work: _RoundRun,
    candidates: tuple[Candidate, ...],
    *,
    operation_stage: str = "idea",
) -> tuple[Idea, SteeringContext]:
    problem = work.config.problem
    flow, steering = _round_steering(work, candidates)
    flow_key = (
        str(work.index)
        if operation_stage == "idea"
        else f"{work.index}/{operation_stage}"
    )
    work.store.put("module_inputs", flow_key, flow)
    context = work.context(operation_stage)
    batch = work.journal.invoke(
        work.components.idea,
        context,
        [problem.model_dump(mode="json"), steering.model_dump(mode="json")],
        IdeaBatch,
        lambda: idea_api.run(
            idea_api.IdeaInput(problem=problem, steering=steering),
            work.components.idea,
            context=context,
        ),
    )
    batch = idea_api.validate_result(
        idea_api.IdeaInput(problem=problem, steering=steering),
        batch,
        work.components.idea,
    )
    improvement = work.state.next_improvement
    inspiration = (
        tuple(
            SourceRef(kind="candidate", locator=source_id)
            for source_id in (
                improvement.parent_candidate_ids + improvement.context_candidate_ids
            )
        )
        if improvement
        else ()
    )
    ideas = tuple(
        Idea(
            problem_id=problem.id,
            idea_sketch=draft.idea_sketch,
            implementation_instructions=draft.implementation_instructions,
            extensions=draft.extensions,
            producer=work.components.idea.producer(),
            prompt_feedback_ids=draft.prompt_feedback_ids,
            used_feedback_ids=draft.used_feedback_ids,
            inspiration_sources=inspiration,
        )
        for draft in batch.ideas
    )
    if len({item.id for item in ideas}) != len(ideas):
        raise ContractViolation("Module 1 returned duplicate Ideas")
    for item in ideas:
        validate_payloads(
            item.extensions,
            work.components.idea.output_extensions,
            required=work.components.execution.required_extensions,
        )
        work.store.put("ideas", item.id, item)
    # The round uses the first draft; every draft remains a durable record so
    # unselected proposals are not silently lost.
    idea = ideas[0]
    batch_record = IdeaBatchRecord(
        operation_id=context.operation_id,
        problem_id=problem.id,
        idea_ids=tuple(item.id for item in ideas),
        selected_idea_id=idea.id,
    )
    work.store.put("idea_batches", batch_record.id, batch_record)
    event = _cost(
        work.state.run_id,
        work.index,
        "idea",
        batch_record.id,
        work.components.idea,
        batch.usage,
        operation_id=context.operation_id,
    )
    work.store.put("cost_events", event.id, event)
    return idea, steering


def _recover_empty_proposal(
    work: _RoundRun,
    *,
    attempt: int,
    reason: str,
) -> ArchiveDirective:
    """Ask Module 3 for the canonical same-iteration exploration fallback."""
    evolve = work.components.evolve
    known = work.candidates()
    if not known:
        raise ContractViolation("proposal recovery requires a measured candidate")
    source = known[-1]
    search = work.search(known)
    context = work.context(f"evolve/recovery-{attempt + 1}")
    request = evolve_api.EvolveInput(
        archive=work.state.archive, candidate=source, search=search
    )
    directive = work.journal.invoke(
        evolve,
        context,
        request.model_dump(mode="json"),
        ArchiveDirective,
        lambda: _require_directive(
            evolve.recover_empty_proposal(
                work.state.archive,
                source,
                search,
                attempt=attempt,
                reason=reason,
                context=context,
            )
        ),
    )
    directive = evolve_api.validate_result(request, directive, evolve)
    _put_cost(
        work.store,
        work.state.run_id,
        work.index,
        "evolve",
        f"archive:{work.config.problem.id}",
        evolve,
        directive.usage,
        operation_id=context.operation_id,
    )
    improvement = _persist_selection(
        work.store,
        work.state,
        directive,
        source,
        known,
        context.operation_id,
        work.index,
    )
    work.state = work.state.model_copy(update={"next_improvement": improvement})
    return directive


def _generate_round_idea_with_recovery(
    work: _RoundRun, candidates: tuple[Candidate, ...]
) -> tuple[Idea, SteeringContext]:
    """Retry Module 1 in the same round under the method's recovery policy.

    The method owns which failure categories are recoverable and the attempt
    cap; the host only runs the loop and books each attempt. Controller-retry
    classes not claimed by the method fall back to the stage retry policy.
    """
    policy = work.components.evolve.proposal_recovery_policy() if candidates else None
    stage = "idea"
    attempt = 0
    retry_attempts = 0
    while True:
        try:
            return _generate_round_idea(work, candidates, operation_stage=stage)
        except ComponentError as exc:
            if policy is not None and exc.category in policy.categories:
                _put_cost(
                    work.store,
                    work.state.run_id,
                    work.index,
                    "idea",
                    work.cid,
                    work.components.idea,
                    exc.usage,
                    operation_id=work.context(stage).operation_id,
                )
                if attempt >= policy.max_attempts:
                    raise ComponentError(
                        "proposal recovery exhausted its attempts",
                        usage=ResourceUsage(),
                        details=str(exc),
                        category=exc.category,
                        fatal=True,
                    ) from exc
                try:
                    _recover_empty_proposal(work, attempt=attempt, reason=str(exc))
                except ContractViolation:
                    # An opted-in hook that cannot produce a handoff leaves the
                    # original stage failure to the host's failure handling.
                    raise exc from None
                attempt += 1
                stage = f"idea/recovery-{attempt}"
                continue
            stage_policy = work.components.evolve.stage_retry_policy()
            if not _stage_retry_allows(work, stage_retry_category(exc)):
                raise
            if stage_policy is None or retry_attempts + 1 >= stage_policy.max_attempts:
                raise
            _book_failed_attempt(
                work, "idea", work.components.idea, exc.usage, label=stage
            )
            retry_attempts += 1
            stage = _stage_label("idea", retry_attempts)


def _stage_label(stage: str, attempt: int) -> str:
    return stage if attempt == 0 else f"{stage}/retry-{attempt}"


def _stage_retry_allows(work: _RoundRun, category: str | None) -> bool:
    """Whether the controller's policy covers this failure and has budget left."""
    policy = work.components.evolve.stage_retry_policy()
    if policy is None or category is None:
        return False
    return category in policy.categories


def _retry_is_safe(work: _RoundRun) -> bool:
    """Whether a failed stage attempt can be rerun without breaking accounting.

    Candidate-owned receipts or a stored experiment result are immutable
    evidence of the failed attempt. Re-entering the same candidate would leave
    those records unreconcilable with the new result, so such failures stay
    with the module that measured them; only attempts that escaped before any
    candidate-owned fact was written are re-run by the controller.
    """
    return not work.store.cost_events_for(work.cid) and not work.store.contains(
        "experiment_results", work.cid
    )


def _book_failed_attempt(
    work: _RoundRun,
    stage: CostStage,
    component: BaseComponent,
    usage: ResourceUsage,
    *,
    label: str,
    owner: str | None = None,
) -> None:
    """Book one failed host attempt that never reached a stage result.

    Execution retries use a non-candidate owner: a candidate's cost receipts
    must reconcile exactly with its experiment result's attempts, and a failed
    stage attempt has no result to attach to.
    """
    _put_cost(
        work.store,
        work.state.run_id,
        work.index,
        stage,
        owner
        or (f"archive:{work.config.problem.id}" if stage == "evolve" else work.cid),
        component,
        usage,
        operation_id=work.context(label).operation_id,
    )


def _run_round_experiment(
    work: _RoundRun,
    idea: Idea,
    steering: SteeringContext,
    *,
    attempt: int = 0,
    attempt_feedback: tuple[execution_api.GenerationAttemptFeedback, ...] = (),
) -> ExperimentResult:
    request = execution_api.ExecInput(
        problem=work.config.problem,
        idea=idea,
        steering=steering,
        attempt_feedback=attempt_feedback,
    )
    context = work.context(_stage_label("execution", attempt))
    try:
        return execution_api.run(
            request,
            work.components.execution,
            runtime=ExperimentRuntime(
                work.store,
                work.components.registry,
                work.journal,
                work.cid,
                work.context(_stage_label("evaluator", attempt)),
            ),
            context=context,
        )
    except ComponentError as exc:
        # A method may reject its frozen input before any inner attempt starts.
        # Record that failed stage once so the host can persist its usage.
        work.journal.record_failure(
            work.components.execution,
            context,
            request.model_dump(mode="json"),
            exc,
        )
        raise


def _run_round_experiment_with_retry(
    work: _RoundRun, idea: Idea, steering: SteeringContext
) -> ExperimentResult:
    """Retry classified execution failures under the controller's policy.

    Each failed attempt is booked with a non-candidate owner, then retried with
    accumulated attempt feedback. Attempts that already wrote candidate-owned
    receipts are kept by their module: rerunning them would leave immutable
    evidence unreconcilable with the accepted result. Measured invalid
    measurements likewise stay with the method's own attempt loop.
    """
    feedback: tuple[execution_api.GenerationAttemptFeedback, ...] = ()
    attempt = 0
    while True:
        try:
            return _run_round_experiment(
                work, idea, steering, attempt=attempt, attempt_feedback=feedback
            )
        except ComponentError as exc:
            if not _stage_retry_allows(
                work, stage_retry_category(exc)
            ) or not _retry_is_safe(work):
                raise
            policy = work.components.evolve.stage_retry_policy()
            if policy is None or attempt + 1 >= policy.max_attempts:
                raise
            _book_failed_attempt(
                work,
                "execution",
                work.components.execution,
                exc.usage,
                label=_stage_label("execution", attempt),
                owner=f"{work.cid}/attempt-{attempt + 1}",
            )
            feedback += (
                execution_api.GenerationAttemptFeedback(
                    attempt=attempt + 1,
                    error=str(exc),
                    evaluator_artifacts={"details": exc.details} if exc.details else {},
                ),
            )
            attempt += 1
