"""Build steering and improvement context from persisted evidence."""

from open_science.core.contracts import (
    ArchiveDirective,
    Candidate,
    CandidateEvidence,
    Feedback,
    ImprovementContext,
    SteeringContext,
    TraceRecord,
)


def steering_from(
    candidates: tuple[Candidate, ...],
    improvement: ImprovementContext | None = None,
    extra_feedbacks: tuple[Feedback, ...] = (),
) -> SteeringContext:
    """Pass every feedback fact; the receiving module chooses what to analyze."""
    feedbacks = {fb.id: fb for candidate in candidates for fb in candidate.feedbacks}
    feedbacks.update({fb.id: fb for fb in extra_feedbacks})
    return SteeringContext(
        feedbacks=tuple(feedbacks.values()),
        improvement_context=improvement,
    )


def improvement_from(
    directive: ArchiveDirective,
    source: Candidate,
    known: dict[str, Candidate],
    traces: dict[str, TraceRecord],
) -> ImprovementContext | None:
    """Resolve selected sources from stored facts; legacy drafts are advice only."""
    request = directive.improvement_request
    if request is None and not (
        directive.next_parent_ids
        or directive.next_context_ids
        or directive.method_context
    ):
        return None
    parents = directive.next_parent_ids
    ids = tuple(
        dict.fromkeys((source.candidate_id,) + parents + directive.next_context_ids)
    )
    evidence = tuple(
        candidate_evidence(known[cid], traces[known[cid].evaluation.trace_ref])
        for cid in ids
    )
    return ImprovementContext(
        problem_id=source.problem_id,
        source_candidate_id=source.candidate_id,
        request=request,
        generation_guidance=directive.generation_guidance,
        method_context=directive.method_context,
        parent_candidate_ids=parents,
        context_candidate_ids=directive.next_context_ids,
        evidence=evidence,
    )


def candidate_evidence(
    candidate: Candidate,
    trace: TraceRecord | None = None,
) -> CandidateEvidence:
    """Materialize full measured sources without selecting or truncating evidence."""
    feedbacks = candidate.feedbacks
    artifact = candidate.implementation.artifact
    if trace is not None and (
        trace.id != candidate.evaluation.trace_ref
        or trace.candidate_id != candidate.candidate_id
    ):
        raise ValueError("execution trace does not belong to candidate")
    return CandidateEvidence(
        candidate_id=candidate.candidate_id,
        problem_id=candidate.problem_id,
        idea_id=candidate.idea_id,
        idea_sketch=candidate.idea_sketch,
        artifact=artifact,
        evaluation_id=candidate.evaluation.id,
        trace_ref=candidate.evaluation.trace_ref,
        execution_details=(trace.message + "\n" + trace.details) if trace else "",
        evaluator_id=candidate.evaluation.evaluator_id,
        evaluator_version=candidate.evaluation.evaluator_version,
        fidelity_level=candidate.evaluation.fidelity_level,
        instance_set_digest=candidate.evaluation.instance_set_digest,
        metrics=candidate.evaluation.metrics,
        validity_flags=candidate.evaluation.validity_flags,
        feedback_ids=tuple(fb.id for fb in feedbacks),
        insights=tuple(insight for fb in feedbacks for insight in fb.insights),
        evaluator_artifacts=candidate.evaluation.artifacts,
    )
