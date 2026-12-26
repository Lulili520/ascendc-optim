"""Pure contract and ledger invariants shared by research rules."""

from __future__ import annotations

from open_science.core.contracts import (
    Candidate,
    CostEvent,
    CostLedger,
    Evaluation,
    Idea,
    Problem,
    TaskTypeSpec,
    digest,
)
from open_science.core.rules.task_rules import validate_artifact


class ContractViolation(ValueError):
    pass


def ledger_for(events: tuple[CostEvent, ...]) -> CostLedger:
    unique = {event.id: event for event in events}
    operations = [event.operation_id for event in unique.values()]
    if len(set(operations)) != len(operations):
        raise ContractViolation("multiple cost events for one operation")
    return CostLedger(
        event_ids=tuple(sorted(unique)),
        operation_units=sum(event.operation_units for event in unique.values()),
        eval_units=sum(event.eval_units for event in unique.values()),
        tokens=sum(event.tokens for event in unique.values()),
        llm_calls=sum(event.llm_calls for event in unique.values()),
    )


def validate_feedback_usage(
    declared: tuple[str, ...],
    supplied: tuple[str, ...],
    *,
    label: str,
) -> None:
    """A module may only claim feedback that the host actually supplied."""
    if len(set(declared)) != len(declared) or not set(declared) <= set(supplied):
        raise ContractViolation(f"{label} cites feedback outside its steering input")


def comparison_key(ev: Evaluation) -> tuple[str, ...]:
    return (
        ev.problem_id,
        ev.evaluator_id,
        ev.evaluator_version,
        ev.fidelity_level,
        ev.instance_set_digest,
    )


def is_valid(ev: Evaluation, spec: TaskTypeSpec) -> bool:
    flags = {flag.name: flag.passed for flag in ev.validity_flags}
    return (
        bool(spec.required_flags)
        and all(flags.get(name) is True for name in spec.required_flags)
        and all(flags.values())
    )


def validate_candidate(
    candidate: Candidate,
    problem: Problem,
    idea: Idea | None,
    spec: TaskTypeSpec,
    known_candidates: dict[str, Candidate],
    events: tuple[CostEvent, ...],
    evidence_refs: frozenset[tuple[str, str]] | None = None,
) -> None:
    # Revalidate even when an injected implementation used model_copy/model_construct.
    try:
        candidate = Candidate.model_validate_json(candidate.model_dump_json())
    except ValueError as exc:
        raise ContractViolation(str(exc)) from exc
    ev = candidate.evaluation
    impl = candidate.implementation
    if candidate.problem_id != problem.id or (
        idea is not None and idea.problem_id != problem.id
    ):
        raise ContractViolation("candidate/idea belongs to another problem")
    if (
        candidate.idea_id != (idea.id if idea else None)
        or impl.idea_id != candidate.idea_id
    ):
        raise ContractViolation("idea/implementation realization mismatch")
    try:
        validate_artifact(problem, impl.artifact)
    except ValueError as exc:
        raise ContractViolation(str(exc)) from exc
    if ev.problem_id != problem.id or ev.candidate_id != candidate.candidate_id:
        raise ContractViolation("evaluation grounding mismatch")
    if impl.candidate_id != candidate.candidate_id:
        raise ContractViolation("implementation owner mismatch")
    if ev.artifact_digest != impl.artifact.content_digest():
        raise ContractViolation("evaluation belongs to a different artifact")
    if (ev.evaluator_id, ev.evaluator_version) != (
        spec.evaluator_id,
        spec.evaluator_version,
    ):
        raise ContractViolation("wrong evaluator identity/version")
    if ev.fidelity_level not in spec.supported_fidelities:
        raise ContractViolation("unsupported evaluation fidelity")
    if spec.primary_metric not in {metric.name for metric in ev.metrics}:
        raise ContractViolation("evaluation is missing its primary metric")
    event_map = {event.id: event for event in events}
    eval_cost = event_map.get(ev.cost_event_id)
    if (
        eval_cost is None
        or eval_cost.stage != "evaluator"
        or (eval_cost.owner_id != candidate.candidate_id)
    ):
        raise ContractViolation("evaluation has no grounded cost event")
    own_events = tuple(
        event for event in events if event.owner_id == candidate.candidate_id
    )
    own_ids = [event.id for event in own_events]
    if len(set(candidate.cost_event_ids)) != len(candidate.cost_event_ids) or set(
        candidate.cost_event_ids
    ) != set(own_ids):
        raise ContractViolation("candidate cost receipts do not reconcile")
    references = candidate.lineage.parent_ids + candidate.lineage.context_ids
    if len(set(references)) != len(references):
        raise ContractViolation("duplicate parent/context reference")
    for parent_id in references:
        if parent_id == candidate.candidate_id or parent_id not in known_candidates:
            raise ContractViolation("missing parent/context or self reference")
        if known_candidates[parent_id].problem_id != problem.id:
            raise ContractViolation("cross-problem lineage")
    for fb in candidate.feedbacks:
        if fb.candidate_id != candidate.candidate_id:
            raise ContractViolation("feedback owner mismatch")
        allowed = (
            evidence_refs
            if evidence_refs is not None
            else frozenset({("trace", ev.trace_ref), ("evaluation", ev.id)})
        )
        if any(
            (ref.kind, ref.record_id) not in allowed
            for insight in fb.insights
            for ref in insight.evidence_refs
        ):
            raise ContractViolation("feedback evidence is not linked to evaluation")


def entry_id(niche_key: tuple[int, ...], sketch: str) -> str:
    return digest({"niche_key": niche_key, "sketch_digest": digest(sketch)})
