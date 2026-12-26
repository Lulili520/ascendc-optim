"""Resolve feedback references against persisted measurements and failure receipts."""

from open_science.core.contracts import (
    Candidate,
    Evaluation,
    FailureRecord,
    TraceRecord,
)
from open_science.core.rules.invariants import ContractViolation
from open_science.engine.storage.result_store import ResultStore


def feedback_evidence(
    store: ResultStore, candidate: Candidate
) -> frozenset[tuple[str, str]]:
    evaluations = {
        ev.id: ev
        for ev in store.records_for_candidate(
            "evaluations", candidate.candidate_id, Evaluation
        )
        if ev.problem_id == candidate.problem_id
    }
    traces = {ev.trace_ref for ev in evaluations.values()}
    traces.update(
        f.trace_ref
        for f in store.records_for_candidate(
            "failures", candidate.candidate_id, FailureRecord
        )
    )
    allowed = {("evaluation", key) for key in evaluations} | {
        ("trace", key) for key in traces
    }
    for feedback in candidate.feedbacks:
        for insight in feedback.insights:
            for ref in insight.evidence_refs:
                if (ref.kind, ref.record_id) not in allowed:
                    raise ContractViolation("feedback evidence has a different owner")
                if ref.kind == "evaluation" and ref.metric is not None:
                    if ref.metric not in {
                        m.name for m in evaluations[ref.record_id].metrics
                    }:
                        raise ContractViolation("feedback references an unknown metric")
                if ref.kind == "trace":
                    trace = store.get("traces", ref.record_id, TraceRecord)
                    if trace.candidate_id != candidate.candidate_id:
                        raise ContractViolation("feedback trace has a different owner")
    return frozenset(allowed)
