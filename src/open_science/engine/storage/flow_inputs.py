"""Compact durable module inputs, hydrated to the unchanged public RoundModuleInput."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field, JsonValue

from open_science.core.contracts import (
    Contract,
    FailureRecord,
    Feedback,
    IdeaBatchRequest,
    ImprovementContext,
    RoundModuleInput,
    SteeringContext,
)
from open_science.core.rules.invariants import ContractViolation
from open_science.core.schemas.search_control import SearchFollowupHandoff
from open_science.engine.storage.references import require_same

if TYPE_CHECKING:
    from open_science.engine.storage.result_store import ResultStore


class RoundModuleInputRefs(Contract):
    storage_format: Literal["module-input-refs-v1"] = "module-input-refs-v1"
    round_index: int
    problem_id: str
    input_digest: str
    feedback_ids: tuple[str, ...]
    failure_ids: tuple[str, ...]
    improvement_source_id: str | None
    latest_result_candidate_id: str | None
    improvement_followup_id: str | None = None
    improvement_selection_id: str | None = None
    # Non-reference steering options must survive the compact representation.
    evaluation_context: dict[str, JsonValue] = Field(default_factory=dict)
    action_goal: str | None = None
    idea_batch: IdeaBatchRequest = IdeaBatchRequest()


def freeze_input(store: ResultStore, flow: RoundModuleInput) -> RoundModuleInputRefs:
    """Prove every referenced snapshot is already stored before dropping copies."""
    config = store.config()
    if (
        flow.problem_id != config.problem.id
        or flow.steering.research_inputs != config.research_inputs
    ):
        raise ContractViolation("module input differs from frozen research inputs")
    for kind, model, records in (
        ("feedbacks", Feedback, flow.steering.feedbacks),
        ("failures", FailureRecord, flow.steering.failures),
    ):
        require_same(store, kind, model, records)
    improvement = flow.steering.improvement_context
    followup_id = None
    selection_id = None
    if improvement is not None:
        normal = (
            store.get(
                "improvement_contexts",
                improvement.source_candidate_id,
                ImprovementContext,
            )
            if store.contains("improvement_contexts", improvement.source_candidate_id)
            else None
        )
        if normal != improvement:
            selection_key = (
                f"{improvement.source_candidate_id}/round/{flow.round_index}"
            )
            if (
                store.contains("improvement_contexts", selection_key)
                and store.get("improvement_contexts", selection_key, ImprovementContext)
                == improvement
            ):
                selection_id = selection_key
            followup_id = next(
                (
                    item.operation_id
                    for item in store.records(
                        "search_followup_handoffs", SearchFollowupHandoff
                    )
                    if item.next_improvement == improvement
                ),
                None,
            )
            if followup_id is None and selection_id is None:
                raise ContractViolation("module input differs from stored improvement")
    return RoundModuleInputRefs(
        round_index=flow.round_index,
        problem_id=flow.problem_id,
        input_digest=flow.content_digest(),
        feedback_ids=flow.steering.source_feedback_ids,
        failure_ids=tuple(f.id for f in flow.steering.failures),
        improvement_source_id=improvement.source_candidate_id if improvement else None,
        improvement_followup_id=followup_id,
        improvement_selection_id=selection_id,
        latest_result_candidate_id=flow.steering.latest_result_candidate_id,
        evaluation_context=flow.steering.evaluation_context,
        action_goal=flow.steering.action_goal,
        idea_batch=flow.steering.idea_batch,
    )


def hydrate_input(store: ResultStore, refs: RoundModuleInputRefs) -> RoundModuleInput:
    flow = RoundModuleInput(
        round_index=refs.round_index,
        problem_id=refs.problem_id,
        steering=SteeringContext(
            evaluation_context=refs.evaluation_context,
            action_goal=refs.action_goal,
            idea_batch=refs.idea_batch,
            research_inputs=store.config().research_inputs,
            feedbacks=tuple(
                store.get("feedbacks", fid, Feedback) for fid in refs.feedback_ids
            ),
            failures=tuple(
                store.get("failures", fid, FailureRecord) for fid in refs.failure_ids
            ),
            improvement_context=(
                store.get(
                    "search_followup_handoffs",
                    refs.improvement_followup_id,
                    SearchFollowupHandoff,
                ).next_improvement
                if refs.improvement_followup_id is not None
                else store.get(
                    "improvement_contexts",
                    refs.improvement_selection_id,
                    ImprovementContext,
                )
                if refs.improvement_selection_id is not None
                else store.get(
                    "improvement_contexts",
                    refs.improvement_source_id,
                    ImprovementContext,
                )
                if refs.improvement_source_id is not None
                else None
            ),
            latest_result_candidate_id=refs.latest_result_candidate_id,
        ),
    )
    if flow.content_digest() != refs.input_digest:
        raise ContractViolation("module input reference snapshot does not reconcile")
    return flow
