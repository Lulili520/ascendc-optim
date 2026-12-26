"""Public input and invocation boundary, shared by both runtime modes."""

from typing import Self

from pydantic import model_validator

from open_science.core.contracts import (
    Contract,
    IdeaBatch,
    IdeaDraft,
    Problem,
    SteeringContext,
)
from open_science.core.extension_registry import validate_payloads
from open_science.core.protocols.components import (
    IdeaModule,
    OperationContext,
)
from open_science.core.rules.invariants import (
    ContractViolation,
    validate_feedback_usage,
)


class IdeaInput(Contract):
    problem: Problem
    steering: SteeringContext = SteeringContext()

    @model_validator(mode="after")
    def grounded_improvement(self) -> Self:
        if self.steering.improvement_context is not None and (
            self.steering.improvement_context.problem_id != self.problem.id
        ):
            raise ValueError("improvement belongs to another problem")
        return self


def run(
    request: IdeaInput,
    component: IdeaModule,
    *,
    context: OperationContext | None = None,
) -> IdeaBatch:
    request = IdeaInput.model_validate(request)
    if request.steering.idea_batch.max_ideas > component.max_ideas_per_call:
        raise ContractViolation("Module 1 does not support this Idea batch size")
    result = component.generate(request.problem, request.steering, context=context)
    return validate_result(request, result, component)


def validate_result(
    request: IdeaInput, result: IdeaBatch, component: IdeaModule
) -> IdeaBatch:
    """Apply the same boundary rules to live and recovered drafts."""
    if request.steering.idea_batch.max_ideas > component.max_ideas_per_call:
        raise ContractViolation("Module 1 does not support this Idea batch size")
    batch = IdeaBatch.model_validate_json(result.model_dump_json())
    bounds = request.steering.idea_batch
    if not bounds.min_ideas <= len(batch.ideas) <= bounds.max_ideas:
        raise ContractViolation("Module 1 returned an invalid Idea count")
    window = component.prompt_feedback_ids(request.problem, request.steering)
    drafts = []
    for draft in batch.ideas:
        draft = IdeaDraft.model_validate_json(draft.model_dump_json())
        validate_payloads(draft.extensions, component.output_extensions)
        if window is not None:
            if (
                draft.prompt_feedback_ids is not None
                and draft.prompt_feedback_ids != window
            ):
                raise ContractViolation(
                    "idea prompt feedback differs from method window"
                )
            draft = draft.model_copy(update={"prompt_feedback_ids": window})
        if draft.prompt_feedback_ids is not None:
            validate_feedback_usage(
                draft.prompt_feedback_ids,
                request.steering.source_feedback_ids,
                label="module 1 prompt",
            )
        validate_feedback_usage(
            draft.used_feedback_ids,
            draft.prompt_feedback_ids
            if draft.prompt_feedback_ids is not None
            else request.steering.source_feedback_ids,
            label="module 1 draft",
        )
        drafts.append(draft)
    return batch.model_copy(update={"ideas": tuple(drafts)})
