"""Public input and invocation boundary, shared by both runtime modes."""

from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from open_science.core.contracts import (
    Artifact,
    ArtifactDraft,
    Contract,
    ExperimentResult,
    Finite,
    Idea,
    Identifier,
    ImprovementContext,
    Problem,
    SteeringContext,
)
from open_science.core.extension_registry import validate_payloads
from open_science.core.protocols.components import (
    ExecModule,
    OperationContext,
)
from open_science.core.protocols.errors import ComponentError
from open_science.core.rules.invariants import validate_feedback_usage
from open_science.core.rules.task_rules import validate_artifact
from open_science.core.schemas.extensions import validate_json_payload


class SourceAssessment(Contract):
    """Sealed measurements and limitations for an extra experiment's sources."""

    candidate_id: str
    metrics: dict[str, Finite]
    limitations: tuple[str, ...] = ()


class GenerationAttemptFeedback(Contract):
    """Measured failure of an earlier attempt in the same experiment."""

    attempt: int = Field(ge=1)
    artifact: Artifact | None = None
    metrics: dict[str, Finite] = Field(default_factory=dict)
    failed_checks: tuple[str, ...] = ()
    error: str
    evaluator_artifacts: dict[str, JsonValue] = Field(default_factory=dict)


class ExecInput(Contract):
    problem: Problem
    idea: Idea
    steering: SteeringContext = SteeringContext()
    generation_strategy: Identifier = "idea_then_exec"
    generation_options: dict[str, JsonValue] = Field(default_factory=dict)
    source_assessments: tuple[SourceAssessment, ...] = ()
    attempt_feedback: tuple[GenerationAttemptFeedback, ...] = ()

    @model_serializer(mode="wrap")
    def omit_empty_generation_options(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.generation_options:
            data.pop("generation_options", None)
        if not self.attempt_feedback:
            data.pop("attempt_feedback", None)
        return data

    @property
    def improvement(self) -> ImprovementContext | None:
        return self.steering.improvement_context

    @model_validator(mode="after")
    def matching_problem(self) -> Self:
        if self.idea.problem_id != self.problem.id:
            raise ValueError("idea belongs to another problem")
        improvement = self.steering.improvement_context
        if improvement is not None and improvement.problem_id != self.problem.id:
            raise ValueError("improvement belongs to another problem")
        validate_json_payload(self.generation_options, label="generation options")
        return self


@runtime_checkable
class ExperimentRunner(Protocol):
    """Module 2 input/output port; implementations own the complete process."""

    def conduct_experiment(
        self,
        request: ExecInput,
        runtime: "ExperimentRuntime",
        *,
        context: OperationContext | None = None,
    ) -> ExperimentResult: ...


def implement_artifact(
    request: ExecInput,
    component: ExecModule,
    *,
    context: OperationContext | None = None,
) -> ArtifactDraft:
    request = ExecInput.model_validate(request)
    strategies = component.generation_strategies()
    strategy = strategies.get(request.generation_strategy)
    if strategy is None:
        raise ValueError("Module 2 does not support the requested generation strategy")
    strategy.parameters_model.model_validate(request.generation_options)
    validate_payloads(
        request.idea.extensions,
        component.input_extensions,
        required=component.required_extensions,
        allow_unknown=True,
    )
    result = component.implement(request, context=context)
    result = ArtifactDraft.model_validate(result)
    try:
        validate_artifact(request.problem, result.artifact)
    except ValueError as exc:
        raise ComponentError(str(exc), usage=result.usage) from exc
    usage = component.before_evaluation(
        request, result, context=context or OperationContext()
    )
    if any(
        getattr(usage, name) < getattr(result.usage, name)
        for name in type(result.usage).model_fields
    ):
        raise ValueError("Screening cannot discard generation usage")
    return result.model_copy(update={"usage": usage})


def run(
    request: ExecInput,
    component: ExecModule,
    *,
    runtime: "ExperimentRuntime",
    context: OperationContext | None = None,
) -> ExperimentResult:
    """Invoke the method-owned process and validate its input/output contract."""
    request = ExecInput.model_validate(request)
    strategy = component.generation_strategies().get(request.generation_strategy)
    if strategy is None:
        raise ValueError("Module 2 does not support the requested generation strategy")
    strategy.parameters_model.model_validate(request.generation_options)
    validate_payloads(
        request.idea.extensions,
        component.input_extensions,
        required=component.required_extensions,
        allow_unknown=True,
    )
    if not isinstance(component, ExperimentRunner):
        raise TypeError(
            "Module 2 must implement conduct_experiment(ExecInput, runtime, "
            "context=...) -> ExperimentResult; the API does not select a workflow"
        )
    result = component.conduct_experiment(request, runtime, context=context)
    result = ExperimentResult.model_validate_json(result.model_dump_json())
    if (
        result.problem_id != request.problem.id
        or result.idea_id != request.idea.id
        or result.candidate_id != runtime.candidate_id
    ):
        raise ValueError("experiment result belongs to another request")
    output_extensions = (
        (result.analysis_extension,) if result.analysis_extension is not None else ()
    ) + result.output_extensions
    if output_extensions:
        validate_payloads(output_extensions, component.output_extensions)
    if result.generation_metadata is not None:
        validate_feedback_usage(
            result.generation_metadata.used_feedback_ids,
            request.steering.source_feedback_ids,
            label="experiment generation",
        )
    from open_science.engine.storage.research_service import ResearchService

    ResearchService(runtime.store, runtime.registry).validate_result(result)
    runtime.store.put("experiment_results", result.candidate_id, result)
    return result


if TYPE_CHECKING:
    from open_science.engine.evaluation.resources import (
        ExperimentRuntime,
    )
