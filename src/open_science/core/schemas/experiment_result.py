"""The complete, hydrated scientific result returned by Module 2."""

from typing import Any, Literal, Self

from pydantic import (
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from open_science.core.schemas.attempt import Attempt
from open_science.core.schemas.common import Contract, Identifier
from open_science.core.schemas.evaluation import Evaluation
from open_science.core.schemas.extensions import ModuleExtension, validate_extensions
from open_science.core.schemas.failure import FailureRecord
from open_science.core.schemas.feedback import Feedback
from open_science.core.schemas.implementation import Implementation
from open_science.core.schemas.method_context import GenerationMetadata
from open_science.core.schemas.research import (
    ExperimentReport,
    ExperimentRun,
    ExperimentSpec,
)


class ExperimentResult(Contract):
    """Completed means measured, including measurements that fail validity gates."""

    problem_id: Identifier
    candidate_id: Identifier
    idea_id: Identifier
    implementations: tuple[Implementation, ...] = ()
    final_implementation_id: Identifier | None = None
    experiments: tuple[ExperimentSpec, ...] = ()
    runs: tuple[ExperimentRun, ...] = ()
    evaluations: tuple[Evaluation, ...] = ()
    search_evaluation_id: Identifier | None = None
    official_evaluation_id: Identifier | None = None
    analysis: ExperimentReport | None = None
    # Legacy single-slot method-owned analysis output. New outputs should use
    # ``output_extensions``, which supports several namespaced envelopes.
    analysis_extension: ModuleExtension | None = None
    # Method-owned outputs in addition to the analysis product. The host
    # transports them intact and validates them against the executing Module 2's
    # declared ``output_extensions`` schemas.
    output_extensions: tuple[ModuleExtension, ...] = ()
    feedbacks: tuple[Feedback, ...] = ()
    attempts: tuple[Attempt, ...] = ()
    termination_reason: Literal["retries_exhausted", "budget_exhausted"] | None = None
    # Receipt ids only; the operation journal owns actual usage totals.
    cost_event_ids: tuple[Identifier, ...] = ()
    generation_metadata: GenerationMetadata | None = None

    @property
    def status(self) -> Literal["completed", "failed"]:
        """Completion needs a measured artifact and no workflow termination."""
        measured = self.final_implementation_id is not None and any(
            attempt.status == "completed"
            and self.final_implementation_id in attempt.implementation_ids
            for attempt in self.attempts
        )
        return (
            "completed"
            if measured
            and self.attempts[-1].status == "completed"
            and self.termination_reason is None
            else "failed"
        )

    @property
    def failures(self) -> tuple[FailureRecord, ...]:
        return tuple(
            attempt.failure for attempt in self.attempts if attempt.failure is not None
        )

    @model_serializer(mode="wrap")
    def omit_empty_outputs(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # Results that do not use the generic envelope serialize as before.
        data: dict[str, Any] = handler(self)
        if not self.output_extensions:
            data.pop("output_extensions", None)
        return data

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        extensions = self.output_extensions
        if self.analysis_extension is not None:
            extensions = (self.analysis_extension, *extensions)
        if extensions:
            validate_extensions(extensions)
        if (
            self.generation_metadata is not None
            and self.generation_metadata.candidate_id != self.candidate_id
        ):
            raise ValueError("generation metadata has a different owner")
        implementations = {item.id: item for item in self.implementations}
        evaluations = {item.id: item for item in self.evaluations}
        specs = {item.id: item for item in self.experiments}
        runs = {item.id: item for item in self.runs}
        for items in (
            self.implementations,
            self.evaluations,
            self.experiments,
            self.runs,
        ):
            if len({item.id for item in items}) != len(items):
                raise ValueError("duplicate experiment result record")
        indices = [attempt.index for attempt in self.attempts]
        if indices != sorted(set(indices)):
            raise ValueError("attempt indices must be unique and ordered")
        receipts = set(self.cost_event_ids)
        if len(receipts) != len(self.cost_event_ids):
            raise ValueError("cost receipts must be unique")
        assigned_evaluations: set[str] = set()
        assigned_receipts: set[str] = set()
        for attempt in self.attempts:
            if attempt.candidate_id != self.candidate_id:
                raise ValueError("attempt has a different owner")
            if not set(attempt.implementation_ids) <= implementations.keys():
                raise ValueError("attempt references a missing implementation")
            if not set(attempt.evaluation_ids) <= evaluations.keys():
                raise ValueError("attempt references a missing evaluation")
            if not set(attempt.cost_event_ids) <= receipts:
                raise ValueError("attempt references a missing cost receipt")
            if assigned_evaluations.intersection(attempt.evaluation_ids):
                raise ValueError("evaluation belongs to multiple attempts")
            if assigned_receipts.intersection(attempt.cost_event_ids):
                raise ValueError("cost receipt belongs to multiple attempts")
            assigned_evaluations.update(attempt.evaluation_ids)
            assigned_receipts.update(attempt.cost_event_ids)
            artifacts = {
                implementations[item].artifact.content_digest()
                for item in attempt.implementation_ids
            }
            measured_artifacts = set()
            for evaluation_id in attempt.evaluation_ids:
                attempt_evaluation = evaluations[evaluation_id]
                if attempt_evaluation.artifact_digest not in artifacts:
                    raise ValueError(
                        "attempt evaluation measures another implementation"
                    )
                if attempt_evaluation.cost_event_id not in attempt.cost_event_ids:
                    raise ValueError("attempt evaluation cost receipt is missing")
                measured_artifacts.add(attempt_evaluation.artifact_digest)
            if attempt.status == "completed" and artifacts != measured_artifacts:
                raise ValueError("completed attempt has unmeasured implementations")
        if assigned_evaluations != evaluations.keys():
            raise ValueError("evaluation has no owning attempt")
        if any(
            item.candidate_id != self.candidate_id for item in self.implementations
        ) or any(
            item.candidate_id != self.candidate_id or item.problem_id != self.problem_id
            for item in self.evaluations
        ):
            raise ValueError(
                "experiment measurement/implementation has a different owner"
            )
        if self.final_implementation_id is not None:
            final = implementations.get(self.final_implementation_id)
            if final is None or final.candidate_id != self.candidate_id:
                raise ValueError("final implementation has a different owner")
            if final.idea_id != self.idea_id:
                raise ValueError("implementation must realize this result's idea")
        if self.official_evaluation_id is not None:
            evaluation = evaluations.get(self.official_evaluation_id)
            if evaluation is None or self.final_implementation_id is None:
                raise ValueError("primary evaluation requires its implementation")
            final = implementations[self.final_implementation_id]
            if (
                evaluation.candidate_id != self.candidate_id
                or evaluation.problem_id != self.problem_id
                or evaluation.artifact_digest != final.artifact.content_digest()
            ):
                raise ValueError(
                    "primary evaluation does not measure the final artifact"
                )
        if self.search_evaluation_id is not None:
            selected = evaluations.get(self.search_evaluation_id)
            final = implementations.get(self.final_implementation_id or "")
            if (
                selected is None
                or final is None
                or (
                    selected.problem_id != self.problem_id
                    or selected.candidate_id != self.candidate_id
                    or selected.artifact_digest != final.artifact.content_digest()
                )
            ):
                raise ValueError(
                    "selected evaluation does not measure the final artifact"
                )
        for spec in self.experiments:
            if (
                spec.problem_id != self.problem_id
                or spec.candidate_id != self.candidate_id
            ):
                raise ValueError("experiment has a different owner")
            if any(arm.implementation_id not in implementations for arm in spec.arms):
                raise ValueError("experiment arm implementation is missing")
        for run in self.runs:
            if (
                run.experiment_id not in specs
                or not set(run.evaluation_ids) <= evaluations.keys()
            ):
                raise ValueError("experiment run has missing plan or evaluations")
        if self.analysis is not None:
            if (
                self.analysis.problem_id != self.problem_id
                or self.analysis.candidate_id != self.candidate_id
                or not set(self.analysis.experiment_run_ids) <= runs.keys()
                or self.analysis.official_evaluation_id != self.official_evaluation_id
            ):
                raise ValueError("analysis does not describe this experiment result")
        if any(item.candidate_id != self.candidate_id for item in self.feedbacks):
            raise ValueError("feedback has a different owner")
        trace_refs = {ev.trace_ref for ev in self.evaluations} | {
            failure.trace_ref for failure in self.failures
        }
        if any(
            (ref.kind == "trace" and ref.record_id not in trace_refs)
            or (
                ref.kind == "evaluation"
                and (
                    ref.record_id not in evaluations
                    or (
                        ref.metric is not None
                        and ref.metric
                        not in {m.name for m in evaluations[ref.record_id].metrics}
                    )
                )
            )
            for feedback in self.feedbacks
            for insight in feedback.insights
            for ref in insight.evidence_refs
        ):
            raise ValueError("insight evidence is outside this experiment")
        if self.official_evaluation_id is not None and not any(
            run.status == "completed"
            and self.official_evaluation_id in run.evaluation_ids
            and specs[run.experiment_id].authority == "official"
            for run in self.runs
        ):
            raise ValueError(
                "primary evaluation requires a completed official experiment"
            )
        if any(ev.cost_event_id not in receipts for ev in self.evaluations):
            raise ValueError("evaluation cost receipt is missing")
        if any(
            not set(item.cost_event_ids) <= receipts
            for item in self.experiments + self.runs
        ):
            raise ValueError("experiment cost receipt is missing")
        if self.status == "completed":
            if (
                self.final_implementation_id is None
                or not self.evaluations
                or self.analysis is None
                or not self.runs
            ):
                raise ValueError(
                    "completed experiment requires implementation, results and analysis"
                )
            # Primary measurements must come from the attempt that measured the
            # final artifact, not from an unrelated or later diagnostic attempt.
            measured = {
                evaluation_id
                for attempt in self.attempts
                if attempt.status == "completed"
                and self.final_implementation_id in attempt.implementation_ids
                for evaluation_id in attempt.evaluation_ids
            }
            primary = (
                self.official_evaluation_id,
                self.search_evaluation_id,
            )
            if any(item is not None and item not in measured for item in primary):
                raise ValueError(
                    "primary evaluation is not part of a completed attempt"
                )
        elif not self.failures and self.termination_reason is None:
            raise ValueError("failed experiment requires failure evidence")
        if self.termination_reason is not None and not self.attempts:
            raise ValueError("workflow termination requires actual attempts")
        return self
