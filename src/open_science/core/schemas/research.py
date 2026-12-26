"""Research analyses, experiment protocols, receipts and execution cursors."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from open_science.core.schemas.common import (
    Contract,
    Fidelity,
    Identifier,
    LongText,
    Record,
    ShortText,
)


class EvidenceRef(Contract):
    """Report findings may cite any persisted research record."""

    kind: Literal["idea", "implementation", "evaluation", "feedback", "trace"]
    record_id: Identifier
    metric: Identifier | None = None

    @model_validator(mode="after")
    def metric_requires_evaluation(self) -> Self:
        if self.metric is not None and self.kind != "evaluation":
            raise ValueError("metric evidence must reference an evaluation")
        return self


class Finding(Contract):
    text: LongText
    status: Literal["observed", "hypothesized", "inconclusive"]
    evidence_refs: tuple[EvidenceRef, ...] = ()

    @model_validator(mode="after")
    def observation_requires_evidence(self) -> Self:
        if self.status == "observed" and not self.evidence_refs:
            raise ValueError("observed findings require evidence")
        return self


class ExperimentConditions(Contract):
    """Measurement conditions independent of the artifacts being compared."""

    evaluator_id: Identifier
    evaluator_version: Identifier
    fidelity: Fidelity
    instance_set_digest: Identifier
    split: Identifier
    environment_digest: Identifier
    protocol_digest: Identifier
    seeds: tuple[int, ...] = (0,)
    replicate_count: Annotated[int, Field(ge=1)] = 1

    @model_validator(mode="after")
    def seeds_are_unique(self) -> Self:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("experiment seeds must be nonempty and unique")
        return self


class ExperimentArm(Contract):
    name: Identifier
    role: Literal["target", "control", "ablation"]
    implementation_id: Identifier


class ExperimentSpec(Record):
    problem_id: Identifier
    candidate_id: Identifier
    question: Identifier
    purpose: Literal["verify", "compare", "ablate", "robustness"]
    authority: Literal["official", "diagnostic"]
    conditions: ExperimentConditions
    arms: Annotated[tuple[ExperimentArm, ...], Field(min_length=1)]
    rationale_insight_ids: tuple[Identifier, ...] = ()
    cost_event_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def check_arms(self) -> Self:
        if len({arm.name for arm in self.arms}) != len(self.arms):
            raise ValueError("experiment arm names must be unique")
        if len({arm.implementation_id for arm in self.arms}) != len(self.arms):
            raise ValueError("experiment arms require distinct implementations")
        if sum(arm.role == "target" for arm in self.arms) != 1:
            raise ValueError("experiment requires exactly one target arm")
        if self.purpose == "compare" and not any(
            arm.role == "control" for arm in self.arms
        ):
            raise ValueError("comparison experiment requires a control arm")
        if self.purpose == "ablate" and not any(
            arm.role == "ablation" for arm in self.arms
        ):
            raise ValueError("ablation experiment requires an ablation arm")
        return self


class ExperimentRun(Record):
    experiment_id: Identifier
    replicate_index: Annotated[int, Field(ge=0)] = 0
    status: Literal["completed", "partial", "timeout", "infra_error"]
    evaluation_ids: tuple[Identifier, ...] = ()
    failure_trace_refs: tuple[Identifier, ...] = ()
    cost_event_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def outcome_has_receipts(self) -> Self:
        if len(set(self.evaluation_ids)) != len(self.evaluation_ids):
            raise ValueError("duplicate experiment evaluation")
        if self.status == "completed" and (
            not self.evaluation_ids or self.failure_trace_refs
        ):
            raise ValueError(
                "completed experiment requires evaluations without failures"
            )
        if self.status != "completed" and not self.failure_trace_refs:
            raise ValueError("incomplete experiment requires failure traces")
        if self.status == "infra_error" and self.evaluation_ids:
            raise ValueError("infrastructure failure cannot contain fabricated scores")
        return self


class ExperimentReport(Record):
    problem_id: Identifier
    candidate_id: Identifier
    experiment_run_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    summary: ShortText
    findings: tuple[Finding, ...] = ()
    official_evaluation_id: Identifier | None = None
    limitations: tuple[LongText, ...] = ()
    cost_event_ids: tuple[Identifier, ...] = ()


ExperimentRecord = ExperimentSpec | ExperimentRun | ExperimentReport
