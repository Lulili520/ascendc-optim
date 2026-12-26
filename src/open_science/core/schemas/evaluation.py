"""Evaluation drafts and sealed evaluation records."""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from open_science.core.cost import ResourceUsage
from open_science.core.schemas.common import (
    Contract,
    Fidelity,
    Finite,
    Identifier,
    LongText,
    Producer,
    Record,
    ShortText,
)


class Metric(Contract):
    name: Identifier
    value: Finite


class ValidityFlag(Contract):
    name: Identifier
    passed: bool


class EvaluationDraft(Contract):
    metrics: tuple[Metric, ...]
    validity_flags: tuple[ValidityFlag, ...]
    trace_message: ShortText = "Evaluation completed."
    trace_details: LongText = ""
    instance_set_digest: Identifier = "default-instances"
    replication_check: bool | None = None
    usage: ResourceUsage = ResourceUsage(eval_units=1)
    artifacts: dict[str, JsonValue] = Field(default_factory=dict)


class Evaluation(Record):
    candidate_id: Identifier
    problem_id: Identifier
    artifact_digest: Identifier
    evaluator_id: Identifier
    evaluator_version: Identifier = "mock-v1"
    instance_set_digest: Identifier = "mock-instances-v1"
    fidelity_level: Fidelity
    metrics: tuple[Metric, ...]
    validity_flags: tuple[ValidityFlag, ...]
    replication_check: bool | None = None
    trace_ref: Identifier
    cost_event_id: Identifier
    producer: Producer = Producer()
    artifacts: dict[str, JsonValue] = Field(default_factory=dict)

    @property
    def mode(self) -> Literal["mock", "real"]:
        return self.producer.mode

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Omit empty auxiliary outputs; populated outputs participate in the hash.
        data: dict[str, Any] = handler(self)
        if not self.artifacts:
            data.pop("artifacts", None)
        return data

    @model_validator(mode="after")
    def unique_names(self) -> Self:
        for values in (self.metrics, self.validity_flags):
            names = [item.name for item in values]
            if len(names) != len(set(names)):
                raise ValueError("metric/flag names must be unique")
        if not self.metrics:
            raise ValueError("evaluation requires at least one metric")
        return self
