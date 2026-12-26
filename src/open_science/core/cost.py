"""Shared usage and cost models for mock and real components."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from open_science.core.schemas.common import (
    Contract,
    CostStage,
    Finite,
    Identifier,
    Producer,
    Record,
)


class ResourceUsage(Contract):
    operation_units: Annotated[int, Field(ge=0)] = 1
    eval_units: Annotated[int, Field(ge=0)] = 0
    tokens: Annotated[int, Field(ge=0)] = 0
    llm_calls: Annotated[int, Field(ge=0)] = 0


class Budget(Contract):
    operation_units: Annotated[int, Field(ge=0)] = 10000
    eval_units: Annotated[int, Field(ge=0)] = 200
    wall_clock_s: Annotated[Finite, Field(gt=0)] = 43200.0
    tokens: Annotated[int, Field(ge=0)] | None = None
    llm_calls: Annotated[int, Field(ge=0)] | None = None


class CostEvent(Record):
    operation_id: Identifier
    stage: CostStage
    owner_id: Identifier
    operation_units: Annotated[int, Field(ge=0)] = 1
    eval_units: Annotated[int, Field(ge=0)] = 0
    tokens: Annotated[int, Field(ge=0)] = 0
    llm_calls: Annotated[int, Field(ge=0)] = 0
    producer: Producer = Producer()

    @property
    def mode(self) -> Literal["mock", "real"]:
        return self.producer.mode


class CostLedger(Contract):
    event_ids: tuple[str, ...] = ()
    operation_units: Annotated[int, Field(ge=0)] = 0
    eval_units: Annotated[int, Field(ge=0)] = 0
    tokens: Annotated[int, Field(ge=0)] = 0
    llm_calls: Annotated[int, Field(ge=0)] = 0
