"""Strict, frozen contracts; sealed records are revalidated at storage boundaries."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from open_science.core.ids import digest

SCHEMA_VERSION: Literal["0.6"] = "0.6"
# Improvements are derived by the host; this pins the derivation rules used.
DERIVATION_VERSION: Literal["steering-v1"] = "steering-v1"
TaskTypeId = Literal["codebase_extension"]
Fidelity = Literal["subset", "full"]
Locus = Literal["idea", "implementation", "evaluation"]
# One role vocabulary is shared by configuration, cost accounting and actions.
ComponentRole = Literal["idea", "execution", "evaluator", "evolve"]
CostStage = ComponentRole
Finite = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[Finite, Field(ge=0)]
Identifier = Annotated[str, Field(min_length=1)]
ShortText = Annotated[str, Field(min_length=1, max_length=8192)]
BoundedText = Annotated[str, Field(max_length=8192)]
LongText = Annotated[str, Field(max_length=1_048_576)]
# A patch may legitimately be empty: a seed implementation ships no changes.
DiffText = Annotated[str, Field(max_length=8_388_608)]


class Contract(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        validate_default=True,
        revalidate_instances="always",
    )

    def content_digest(self) -> str:
        return digest(self.model_dump(mode="json"))


class Record(Contract):
    schema_version: Literal["0.6"] = SCHEMA_VERSION
    id: str = ""

    @model_validator(mode="after")
    def seal(self) -> Self:
        expected = digest(self.model_dump(mode="json", exclude={"id"}))
        if self.id and self.id != expected:
            raise ValueError("record id does not match immutable content")
        object.__setattr__(self, "id", expected)
        return self


class Producer(Contract):
    """The component that produced a recorded fact, projected from its descriptor.

    An unattributed producer marks a synthetic fixture; it never claims that a
    real component produced the fact.
    """

    name: Identifier = "unattributed"
    version: Identifier = "0"
    mode: Literal["mock", "real"] = "mock"
