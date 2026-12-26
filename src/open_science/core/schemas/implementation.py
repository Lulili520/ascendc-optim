"""Candidate implementations, operators and derivation lineage."""

from __future__ import annotations

from open_science.core.schemas.artifact import Artifact
from open_science.core.schemas.common import (
    Contract,
    Identifier,
    Record,
)


class OperatorCall(Contract):
    operator_id: Identifier
    prompt_digest: str = "no-prompt"


class Lineage(Contract):
    parent_ids: tuple[Identifier, ...] = ()
    context_ids: tuple[Identifier, ...] = ()
    operator: OperatorCall = OperatorCall(operator_id="MockSeed")


class Implementation(Record):
    candidate_id: Identifier
    idea_id: Identifier | None
    artifact: Artifact
    operator_trace: tuple[OperatorCall, ...] = ()
