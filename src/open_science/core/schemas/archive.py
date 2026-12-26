"""Archive state, admission outcomes, and the module-3 archive directive."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from open_science.core.cost import ResourceUsage
from open_science.core.schemas.common import Contract, Identifier
from open_science.core.schemas.method_context import MethodContext
from open_science.core.schemas.steering import ImprovementRequest


class ArchiveDirective(Contract):
    accept: bool
    niche_key: tuple[int, ...]
    improvement_request: ImprovementRequest | None = None
    # Algorithm-owned guidance for the generator prompt. It carries measured
    # reflection/mode evidence, not a second selection or research direction.
    generation_guidance: str = ""
    usage: ResourceUsage = ResourceUsage()
    evict_candidate_ids: tuple[Identifier, ...] = ()
    elite_candidate_id: Identifier | None = None
    next_parent_ids: tuple[Identifier, ...] = ()
    next_context_ids: tuple[Identifier, ...] = ()
    method_context: MethodContext | None = None
    used_feedback_ids: tuple[Identifier, ...] = ()


class ArchiveEntry(Contract):
    entry_id: Identifier
    niche_key: tuple[int, ...]
    sketch_digest: Identifier
    candidate_ids: tuple[Identifier, ...]
    elite_candidate_id: Identifier


class Archive(Contract):
    problem_id: Identifier
    entries: tuple[ArchiveEntry, ...] = ()
    revision: Annotated[int, Field(ge=0)] = 0
    # Curation and resident receipts; the ledger totals are recomputed on read.
    cost_event_ids: tuple[Identifier, ...] = ()


class Admission(Contract):
    candidate_id: Identifier
    outcome: Literal["added", "new_entry", "rejected"]
    reason: Literal[
        "already_present",
        "directive_rejected",
        "nonterminal_fidelity",
        "invalid_evaluation",
        "incomparable_evaluation",
        "entry_capacity",
        "archive_capacity",
        "duplicate_artifact",
        "component_failure",
        "seed_baseline_outside_population",
        "validated_admission",
    ]
    entry_id: Identifier | None = None
    evicted_candidate_ids: tuple[Identifier, ...] = ()
