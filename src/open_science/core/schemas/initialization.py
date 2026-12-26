"""Method-owned round-0 initialization inputs and outputs.

The host owns invocation, accounting, persistence, resume and validation.
A method owns everything inside ``MethodInitializer.initialize`` and may call
LLMs, evaluators, or reuse its own Module 1/2/3 components. The opaque
``state`` payload is transported and stored intact; the host never interprets
it.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from open_science.core.cost import ResourceUsage
from open_science.core.schemas.archive import Archive, ArchiveDirective
from open_science.core.schemas.candidate import Candidate
from open_science.core.schemas.common import Contract, Identifier
from open_science.core.schemas.experiment_result import ExperimentResult
from open_science.core.schemas.inputs import ResearchInputs, SourceRef
from open_science.core.schemas.problem import Problem
from open_science.core.schemas.search import SearchContext

ZERO_USAGE = ResourceUsage(operation_units=0)


class InitializationMethod(Contract):
    """Opaque method identity/configuration supplied to the initializer."""

    component: Identifier
    version: Identifier
    mode: Literal["mock", "real"]
    settings: dict[str, JsonValue] = Field(default_factory=dict)


class InitializationInput(Contract):
    """Standard facts supplied to a method-owned initialization procedure.

    ``seed_candidate`` carries the measured seed program (artifact), evaluation
    and feedback. ``seed_result`` is present only when the method already
    produced a full experiment result for that candidate.
    """

    problem: Problem
    seed_candidate: Candidate
    seed_result: ExperimentResult | None = None
    archive: Archive
    search: SearchContext
    method: InitializationMethod
    research_inputs: ResearchInputs = ResearchInputs()

    @model_validator(mode="after")
    def grounded_sources(self) -> Self:
        if self.seed_candidate.problem_id != self.problem.id:
            raise ValueError("initialization seed belongs to another problem")
        if self.archive.problem_id != self.problem.id:
            raise ValueError("initialization archive belongs to another problem")
        if any(
            candidate.problem_id != self.problem.id
            for candidate in self.search.candidates
        ):
            raise ValueError("initialization search history belongs to another problem")
        if self.seed_result is not None and (
            self.seed_result.problem_id != self.problem.id
            or self.seed_result.candidate_id != self.seed_candidate.candidate_id
        ):
            raise ValueError("initialization result belongs to another seed")
        return self


class InitializationResult(Contract):
    """Standard output consumed by the controller.

    ``directive`` uses the Module 3 handoff shape so the host can reuse its
    existing evidence resolution. ``state`` is opaque method state (or state
    updates) persisted verbatim for audit and reproducibility; it is not
    auto-forwarded into M1/M2/M3 inputs. Runtime handoff to the loop is the
    directive/``ImprovementContext`` path. A method that must keep state across
    rounds owns its storage under ``context.run_dir`` and points the directive's
    ``method_context`` at it. ``artifacts`` records references produced by
    initialization. ``usage`` is authoritative for accounting and must match
    ``directive.usage`` when a directive is returned.
    """

    seed_candidate_id: Identifier
    directive: ArchiveDirective | None = None
    state: dict[str, JsonValue] = Field(default_factory=dict)
    artifacts: tuple[SourceRef, ...] = ()
    usage: ResourceUsage = ZERO_USAGE

    @model_validator(mode="after")
    def consistent_usage(self) -> Self:
        if self.directive is not None and self.directive.usage != self.usage:
            raise ValueError("directive usage must equal initialization usage")
        return self
