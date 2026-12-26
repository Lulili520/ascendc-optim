"""Public input and invocation boundary, shared by both runtime modes."""

from typing import Self

from pydantic import model_validator

from open_science.core.contracts import (
    Archive,
    ArchiveDirective,
    Candidate,
    Contract,
    ExperimentResult,
    SearchContext,
)
from open_science.core.protocols.components import (
    EvolveModule,
    OperationContext,
)
from open_science.core.rules.invariants import validate_feedback_usage
from open_science.core.schemas.evidence import AttemptDetails, SearchEvidence
from open_science.core.schemas.search_control import AlgorithmState, PopulationMember


class EvolveInput(Contract):
    archive: Archive
    candidate: Candidate
    search: SearchContext | None = None
    evidence: SearchEvidence | None = None
    algorithm_state: AlgorithmState | None = None
    population_members: tuple[PopulationMember, ...] = ()

    @model_validator(mode="after")
    def matching_problem(self) -> Self:
        if self.archive.problem_id != self.candidate.problem_id:
            raise ValueError("candidate belongs to another problem")
        if self.evidence is not None:
            history = self.evidence.history
            ids = [c.candidate_id for c in history]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate history candidate")
            if any(c.problem_id != self.candidate.problem_id for c in history):
                raise ValueError("history candidate belongs to another problem")
            attempts = [a.candidate_id for a in self.evidence.attempts]
            available = set(ids) | {self.candidate.candidate_id}
            if self.search is not None:
                available.update(c.candidate_id for c in self.search.candidates)
            if len(set(attempts)) != len(attempts) or not set(attempts) <= available:
                raise ValueError(
                    "attempt evidence must identify unique known candidates"
                )
            known = {c.candidate_id: c for c in history}
            if self.search is not None:
                known.update({c.candidate_id: c for c in self.search.candidates})
            known[self.candidate.candidate_id] = self.candidate
            for detail in self.evidence.attempts:
                lineage = known[detail.candidate_id].lineage
                parent = (
                    known.get(lineage.parent_ids[0]) if lineage.parent_ids else None
                )
                if parent is not None and detail.parent_metrics is not None:
                    measured = {m.name: m.value for m in parent.evaluation.metrics}
                    if any(
                        measured.get(m.name) != m.value for m in detail.parent_metrics
                    ):
                        raise ValueError("parent metrics differ from sealed evaluation")
                if detail.parent_info is not None and (
                    not lineage.parent_ids
                    or detail.parent_info[1] != lineage.parent_ids[0]
                ):
                    raise ValueError("parent label must retain the actual parent ID")
                context_ids = [cid for _, cid in detail.context_info]
                if len(context_ids) != len(set(context_ids)) or not set(
                    context_ids
                ) <= set(lineage.context_ids):
                    raise ValueError("context labels must retain actual context IDs")
                raw_contexts = detail.prompt_context_ids
                if raw_contexts is not None and (
                    len(raw_contexts) != len(set(raw_contexts))
                    or not set(raw_contexts)
                    <= set(lineage.parent_ids + lineage.context_ids)
                    or tuple(
                        cid for cid in raw_contexts if cid not in lineage.parent_ids
                    )
                    != lineage.context_ids
                ):
                    raise ValueError(
                        "prompt context must retain actual parent/context references"
                    )
                if {"changes", "parent_metrics"} & detail.metadata.keys():
                    raise ValueError("use typed attempt fields for changes and metrics")
            results = self.evidence.experiment_results
            result_ids = [r.candidate_id for r in results]
            if len(set(result_ids)) != len(result_ids) or any(
                r.problem_id != self.candidate.problem_id for r in results
            ):
                raise ValueError("experiment evidence requires unique matching owners")
            for result in results:
                source = known.get(result.candidate_id)
                if source is not None and (
                    result.final_implementation_id != source.implementation.id
                    or (result.search_evaluation_id or result.official_evaluation_id)
                    != source.evaluation.id
                ):
                    raise ValueError(
                        "experiment evidence differs from sealed candidate"
                    )
            trace_owners = {
                (c.evaluation.trace_ref, c.candidate_id) for c in known.values()
            }
            for result in results:
                trace_owners.update(
                    (e.trace_ref, result.candidate_id) for e in result.evaluations
                )
                trace_owners.update(
                    (f.trace_ref, result.candidate_id) for f in result.failures
                )
            trace_ids = [t.id for t in self.evidence.trace_records]
            if len(set(trace_ids)) != len(trace_ids) or any(
                (t.id, t.candidate_id) not in trace_owners
                for t in self.evidence.trace_records
            ):
                raise ValueError("trace evidence must retain recorded ownership")
        if self.search is not None:
            ids = [c.candidate_id for c in self.search.candidates]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate search candidate")
            if any(
                c.problem_id != self.candidate.problem_id
                for c in self.search.candidates
            ):
                raise ValueError("search candidate belongs to another problem")
        return self


def experiment_input(
    archive: Archive,
    candidate: Candidate,
    search: SearchContext,
    result: ExperimentResult,
    algorithm_state: AlgorithmState | None = None,
    population_members: tuple[PopulationMember, ...] = (),
) -> EvolveInput:
    """Hydrate optional method-owned generation details at the module boundary."""
    if result.candidate_id != candidate.candidate_id:
        raise ValueError("experiment belongs to another candidate")
    evidence = SearchEvidence(
        attempts=(
            AttemptDetails.model_validate(result.generation_metadata.model_dump()),
        )
        if result.generation_metadata is not None
        else (),
        experiment_results=(result,),
    )
    return EvolveInput(
        archive=archive,
        candidate=candidate,
        search=search,
        evidence=evidence,
        algorithm_state=algorithm_state,
        population_members=population_members,
    )


def run(
    request: EvolveInput,
    component: EvolveModule,
    *,
    context: OperationContext | None = None,
) -> ArchiveDirective:
    request = EvolveInput.model_validate(request)
    return validate_result(
        request, component.propose(request, context=context), component
    )


def validate_result(
    request: EvolveInput, result: ArchiveDirective, component: EvolveModule
) -> ArchiveDirective:
    """Validate citations against all feedback actually supplied to this method."""
    directive = ArchiveDirective.model_validate_json(result.model_dump_json())
    candidates: tuple[Candidate, ...] = (request.candidate,)
    if request.search is not None:
        candidates += request.search.candidates
    if request.evidence is not None:
        candidates += request.evidence.history
    supplied = {fb.id for candidate in candidates for fb in candidate.feedbacks}
    if request.evidence is not None:
        supplied.update(
            fb.id
            for experiment in request.evidence.experiment_results
            for fb in experiment.feedbacks
        )
    validate_feedback_usage(
        directive.used_feedback_ids, tuple(supplied), label="module 3 search decision"
    )
    return directive
