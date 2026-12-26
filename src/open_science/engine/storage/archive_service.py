"""Validated persistence for archive directives and admitted entries."""

from __future__ import annotations

from open_science.core.contracts import (
    Admission,
    Archive,
    ArchiveDirective,
    ArchiveEntry,
    Candidate,
    CostEvent,
    Evaluation,
    Idea,
    Problem,
    RunConfig,
    TaskTypeSpec,
    TraceRecord,
    digest,
)
from open_science.core.rules.invariants import (
    ContractViolation,
    comparison_key,
    entry_id,
    is_valid,
    validate_candidate,
)
from open_science.engine.storage.feedback_evidence import feedback_evidence
from open_science.engine.storage.result_store import ResultStore


class ArchiveService:
    """Validate and atomically apply proposals; never choose a search strategy."""

    def __init__(self, store: ResultStore) -> None:
        self.store = store

    def admit(
        self,
        archive: Archive,
        candidate: Candidate,
        idea: Idea,
        *,
        problem: Problem,
        spec: TaskTypeSpec,
        directive: ArchiveDirective,
        config: RunConfig,
    ) -> tuple[Archive, Admission]:
        if archive.problem_id != problem.id:
            raise ContractViolation("archive belongs to another problem")
        known = {c.candidate_id: c for c in self.store.records("candidates", Candidate)}
        if known.get(candidate.candidate_id) != candidate:
            raise ContractViolation("candidate differs from immutable stored record")
        events = self.store.records("cost_events", CostEvent)
        validate_candidate(
            candidate,
            problem,
            idea,
            spec,
            known,
            events,
            evidence_refs=feedback_evidence(self.store, candidate),
        )
        persisted = self.store.get("evaluations", candidate.evaluation.id, Evaluation)
        trace = self.store.get("traces", persisted.trace_ref, TraceRecord)
        eval_cost = self.store.get("cost_events", persisted.cost_event_id, CostEvent)
        if trace.candidate_id != candidate.candidate_id or (
            trace.operation_id != eval_cost.operation_id
        ):
            raise ContractViolation("evaluation trace ownership mismatch")
        if self.store.get("ideas", idea.id, Idea) != idea:
            raise ContractViolation("unknown frozen idea")
        references = directive.next_parent_ids + directive.next_context_ids
        if len(set(references)) != len(references) or any(
            cid not in known or known[cid].problem_id != problem.id
            for cid in references
        ):
            raise ContractViolation("invalid search parent/context references")
        evictions = set(directive.evict_candidate_ids)
        residents = {cid for e in archive.entries for cid in e.candidate_ids}
        if (
            len(evictions) != len(directive.evict_candidate_ids)
            or not evictions <= residents
        ):
            raise ContractViolation("invalid eviction references")
        if not directive.accept and evictions:
            raise ContractViolation("rejected proposal cannot evict candidates")
        if any(
            comparison_key(known[cid].evaluation) != comparison_key(persisted)
            for cid in evictions
        ):
            raise ContractViolation("cannot evict incomparable candidates")
        for entry in archive.entries:
            if candidate.candidate_id in entry.candidate_ids:
                return archive, Admission(
                    candidate_id=candidate.candidate_id,
                    outcome="rejected",
                    reason="already_present",
                    entry_id=entry.entry_id,
                )
        reason: str | None = None
        if not directive.accept:
            reason = "directive_rejected"
        elif persisted.fidelity_level != spec.terminal_fidelity:
            reason = "nonterminal_fidelity"
        elif not is_valid(persisted, spec):
            reason = "invalid_evaluation"
        eid = entry_id(directive.niche_key, candidate.idea_sketch)
        entries = []
        for entry in archive.entries:
            members = tuple(cid for cid in entry.candidate_ids if cid not in evictions)
            if not members:
                continue
            elite = entry.elite_candidate_id
            if elite not in members:
                if entry.entry_id != eid or directive.elite_candidate_id is None:
                    raise ContractViolation("eviction must supply a replacement elite")
                elite = directive.elite_candidate_id
            entries.append(
                entry.model_copy(
                    update={"candidate_ids": members, "elite_candidate_id": elite}
                )
            )
        existing = next((e for e in entries if e.entry_id == eid), None)
        if reason is None and existing is not None:
            incumbent = self.store.get(
                "candidates", existing.elite_candidate_id, Candidate
            )
            artifact_digest = candidate.implementation.artifact.content_digest()
            if any(
                known[cid].implementation.artifact.content_digest() == artifact_digest
                for cid in existing.candidate_ids
            ):
                reason = "duplicate_artifact"
            elif comparison_key(incumbent.evaluation) != comparison_key(persisted):
                reason = "incomparable_evaluation"
            elif len(existing.candidate_ids) >= config.archive_max_per_entry:
                reason = "entry_capacity"
        if (
            reason is None
            and existing is None
            and len(entries) >= config.archive_max_entries
        ):
            reason = "archive_capacity"
        outcome = "rejected"
        if reason is None:
            if existing is None:
                entries.append(
                    ArchiveEntry(
                        entry_id=eid,
                        niche_key=directive.niche_key,
                        sketch_digest=digest(candidate.idea_sketch),
                        candidate_ids=(candidate.candidate_id,),
                        elite_candidate_id=candidate.candidate_id,
                    )
                )
                outcome = "new_entry"
            else:
                entries[entries.index(existing)] = ArchiveEntry(
                    entry_id=existing.entry_id,
                    niche_key=existing.niche_key,
                    sketch_digest=existing.sketch_digest,
                    candidate_ids=existing.candidate_ids + (candidate.candidate_id,),
                    elite_candidate_id=directive.elite_candidate_id
                    or existing.elite_candidate_id,
                )
                outcome = "added"
        if reason is not None:
            # A failed admission cannot commit even a valid proposed eviction.
            entries = list(archive.entries)
        else:
            for entry in entries:
                if entry.elite_candidate_id not in entry.candidate_ids:
                    raise ContractViolation("proposed elite is not an archive member")
        resident_ids = {cid for entry in entries for cid in entry.candidate_ids}
        resident_cost_ids = {
            event_id for cid in resident_ids for event_id in known[cid].cost_event_ids
        }
        archive_events = tuple(
            event
            for event in events
            if event.id in resident_cost_ids or event.stage == "evolve"
        )
        updated = Archive(
            problem_id=problem.id,
            entries=tuple(entries),
            revision=archive.revision + 1,
            cost_event_ids=tuple(sorted(event.id for event in archive_events)),
        )
        admission = Admission.model_validate(
            {
                "candidate_id": candidate.candidate_id,
                "outcome": outcome,
                "reason": reason or "validated_admission",
                "entry_id": eid if reason is None else None,
                "evicted_candidate_ids": directive.evict_candidate_ids
                if reason is None
                else (),
            }
        )
        return updated, admission
