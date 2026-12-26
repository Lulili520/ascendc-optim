"""Reconcile persisted run state before inspection and resumed execution."""

from __future__ import annotations

import json

from open_science.core.contracts import (
    DERIVATION_VERSION,
    Admission,
    ArchiveDirective,
    Candidate,
    Checkpoint,
    CostEvent,
    Evaluation,
    ExperimentResult,
    FailureRecord,
    Idea,
    IdeaBatchRecord,
    ImprovementContext,
    ResourceUsage,
    RoundModuleInput,
    RunConfig,
    TaskTypeSpec,
    TraceRecord,
    canonical_json,
    digest,
)
from open_science.core.protocols.components import ComponentSet
from open_science.core.rules.composition import (
    component_digest,
    legacy_component_digest,
    operation_handlers,
)
from open_science.core.rules.invariants import (
    ContractViolation,
    comparison_key,
    entry_id,
    is_valid,
    ledger_for,
    validate_candidate,
)
from open_science.core.schemas.search_control import (
    BUILTIN_SEARCH_OPERATION_KINDS,
    AlgorithmStateUpdate,
    BatchArchiveDirective,
    PopulationMember,
    SearchFollowupHandoff,
    SearchOperationReceipt,
    SearchPlacement,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.rounds.steering import (
    candidate_evidence,
    improvement_from,
)
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.storage.feedback_evidence import feedback_evidence
from open_science.engine.storage.references import check_embedded
from open_science.engine.storage.research_service import ResearchService
from open_science.engine.storage.result_store import ResultStore


def _check_improvement_structure(
    context: ImprovementContext,
    candidate: Candidate,
    known: dict[str, Candidate],
    traces: dict[str, TraceRecord],
) -> None:
    """Check historical facts without rerunning the host's derivation policy."""
    if (
        context.source_candidate_id != candidate.candidate_id
        or context.problem_id != candidate.problem_id
    ):
        raise ContractViolation("improvement context has another owner")
    if not set(context.parent_candidate_ids + context.context_candidate_ids) <= set(
        known
    ):
        raise ContractViolation("improvement context cites unknown candidates")
    for evidence in context.evidence:
        source = known.get(evidence.candidate_id)
        if source is None:
            raise ContractViolation("improvement evidence cites an unknown candidate")
        trace = traces.get(source.evaluation.trace_ref)
        if trace is None or evidence != candidate_evidence(source, trace):
            raise ContractViolation("improvement evidence differs from stored facts")


def _check_header(
    store: ResultStore,
    config: RunConfig,
    components: ComponentSet | None,
    strict_components: bool,
) -> tuple[Checkpoint, TaskTypeSpec]:
    """Check the frozen run identity before trusting any persisted facts."""
    manifest = store.meta("manifest")
    state = store.checkpoint()
    if state.config_digest != config.content_digest():
        raise ContractViolation("checkpoint config mismatch")
    spec = TaskTypeSpec.model_validate_json(json.dumps(manifest["task_spec"]))
    if spec.name != config.problem.task_type:
        raise ContractViolation("manifest task spec has another task type")
    if strict_components:
        if components is None:
            raise ValueError("strict audit requires the assembled components")
        current = component_digest(components, config.problem.task_type)
        legacy = legacy_component_digest(components, config.problem.task_type)
        if manifest["component_digest"] not in (current, legacy):
            raise ContractViolation("component fixtures or selected task spec changed")
    return state, spec


def _check_ledger(store: ResultStore, state: Checkpoint) -> tuple[CostEvent, ...]:
    """Every recorded cost must reconcile with the checkpoint ledger."""
    events = store.records("cost_events", CostEvent)
    if ledger_for(events) != state.cost_ledger:
        raise ContractViolation("run ledger does not reconcile")
    return events


def _check_idea_batches(
    store: ResultStore,
    config: RunConfig,
    events: tuple[CostEvent, ...],
) -> tuple[IdeaBatchRecord, ...]:
    """Batches, their Ideas and their cost receipts must share one owner."""
    batches = store.records("idea_batches", IdeaBatchRecord)
    if len({batch.operation_id for batch in batches}) != len(batches):
        raise ContractViolation("duplicate Module 1 batch operation")
    for batch in batches:
        if batch.problem_id != config.problem.id:
            raise ContractViolation("Idea batch belongs to another problem")
        if any(
            store.get("ideas", idea_id, Idea).problem_id != batch.problem_id
            for idea_id in batch.idea_ids
        ):
            raise ContractViolation("Idea batch refers to another problem")
        if not any(
            event.operation_id == batch.operation_id
            and event.stage == "idea"
            and event.owner_id == batch.id
            for event in events
        ):
            raise ContractViolation("Idea batch has no matching cost receipt")
    return batches


def _check_checkpoint_bounds(state: Checkpoint, config: RunConfig) -> None:
    """The checkpoint cursor and archive must fit the configured bounds."""
    if state.next_round > config.max_rounds:
        raise ContractViolation("checkpoint cursor exceeds configured rounds")
    if state.archive.problem_id != config.problem.id:
        raise ContractViolation("archive problem mismatch")
    if len(state.archive.entries) > config.archive_max_entries:
        raise ContractViolation("archive exceeds capacity")
    if len({e.entry_id for e in state.archive.entries}) != len(state.archive.entries):
        raise ContractViolation("duplicate archive entry")


def _check_candidates(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    spec: TaskTypeSpec,
    events: tuple[CostEvent, ...],
) -> tuple[dict[str, Candidate], dict[str, TraceRecord]]:
    """Revalidate each candidate against its Idea, seed, trace and evidence."""
    candidates = store.records("candidates", Candidate)
    traces = {trace.id: trace for trace in store.records("traces", TraceRecord)}
    if tuple(c.candidate_id for c in candidates) != state.candidate_ids:
        raise ContractViolation("checkpoint candidate index does not reconcile")
    known: dict[str, Candidate] = {}
    for candidate in candidates:
        idea = (
            store.get("ideas", candidate.idea_id, Idea) if candidate.idea_id else None
        )
        if candidate.seed_id is not None:
            seed = next(
                (
                    s
                    for s in config.research_inputs.seeds
                    if s.seed_id == candidate.seed_id
                ),
                None,
            )
            if seed is None or seed.artifact != candidate.implementation.artifact:
                raise ContractViolation("candidate has no matching frozen seed")
        validate_candidate(
            candidate,
            config.problem,
            idea,
            spec,
            known,
            events,
            evidence_refs=feedback_evidence(store, candidate),
        )
        check_embedded(store, "candidates", candidate)
        persisted = store.get("evaluations", candidate.evaluation.id, Evaluation)
        trace = store.get("traces", persisted.trace_ref, TraceRecord)
        cost = store.get("cost_events", persisted.cost_event_id, CostEvent)
        if trace.candidate_id != candidate.candidate_id or (
            trace.operation_id != cost.operation_id
        ):
            raise ContractViolation("evaluation trace ownership mismatch")
        known[candidate.candidate_id] = candidate
    return known, traces


def _check_trials(
    store: ResultStore,
    state: Checkpoint,
    trials: tuple[SearchTrial, ...],
    known: dict[str, Candidate],
) -> None:
    """Trials must point at one measured or failed result with owned evidence."""
    if len({trial.operation_id for trial in trials}) != len(trials):
        raise ContractViolation("duplicate search trial operation")
    for trial in trials:
        if (
            trial.run_id != state.run_id
            or trial.round_index >= state.next_round
            or not set(trial.parent_ids) <= known.keys()
        ):
            raise ContractViolation("search trial has inconsistent references")
        result = store.get("experiment_results", trial.candidate_id, ExperimentResult)
        if trial.status == "measured":
            known_candidate = known.get(trial.candidate_id)
            if (
                result.status != "completed"
                or trial.evaluation_id
                != (result.search_evaluation_id or result.official_evaluation_id)
                or (
                    known_candidate is not None
                    and trial.evaluation_id != known_candidate.evaluation.id
                )
            ):
                raise ContractViolation("measured search trial differs from the result")
        elif result.status != "failed" or trial.evaluation_id is not None:
            raise ContractViolation("failed search trial has a measurement")
        if set(trial.failure_ids) != {item.id for item in result.failures}:
            raise ContractViolation("search trial failure evidence differs")


def _failed_candidate_ids(
    trials: tuple[SearchTrial, ...], failures: tuple[FailureRecord, ...]
) -> set[str]:
    return {trial.candidate_id for trial in trials if trial.status == "failed"} | {
        failure.candidate_id for failure in failures
    }


def _check_population(
    known: dict[str, Candidate], members: tuple[PopulationMember, ...]
) -> tuple[bool, dict[str, PopulationMember]]:
    """Members must reference known candidates and earlier source members."""
    legacy_population = not members
    members_by_id = {member.member_id: member for member in members}
    member_order = {member.member_id: index for index, member in enumerate(members)}
    if len(members_by_id) != len(members):
        raise ContractViolation("duplicate population member")
    for member in members:
        if member.candidate_id not in known:
            raise ContractViolation("population member cites unknown candidate")
        if member.source_member_id is not None:
            source = members_by_id.get(member.source_member_id)
            if source is None and member.source_member_id not in known:
                raise ContractViolation("population member cites unknown source")
            if member.member_id != member.candidate_id and (
                source is None or source.candidate_id != member.candidate_id
            ):
                raise ContractViolation("population copy changed measured candidate")
            if (
                source is not None
                and member_order[source.member_id] >= member_order[member.member_id]
            ):
                raise ContractViolation("population member source is not earlier")
    return legacy_population, members_by_id


def _batch_candidates(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    known: dict[str, Candidate],
    operations_by_id: dict[str, SearchOperationReceipt],
) -> dict[str, str]:
    """Branch receipts must name their deterministic candidate and outcome."""
    candidates_by_receipt: dict[str, str] = {}
    for aggregate in store.records("search_batches", BatchArchiveDirective):
        branches = sorted(aggregate.branches, key=lambda item: item.branch_index)
        if [branch.branch_index for branch in branches] != list(range(len(branches))):
            raise ContractViolation("batch branches are not contiguous")
        selected = next(
            branch
            for branch in branches
            if branch.branch_index == aggregate.selected_branch
        )
        if selected.status != "completed" or selected.directive != aggregate.directive:
            raise ContractViolation("batch selection does not match its directive")
        round_index: int | None = None
        actions: list[dict[str, object]] = []
        for branch in branches:
            if branch.receipt_id is None:
                raise ContractViolation("batch branch has no receipt")
            receipt = operations_by_id.get(branch.receipt_id)
            if receipt is None or receipt.kind != "experiment":
                raise ContractViolation("batch branch receipt is missing")
            if round_index is None:
                round_index = receipt.round_index
            elif receipt.round_index != round_index:
                raise ContractViolation("batch branches span rounds")
            action = receipt.action
            if action is None or action.kind != "experiment":
                raise ContractViolation("batch branch request is missing")
            actions.append(action.model_dump(mode="json"))
            if branch.status != "completed":
                if (
                    receipt.status != branch.status
                    or receipt.primary_result_id is not None
                ):
                    raise ContractViolation("unfinished batch branch has a result")
                continue
            if receipt.status != "completed" or branch.candidate_id is None:
                raise ContractViolation("batch branch outcome differs from receipt")
            expected_id = (
                digest({"run": state.run_id, "seed": config.seed, "round": round_index})
                if branch.branch_index == 0
                else digest(
                    {
                        "run": state.run_id,
                        "seed": config.seed,
                        "round": round_index,
                        "branch": branch.branch_index,
                    }
                )
            )
            if branch.candidate_id != expected_id:
                raise ContractViolation("batch branch candidate identity mismatch")
            if branch.candidate_id not in known:
                raise ContractViolation("batch branch candidate is missing")
            candidates_by_receipt[branch.receipt_id] = branch.candidate_id
        assert round_index is not None
        if aggregate.batch_id != digest(
            {
                "run": state.run_id,
                "seed": config.seed,
                "round": round_index,
                "actions": actions,
            }
        ):
            raise ContractViolation("batch identity mismatch")
        selection_key = f"{state.run_id}/{round_index}"
        if (
            store.contains("round_selections", selection_key)
            and store.get("round_selections", selection_key, ArchiveDirective)
            != aggregate.directive
        ):
            raise ContractViolation("batch round selection differs from its directive")
    return candidates_by_receipt


def _check_operations(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet | None,
    strict_components: bool,
    known: dict[str, Candidate],
    batches: tuple[IdeaBatchRecord, ...],
    members_by_id: dict[str, PopulationMember],
    legacy_population: bool,
    operations: tuple[SearchOperationReceipt, ...],
) -> tuple[dict[str, SearchOperationReceipt], set[str]]:
    """Receipts, custom payloads and copied members must agree with requests."""
    handlers = operation_handlers(components) if components else {}
    operations_by_id = {item.operation_id: item for item in operations}
    if len(operations_by_id) != len(operations):
        raise ContractViolation("duplicate search operation receipt")
    batch_candidates = _batch_candidates(store, config, state, known, operations_by_id)
    copied_members: set[str] = set()
    for operation in operations:
        sources = (
            set(known)
            if legacy_population or operation.kind != "population_copy"
            else set(members_by_id)
        )
        if not set(operation.source_ids) <= sources:
            raise ContractViolation("search operation cites an unknown source")
        request = operation.action
        if request is None or (
            request.kind,
            request.version,
            request.origin,
            request.source_ids,
        ) != (
            operation.kind,
            operation.version,
            operation.origin,
            operation.source_ids,
        ):
            raise ContractViolation("module action request mismatch")
        if operation.kind not in BUILTIN_SEARCH_OPERATION_KINDS:
            if strict_components:
                handler = handlers.get(operation.kind)
                if handler is None or operation.version != int(handler.version):
                    raise ContractViolation("unknown custom search operation handler")
                handler.parameter_model.model_validate(request.payload)
        if operation.status != "completed":
            if operation.primary_result_id is not None:
                raise ContractViolation("unfinished search operation has a result")
            continue
        if operation.kind not in BUILTIN_SEARCH_OPERATION_KINDS:
            expected_result_id = digest(
                {
                    "operation": operation.operation_id,
                    "request": request.model_dump(mode="json"),
                    "payload": operation.payload,
                }
            )
            if operation.primary_result_id != expected_result_id:
                raise ContractViolation("custom search operation identity mismatch")
            if strict_components:
                handler = handlers[operation.kind]
                handler.result_model.model_validate(operation.payload)
        elif operation.kind == "population_copy":
            if operation.target_island is None:
                raise ContractViolation("population copy has no target island")
            expected_copy_id = digest(
                {
                    "operation": operation.operation_id,
                    "source": operation.source_ids[0],
                    "target": operation.target_island,
                }
            )
            if operation.primary_result_id != expected_copy_id:
                raise ContractViolation("population copy identity mismatch")
            if not legacy_population:
                copy_member = members_by_id.get(expected_copy_id)
                source_member = members_by_id[operation.source_ids[0]]
                if copy_member != PopulationMember(
                    member_id=expected_copy_id,
                    candidate_id=source_member.candidate_id,
                    island=operation.target_island,
                    source_member_id=source_member.member_id,
                    created_round=operation.round_index,
                ):
                    raise ContractViolation("population copy member mismatch")
            copied_members.add(expected_copy_id)
        elif operation.kind in {"guidance", "guidance_batch"}:
            if operation.primary_result_id is None:
                raise ContractViolation("guidance result is missing")
            store.get("ideas", operation.primary_result_id, Idea)
            if operation.kind == "guidance_batch":
                matched_batch = next(
                    (
                        item
                        for item in batches
                        if item.idea_ids == operation.result_ids
                        and item.selected_idea_id == operation.primary_result_id
                        and item.operation_id == operation.operation_id + "/idea"
                    ),
                    None,
                )
                if matched_batch is None:
                    raise ContractViolation("guidance batch receipt differs from Ideas")
        elif operation.kind in ("experiment", "evaluate_idea"):
            if operation.primary_result_id not in known:
                raise ContractViolation("followup experiment candidate is missing")
            expected_candidate_id = batch_candidates.get(
                operation.operation_id
            ) or digest({"operation": operation.operation_id, "candidate": True})
            if operation.primary_result_id != expected_candidate_id:
                raise ContractViolation("followup experiment identity mismatch")
            lineage = known[operation.primary_result_id].lineage
            if (
                lineage.parent_ids != operation.source_ids[:1]
                or lineage.context_ids != operation.source_ids[1:]
            ):
                raise ContractViolation("followup experiment lineage mismatch")
            if operation.kind == "evaluate_idea" and (
                known[operation.primary_result_id].idea_id
                != known[operation.source_ids[0]].idea_id
            ):
                raise ContractViolation("reused Idea does not match source candidate")
    if any(
        member.member_id != member.candidate_id
        and member.member_id not in copied_members
        for member in members_by_id.values()
    ):
        raise ContractViolation("population copy member has no receipt")
    return operations_by_id, copied_members


def _check_algorithm_state(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    components: ComponentSet | None,
    strict_components: bool,
    operations_by_id: dict[str, SearchOperationReceipt],
    updates: tuple[AlgorithmStateUpdate, ...],
) -> None:
    """State updates must form a gap-free revision chain owned by this round."""
    revision = 0
    last_round = -1
    for update in updates:
        if (
            update.previous_revision != revision
            or update.state.revision != revision + 1
        ):
            raise ContractViolation("algorithm state revision chain mismatch")
        if update.round_index < last_round or update.round_index >= state.next_round:
            raise ContractViolation("algorithm state update order mismatch")
        if (
            update.state.problem_id != config.problem.id
            or not set(update.operation_ids) <= operations_by_id.keys()
            or any(
                operations_by_id[operation_id].round_index != update.round_index
                for operation_id in update.operation_ids
            )
        ):
            raise ContractViolation("algorithm state cites inconsistent evidence")
        if strict_components:
            assert components is not None
            schema = components.evolve.algorithm_state_schema()
            if (
                schema is None
                or (update.state.method, update.state.version) != schema[:2]
            ):
                raise ContractViolation("algorithm state schema mismatch")
            schema[2].model_validate_json(canonical_json(update.state.payload))
        revision = update.state.revision
        last_round = update.round_index
    if (updates[-1].state if updates else None) != state.algorithm_state:
        raise ContractViolation("checkpoint algorithm state does not reconcile")


def _check_placements(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    known: dict[str, Candidate],
    copied_members: set[str],
    failed_candidate_ids: set[str],
) -> None:
    """Placements must name an existing member/candidate or the next digest."""
    for placement in store.records("search_placements", SearchPlacement):
        if placement.source_member_id not in set(known) | copied_members:
            raise ContractViolation("search placement cites an unknown member")
        if (
            placement.candidate_id not in known
            and placement.candidate_id not in failed_candidate_ids
        ):
            expected_next_id = digest(
                {
                    "run": state.run_id,
                    "seed": config.seed,
                    "round": state.next_round,
                }
            )
            if placement.candidate_id != expected_next_id:
                raise ContractViolation("search placement has no candidate")


def _check_archive(
    store: ResultStore,
    config: RunConfig,
    spec: TaskTypeSpec,
    state: Checkpoint,
    known: dict[str, Candidate],
) -> set[str]:
    """Archive entries must be comparable, valid, unique and correctly named."""
    resident_ids: set[str] = set()
    for entry in state.archive.entries:
        if (
            not entry.candidate_ids
            or entry.elite_candidate_id not in entry.candidate_ids
        ):
            raise ContractViolation("invalid archive member/elite pointers")
        if not set(entry.candidate_ids) <= set(known):
            raise ContractViolation("archive references missing candidates")
        if len(entry.candidate_ids) > config.archive_max_per_entry:
            raise ContractViolation("entry exceeds capacity")
        for cid in entry.candidate_ids:
            if cid in resident_ids or cid not in known:
                raise ContractViolation("archive has duplicate/missing candidate")
            candidate = known[cid]
            if entry.entry_id != entry_id(entry.niche_key, candidate.idea_sketch):
                raise ContractViolation("archive entry identity mismatch")
            if entry.sketch_digest != digest(candidate.idea_sketch):
                raise ContractViolation("archive sketch digest mismatch")
            if comparison_key(candidate.evaluation) != comparison_key(
                known[entry.elite_candidate_id].evaluation
            ):
                raise ContractViolation("incomparable archive members")
            if not is_valid(candidate.evaluation, spec) or (
                candidate.evaluation.fidelity_level != spec.terminal_fidelity
            ):
                raise ContractViolation(
                    "archive contains invalid/nonterminal evaluation"
                )
            resident_ids.add(cid)
    return resident_ids


def _check_admissions(
    store: ResultStore,
    known: dict[str, Candidate],
    resident_ids: set[str],
) -> None:
    """Admission history must replay to exactly the resident archive members."""
    admissions = store.records("admissions", Admission)
    if {a.candidate_id for a in admissions} != set(known):
        raise ContractViolation("candidate admission index mismatch")
    admitted: set[str] = set()
    for admission in admissions:
        evicted = set(admission.evicted_candidate_ids)
        if not evicted <= admitted or (admission.outcome == "rejected" and evicted):
            raise ContractViolation("invalid admission eviction history")
        admitted -= evicted
        if admission.outcome != "rejected":
            admitted.add(admission.candidate_id)
    if admitted != resident_ids:
        raise ContractViolation("archive membership/admission mismatch")


def _check_decisions(
    store: ResultStore,
    candidates: tuple[Candidate, ...],
    known: dict[str, Candidate],
    traces: dict[str, TraceRecord],
) -> tuple[list[ArchiveDirective], list[ImprovementContext | None]]:
    """Decisions may only cite candidates available at that point in history."""
    decisions: list[ArchiveDirective] = []
    handoffs: list[ImprovementContext | None] = []
    available: set[str] = set()
    for candidate in candidates:
        available.add(candidate.candidate_id)
        if not store.contains("search_decisions", candidate.candidate_id):
            continue  # Module 3 may have failed before producing a decision.
        decision = store.get(
            "search_decisions", candidate.candidate_id, ArchiveDirective
        )
        references = decision.next_parent_ids + decision.next_context_ids
        if len(set(references)) != len(references) or not set(references) <= available:
            raise ContractViolation("search decision has invalid parent/context")
        admission = store.get("admissions", candidate.candidate_id, Admission)
        if admission.outcome != "rejected" and (
            admission.evicted_candidate_ids != decision.evict_candidate_ids
        ):
            raise ContractViolation("search eviction decision does not match admission")
        decisions.append(decision)
        persisted_context = (
            store.get(
                "improvement_contexts", candidate.candidate_id, ImprovementContext
            )
            if store.contains("improvement_contexts", candidate.candidate_id)
            else None
        )
        if (
            persisted_context is None
            or persisted_context.derivation_version == DERIVATION_VERSION
        ):
            recomputed = improvement_from(decision, candidate, known, traces)
        if persisted_context is None:
            if recomputed is not None:
                raise ContractViolation("improvement context is missing")
        elif persisted_context.derivation_version == DERIVATION_VERSION:
            if persisted_context != recomputed:
                raise ContractViolation(
                    "improvement context differs from measured sources"
                )
        else:
            # Historical policy may differ; facts must already exist at this
            # decision, so a later candidate cannot become earlier evidence.
            _check_improvement_structure(
                persisted_context,
                candidate,
                {cid: known[cid] for cid in available},
                traces,
            )
        handoffs.append(persisted_context)
    return decisions, handoffs


def _check_checkpoint_cursor(
    store: ResultStore,
    state: Checkpoint,
    decisions: list[ArchiveDirective],
    handoffs: list[ImprovementContext | None],
) -> tuple[SearchFollowupHandoff, ...]:
    """The checkpoint cursor must equal a persisted, non-invented handoff."""
    followup_handoffs = store.records("search_followup_handoffs", SearchFollowupHandoff)
    cursor = handoffs[-1] if handoffs else None
    # A live round selector and failure recovery also persist improvement
    # contexts (under `cid` or `cid/round/index`). Any persisted context that is
    # byte-identical to the checkpoint cursor is a valid source; only the newest
    # decision/followup is not the sole legal cursor. Equality still proves the
    # checkpoint did not invent a handoff.
    stored_contexts: list[ImprovementContext] = [
        *(handoff for handoff in handoffs if handoff is not None),
        *(handoff.next_improvement for handoff in followup_handoffs),
        *store.records("improvement_contexts", ImprovementContext),
    ]
    if state.next_improvement is not None and any(
        stored == state.next_improvement for stored in stored_contexts
    ):
        cursor = state.next_improvement
    if decisions and (
        state.next_improvement != cursor
        or state.next_parent_ids != (cursor.parent_candidate_ids if cursor else ())
        or state.next_context_ids != (cursor.context_candidate_ids if cursor else ())
    ):
        raise ContractViolation("checkpoint search cursor does not match decision")
    return followup_handoffs


def _check_module_inputs(
    store: ResultStore,
    config: RunConfig,
    state: Checkpoint,
    known: dict[str, Candidate],
    traces: dict[str, TraceRecord],
    followup_handoffs: tuple[SearchFollowupHandoff, ...],
) -> None:
    """Each persisted module input must match the facts it claims to carry."""
    for flow in store.iter_records("module_inputs", RoundModuleInput):
        if flow.steering.research_inputs != config.research_inputs:
            raise ContractViolation("module input differs from frozen research inputs")
        if flow.steering.latest_result_candidate_id is not None:
            prior = store.get(
                "experiment_results",
                flow.steering.latest_result_candidate_id,
                ExperimentResult,
            )
            if prior.problem_id != config.problem.id:
                raise ContractViolation(
                    "module input has inconsistent failure evidence"
                )
            for failure in flow.steering.failures:
                if store.get("failures", failure.id, FailureRecord) != failure:
                    raise ContractViolation(
                        "module input has inconsistent failure evidence"
                    )
        improvement = flow.steering.improvement_context
        selection_id = f"{state.run_id}/{flow.round_index}"
        if store.contains("round_selections", selection_id):
            selection = store.get("round_selections", selection_id, ArchiveDirective)
            if improvement is None:
                if (
                    selection.improvement_request is not None
                    or selection.next_parent_ids
                    or selection.next_context_ids
                    or selection.method_context is not None
                ):
                    raise ContractViolation("round selection has no module handoff")
            else:
                selection_source = known.get(improvement.source_candidate_id)
                if selection_source is None or improvement != improvement_from(
                    selection, selection_source, known, traces
                ):
                    raise ContractViolation(
                        "round selection differs from module handoff"
                    )
        if (
            improvement is not None
            and improvement
            != (
                store.get(
                    "improvement_contexts",
                    improvement.source_candidate_id,
                    ImprovementContext,
                )
                if store.contains(
                    "improvement_contexts", improvement.source_candidate_id
                )
                else None
            )
            and not any(
                improvement == item.next_improvement for item in followup_handoffs
            )
            and not (
                store.contains(
                    "improvement_contexts",
                    f"{improvement.source_candidate_id}/round/{flow.round_index}",
                )
                and improvement
                == store.get(
                    "improvement_contexts",
                    f"{improvement.source_candidate_id}/round/{flow.round_index}",
                    ImprovementContext,
                )
            )
        ):
            raise ContractViolation(
                "Module 1 received inconsistent improvement evidence"
            )


def _check_archive_costs(
    store: ResultStore,
    state: Checkpoint,
    known: dict[str, Candidate],
    resident_ids: set[str],
    events: tuple[CostEvent, ...],
) -> None:
    """Archive cost receipts must cover residents plus every Module 3 event."""
    resident_cost_ids = {
        eid for cid in resident_ids for eid in known[cid].cost_event_ids
    }
    expected = {
        e.id for e in events if e.id in resident_cost_ids or e.stage == "evolve"
    }
    recorded = state.archive.cost_event_ids
    if expected != set(recorded) or len(set(recorded)) != len(recorded):
        raise ContractViolation("archive cost receipts do not reconcile")


def _check_failures(
    store: ResultStore,
    state: Checkpoint,
    failures: tuple[FailureRecord, ...],
) -> None:
    """The failure index must be unique and every trace must exist."""
    failure_ids = [failure.id for failure in failures]
    if len(set(failure_ids)) != len(failure_ids) or set(failure_ids) != set(
        state.failure_ids
    ):
        raise ContractViolation("failure index does not reconcile")
    for failure in failures:
        store.get("traces", failure.trace_ref, TraceRecord)


def _check_journal(store: ResultStore, events: tuple[CostEvent, ...]) -> None:
    """The independent operation journal must match the cost ledger."""
    journal = OperationJournal(store.root)
    try:
        for event in events:
            operation_entry = journal.entry(event.operation_id)
            usage = {name: getattr(event, name) for name in ResourceUsage.model_fields}
            if operation_entry is None or operation_entry.get("usage") != usage:
                raise ContractViolation("operation journal and cost ledger differ")
            component = operation_entry["component"]
            if (
                component.get("name"),
                component.get("version"),
                component.get("mode"),
            ) != (
                event.producer.name,
                event.producer.version,
                event.producer.mode,
            ):
                raise ContractViolation("operation journal producer mismatch")
    finally:
        journal.close()


def audit_store(
    store: ResultStore,
    components: ComponentSet | None = None,
    *,
    strict_components: bool = True,
) -> None:
    """Reconcile committed facts before resume/inspect; exports are never trusted.

    Historical inspection reads the task specification frozen in the manifest, so
    a later plugin or evaluator version does not make an old run unreadable.
    Resuming execution is strict: the assembled components must still match.
    """
    config = store.config()
    state, spec = _check_header(store, config, components, strict_components)
    events = _check_ledger(store, state)

    batches = _check_idea_batches(store, config, events)
    _check_checkpoint_bounds(state, config)
    known, traces = _check_candidates(store, config, state, spec, events)

    trials = store.records("search_trials", SearchTrial)
    _check_trials(store, state, trials, known)
    failures = store.records("failures", FailureRecord)
    failed_candidate_ids = _failed_candidate_ids(trials, failures)

    members = store.records("population_members", PopulationMember)
    legacy_population, members_by_id = _check_population(known, members)
    operations = store.records("search_operations", SearchOperationReceipt)
    operations_by_id, copied_members = _check_operations(
        store,
        config,
        state,
        components,
        strict_components,
        known,
        batches,
        members_by_id,
        legacy_population,
        operations,
    )

    updates = store.records("search_state_updates", AlgorithmStateUpdate)
    _check_algorithm_state(
        store,
        config,
        state,
        components,
        strict_components,
        operations_by_id,
        updates,
    )
    _check_placements(store, config, state, known, copied_members, failed_candidate_ids)
    resident_ids = _check_archive(store, config, spec, state, known)
    _check_admissions(store, known, resident_ids)

    decisions, handoffs = _check_decisions(
        store, store.records("candidates", Candidate), known, traces
    )
    followup_handoffs = _check_checkpoint_cursor(store, state, decisions, handoffs)
    _check_module_inputs(store, config, state, known, traces, followup_handoffs)
    _check_archive_costs(store, state, known, resident_ids, events)
    _check_failures(store, state, failures)
    _check_journal(store, events)

    ResearchService(
        store,
        components.registry if components is not None else None,
        task_spec=spec,
    ).audit()
