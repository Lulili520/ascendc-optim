"""Optional measured seed floor; independent of research calls and population policy."""

from __future__ import annotations

from time import monotonic

from open_science.core.contracts import (
    Admission,
    Candidate,
    CostEvent,
    Implementation,
    Lineage,
    OperatorCall,
    digest,
)
from open_science.core.protocols.components import OperationContext
from open_science.core.rules.invariants import ledger_for
from open_science.engine.evaluation.conditions import configured_conditions
from open_science.engine.evaluation.gateway import EvaluationGateway
from open_science.engine.evaluation.registry import TaskTypeRegistry
from open_science.engine.runtime.budget import BudgetExhausted, BudgetGuard
from open_science.engine.runtime.locking import run_lock
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.storage.result_store import ResultStore


def ensure_seed_baseline(
    store: ResultStore, registry: TaskTypeRegistry, *, for_template: bool = False
) -> None:
    """Score a frozen seed exactly once, retaining it outside the search archive.

    The launch metadata, not a current mutable file, controls resumed runs. No
    research method is called and the provenance Idea is explicitly a supplied
    seed. Template visualization also requires this measurement before research.
    A successful gateway receipt is reused after a transaction rollback.
    """
    enabled = store.meta("launch")["settings"].get("evaluate_seed", False)
    if for_template and store.config().research_inputs.seeds:
        enabled = True
    if not enabled:
        return
    with run_lock(store.root):
        state = store.checkpoint()
        cid = digest({"run": state.run_id, "source": "benchmark_seed"})
        if store.contains("candidates", cid) or state.status in (
            "stopped",
            "completed",
        ):
            return
        config = store.config()
        if len(config.research_inputs.seeds) != 1:
            raise ValueError(
                "Seed baseline evaluation requires exactly one configured seed"
            )
        seed = config.research_inputs.seeds[0]
        task = registry.get(config.problem.task_type)
        evaluator = registry.evaluator(config.problem.task_type)
        operation = f"{state.run_id}/seed/evaluator"
        context = OperationContext(
            run_id=state.run_id,
            operation_id=operation,
            seed=config.seed,
            run_dir=str(store.root),
            budget=config.budget,
        )
        journal = OperationJournal(store.root)
        started = monotonic()
        try:
            bound = journal.projected_usage(((operation, evaluator),))
            try:
                BudgetGuard(config.budget, state.elapsed_s).check(
                    state.cost_ledger, **bound.model_dump()
                )
            except BudgetExhausted as exc:
                with store.transaction():
                    store.save_checkpoint(
                        state.model_copy(
                            update={
                                "status": "stopped",
                                "stop_reason": f"seed_budget:{exc}",
                            }
                        )
                    )
                return
            implementation = Implementation(
                candidate_id=cid,
                idea_id=None,
                artifact=seed.artifact,
                operator_trace=(OperatorCall(operator_id="BenchmarkSeed"),),
            )
            with store.transaction():
                store.put("implementations", implementation.id, implementation)
                evaluation = EvaluationGateway(registry, store, journal).evaluate(
                    config.problem,
                    implementation,
                    fidelity=task.terminal_fidelity,
                    event=CostEvent(
                        operation_id=operation,
                        stage="evaluator",
                        owner_id=cid,
                        producer=evaluator.producer(),
                    ),
                    context=context,
                )
                own = tuple(
                    e
                    for e in store.records("cost_events", CostEvent)
                    if e.owner_id == cid
                )
                candidate = Candidate(
                    candidate_id=cid,
                    problem_id=config.problem.id,
                    idea_id=None,
                    seed_id=seed.seed_id,
                    idea_sketch="Supplied benchmark seed",
                    implementation=implementation,
                    evaluation=evaluation,
                    feedbacks=(),
                    lineage=Lineage(operator=OperatorCall(operator_id="BenchmarkSeed")),
                    cost_event_ids=tuple(sorted(event.id for event in own)),
                )
                store.put("candidates", cid, candidate)
                store.set_meta(
                    f"evaluation_conditions:{evaluation.id}",
                    configured_conditions(task, evaluation, seed=context.seed),
                )
                store.put(
                    "admissions",
                    cid,
                    Admission(
                        candidate_id=cid,
                        outcome="rejected",
                        reason="seed_baseline_outside_population",
                    ),
                )
                store.save_checkpoint(
                    state.model_copy(
                        update={
                            "candidate_ids": state.candidate_ids + (cid,),
                            "cost_ledger": ledger_for(
                                store.records("cost_events", CostEvent)
                            ),
                            "elapsed_s": state.elapsed_s + monotonic() - started,
                        }
                    )
                )
                store.log(
                    {
                        "event": "seed_evaluated",
                        "candidate_id": cid,
                        "evaluation_id": evaluation.id,
                    }
                )
        finally:
            journal.close()
