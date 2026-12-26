"""Implementation-independent dispatch, provenance, usage and sealing."""

import json

from open_science.core.contracts import (
    CostEvent,
    Evaluation,
    EvaluationDraft,
    Fidelity,
    Implementation,
    Problem,
    TraceRecord,
)
from open_science.core.protocols.components import OperationContext, TaskRegistry
from open_science.core.protocols.errors import ComponentError
from open_science.core.rules.invariants import ContractViolation, ledger_for
from open_science.core.rules.task_rules import validate_artifact
from open_science.engine.runtime.budget import BudgetExhausted, BudgetGuard
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.runtime.telemetry import (
    bind_reporter,
    remaining_seconds,
)
from open_science.engine.storage.result_store import ResultStore


class EvaluationGateway:
    """Run task evaluators with journaled budget checks and sealed results."""

    def __init__(
        self, registry: TaskRegistry, store: ResultStore, journal: OperationJournal
    ) -> None:
        self.registry = registry
        self.store = store
        self.journal = journal

    def evaluate(
        self,
        problem: Problem,
        implementation: Implementation,
        *,
        fidelity: Fidelity,
        event: CostEvent,
        context: OperationContext | None = None,
    ) -> Evaluation:
        spec = self.registry.get(problem.task_type)
        evaluator = self.registry.evaluator(problem.task_type)
        if fidelity not in spec.supported_fidelities:
            raise ContractViolation("unsupported evaluation fidelity")
        try:
            validate_artifact(problem, implementation.artifact)
        except ValueError as exc:
            raise ContractViolation(str(exc)) from exc
        if event.stage != "evaluator" or event.owner_id != implementation.candidate_id:
            raise ContractViolation("evaluation cost ownership mismatch")
        context = context or OperationContext(operation_id=event.operation_id)
        context = bind_reporter(context)

        def dispatch() -> EvaluationDraft:
            remaining = remaining_seconds()
            if remaining is not None and remaining <= 0:
                from open_science.core.contracts import ResourceUsage

                raise ComponentError(
                    "Evaluation budget exhausted: wall_clock",
                    usage=ResourceUsage(operation_units=0),
                    category="budget_exhausted",
                )
            # Workflows may request any number of measurements. Enforce the
            # shared budget for every fresh dispatch, not a one-eval assumption.
            if context.budget is not None:
                spent = ledger_for(self.store.records("cost_events", CostEvent))
                checkpoint = self.store.db.execute(
                    "SELECT body FROM checkpoints ORDER BY revision DESC LIMIT 1"
                ).fetchone()
                elapsed = json.loads(checkpoint[0])["elapsed_s"] if checkpoint else 0.0
                try:
                    guard = BudgetGuard(context.budget, elapsed)
                    guard.check(spent, **evaluator.usage_bound.model_dump())
                except BudgetExhausted as exc:
                    from open_science.core.contracts import ResourceUsage

                    raise ComponentError(
                        f"Evaluation budget exhausted: {exc}",
                        usage=ResourceUsage(operation_units=0),
                        category="budget_exhausted",
                    ) from exc
            return EvaluationDraft.model_validate(
                evaluator.evaluate(problem, implementation, fidelity, context=context)
            )

        try:
            result = self.journal.invoke(
                evaluator,
                context,
                [
                    problem.model_dump(mode="json"),
                    implementation.model_dump(mode="json"),
                    fidelity,
                ],
                EvaluationDraft,
                dispatch,
            )
        except ComponentError as exc:
            cost = CostEvent(
                operation_id=event.operation_id,
                stage=event.stage,
                owner_id=event.owner_id,
                producer=evaluator.producer(),
                **exc.usage.model_dump(),
            )
            self.store.put("cost_events", cost.id, cost)
            trace = TraceRecord(
                operation_id=event.operation_id,
                candidate_id=implementation.candidate_id,
                message=str(exc),
                details=exc.details,
                producer=evaluator.producer(),
            )
            self.store.put("traces", trace.id, trace)
            raise
        cost = CostEvent(
            operation_id=event.operation_id,
            stage=event.stage,
            owner_id=event.owner_id,
            producer=evaluator.producer(),
            **result.usage.model_dump(),
        )
        self.store.put("cost_events", cost.id, cost)
        trace = TraceRecord(
            operation_id=event.operation_id,
            candidate_id=implementation.candidate_id,
            message=result.trace_message,
            details=result.trace_details,
            producer=evaluator.producer(),
        )
        self.store.put("traces", trace.id, trace)
        ev = Evaluation(
            artifacts=result.artifacts,
            candidate_id=implementation.candidate_id,
            problem_id=problem.id,
            artifact_digest=implementation.artifact.content_digest(),
            evaluator_id=spec.evaluator_id,
            evaluator_version=spec.evaluator_version,
            instance_set_digest=result.instance_set_digest,
            fidelity_level=fidelity,
            metrics=result.metrics,
            validity_flags=result.validity_flags,
            replication_check=result.replication_check,
            trace_ref=trace.id,
            cost_event_id=cost.id,
            producer=evaluator.producer(),
        )
        self.store.put("evaluations", ev.id, ev)
        return ev
