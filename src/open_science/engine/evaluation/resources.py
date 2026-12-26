"""Resources shared by the execution stage and the device evaluator."""

from collections.abc import Iterable
from dataclasses import dataclass

from open_science.core.contracts import CostEvent, ResourceUsage
from open_science.core.protocols.components import OperationContext, TaskRegistry
from open_science.core.protocols.errors import ComponentError
from open_science.core.rules.invariants import ledger_for
from open_science.engine.runtime.budget import BudgetExhausted, BudgetGuard
from open_science.engine.runtime.operation_journal import (
    OperationJournal,
    UsageBound,
)
from open_science.engine.storage.result_store import ResultStore


@dataclass(frozen=True)
class ExperimentRuntime:
    """Run-scoped store, registry, journal and budget handles for an experiment."""

    store: ResultStore
    registry: TaskRegistry
    journal: OperationJournal
    candidate_id: str
    evaluation_context: OperationContext

    def check_budget(self, calls: Iterable[tuple[str, UsageBound]]) -> None:
        """Check an attempt before generation as well as at each actual dispatch."""
        budget = self.evaluation_context.budget
        if budget is None:
            return
        spent = ledger_for(self.store.records("cost_events", CostEvent))
        bound = self.journal.projected_usage(calls)
        try:
            BudgetGuard(budget, self.store.checkpoint().elapsed_s).check(
                spent, **bound.model_dump()
            )
        except BudgetExhausted as exc:
            raise ComponentError(
                f"Experiment attempt budget exhausted: {exc}",
                usage=ResourceUsage(operation_units=0),
                category="budget_exhausted",
            ) from exc
