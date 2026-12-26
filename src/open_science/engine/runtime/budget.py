"""Monotonic budget guard and exhaustion error shared by runtimes."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic

from open_science.core.contracts import Budget, CostLedger


class BudgetExhausted(RuntimeError):
    pass


class BudgetGuard:
    def __init__(
        self,
        budget: Budget,
        elapsed_s: float,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.budget = budget
        self._clock = clock
        self._started = clock()
        self._previous_elapsed = elapsed_s

    def elapsed(self) -> float:
        return self._previous_elapsed + max(0.0, self._clock() - self._started)

    def check(
        self,
        ledger: CostLedger,
        *,
        operation_units: int,
        eval_units: int,
        tokens: int = 0,
        llm_calls: int = 0,
    ) -> None:
        if self.elapsed() >= self.budget.wall_clock_s:
            raise BudgetExhausted("wall_clock")
        if ledger.operation_units + operation_units > self.budget.operation_units:
            raise BudgetExhausted("operation_units")
        if ledger.eval_units + eval_units > self.budget.eval_units:
            raise BudgetExhausted("eval_units")
        if (
            self.budget.tokens is not None
            and ledger.tokens + tokens > self.budget.tokens
        ):
            raise BudgetExhausted("tokens")
        if (
            self.budget.llm_calls is not None
            and ledger.llm_calls + llm_calls > self.budget.llm_calls
        ):
            raise BudgetExhausted("llm_calls")
