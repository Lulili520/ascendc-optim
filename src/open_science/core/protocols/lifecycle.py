"""Optional run-level policy. Only finishing work may spend resources."""

from typing import Literal

from pydantic import Field, JsonValue

from open_science.core.contracts import Contract, ResourceUsage, SearchContext
from open_science.core.protocols.components import OperationContext


class RunBoundary(Contract):
    run_id: str
    rounds: int
    reason: str | None = None
    status: str


class FinishResult(Contract):
    status: Literal["completed", "deferred", "failed", "empty"] = "completed"
    reason: str | None = None
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    usage: ResourceUsage = ResourceUsage(operation_units=0)


class RunLifecycle:
    """Notifications must be pure. Host journals the optional finishing operation."""

    def on_run_start(self, event: RunBoundary) -> None:
        pass

    def on_run_finishing(
        self, event: RunBoundary, search: SearchContext, context: OperationContext
    ) -> FinishResult:
        return FinishResult(status="empty")

    def on_run_finished(self, event: RunBoundary, result: FinishResult) -> None:
        pass
