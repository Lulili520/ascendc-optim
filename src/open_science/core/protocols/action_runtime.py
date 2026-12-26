"""The narrow host capability available while a search method is running."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from open_science.core.schemas.archive import ArchiveDirective
from open_science.core.schemas.search_control import (
    BatchArchiveDirective,
    SearchBatch,
    SearchEventInput,
    SearchOperation,
    SearchOperationReceipt,
)


@runtime_checkable
class DecisionReader(Protocol):
    """Optional point lookup for an experiment completed by this runtime."""

    def decision_for(self, receipt: SearchOperationReceipt) -> ArchiveDirective: ...


class ActionRuntime(Protocol):
    """Request host work and resume with its sealed receipt.

    An algorithm may decide when to request work, but it must not perform
    external side effects or write the result store outside this gateway.
    """

    @property
    def event(self) -> SearchEventInput: ...

    async def request(self, action: SearchOperation) -> SearchOperationReceipt: ...

    async def request_batch(self, batch: SearchBatch) -> BatchArchiveDirective: ...
