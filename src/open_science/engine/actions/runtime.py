"""In-process request/response bridge between Module 3 and host actions."""

from __future__ import annotations

from typing import Literal

from open_science.core.protocols.components import ComponentSet
from open_science.core.rules.invariants import ContractViolation
from open_science.core.schemas.archive import ArchiveDirective
from open_science.core.schemas.candidate import Candidate
from open_science.core.schemas.run import RunConfig
from open_science.core.schemas.search_control import (
    BatchArchiveDirective,
    PopulationMember,
    SearchBatch,
    SearchEventInput,
    SearchOperation,
    SearchOperationReceipt,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.actions.followups import (
    FollowupState,
    run_followups,
    run_search_batch,
)
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.storage.result_store import ResultStore


class SearchActionRuntime:
    """Run one request at a time, then expose refreshed sealed search facts."""

    def __init__(
        self,
        store: ResultStore,
        config: RunConfig,
        run_id: str,
        components: ComponentSet,
        journal: OperationJournal,
        event: SearchEventInput,
        state: FollowupState,
        *,
        phase: str = "selection",
        round_candidate_id: str | None = None,
        origin: Literal["evolve", "workflow"] = "evolve",
    ) -> None:
        self._store = store
        self._config = config
        self._run_id = run_id
        self._components = components
        self._journal = journal
        self._event = event
        self._phase = phase
        self._origin = origin
        self._round_candidate_id = round_candidate_id
        self.state = state
        self.results: tuple[SearchOperationReceipt, ...] = ()
        self._count = 0

    @property
    def event(self) -> SearchEventInput:
        return self._event

    async def request(self, action: SearchOperation) -> SearchOperationReceipt:
        if self._count >= 512:
            raise ContractViolation(f"{self._origin} requested too many actions")
        action = SearchOperation.model_validate(action).model_copy(
            update={"origin": self._origin}
        )
        before = self._store.record_count("search_operations")
        self.state = run_followups(
            self._store,
            self._config,
            self._run_id,
            self._event.round_index,
            self._components,
            self._journal,
            self._event,
            (action,),
            self.state,
            offset=self._count,
            phase=self._phase,
        )
        operations = self._store.records("search_operations", SearchOperationReceipt)
        batch = operations[before:]
        if len(batch) != 1 or batch[0].action != action:
            raise ContractViolation("action request has no matching sealed receipt")
        self._count += 1
        self.results += batch
        self._refresh_event(operations)
        return batch[0]

    def decision_for(self, receipt: SearchOperationReceipt) -> ArchiveDirective:
        """Resolve a sealed experiment by candidate ID, independent of history order."""
        if (
            receipt.status != "completed"
            or receipt.kind not in ("experiment", "evaluate_idea")
            or receipt.primary_result_id is None
            or receipt not in self.results
        ):
            raise ContractViolation("expected a completed experiment from this runtime")
        return self._store.get(
            "search_decisions", receipt.primary_result_id, ArchiveDirective
        )

    async def request_batch(self, batch: SearchBatch) -> BatchArchiveDirective:
        """Run independent experiment branches and return their aggregate decision."""
        batch = SearchBatch.model_validate(batch)
        if self._count + len(batch.actions) > 512:
            raise ContractViolation(f"{self._origin} requested too many actions")
        actions = tuple(
            SearchOperation.model_validate(action).model_copy(
                update={"origin": self._origin}
            )
            for action in batch.actions
        )
        before = self._store.record_count("search_operations")
        self.state, receipts, aggregate = run_search_batch(
            self._store,
            self._config,
            self._run_id,
            self._event.round_index,
            self._components,
            self._journal,
            self._event,
            SearchBatch(actions=actions),
            self.state,
            round_candidate_id=self._round_candidate_id,
            offset=self._count,
            phase=self._phase,
        )
        operations = self._store.records("search_operations", SearchOperationReceipt)
        sealed = operations[before:]
        if (
            len(sealed) != len(actions)
            or tuple(item.operation_id for item in sealed)
            != tuple(item.operation_id for item in receipts)
            or tuple(item.operation_id for item in sealed)
            != tuple(item.receipt_id for item in aggregate.branches)
        ):
            raise ContractViolation("batch request has no matching sealed receipts")
        self._count += len(actions)
        self.results += sealed
        self._refresh_event(operations)
        return aggregate

    def _refresh_event(self, operations: tuple[SearchOperationReceipt, ...]) -> None:
        """Expose the latest sealed search facts before the method resumes."""
        candidates = self._store.records("candidates", Candidate)
        anchor_id = (
            self._event.candidate.candidate_id
            if self._event.phase == "after_evaluation"
            and self._event.candidate is not None
            else None
        )
        current = next(
            (item for item in candidates if item.candidate_id == anchor_id),
            candidates[-1] if candidates else None,
        )
        self._event = self._event.model_copy(
            update={
                "archive": self.state.archive,
                "search": self._event.search.model_copy(
                    update={
                        "candidates": candidates,
                        "trials": self._store.records("search_trials", SearchTrial),
                    }
                ),
                "candidate": current,
                "previous_operations": operations,
                "population_members": self._store.records(
                    "population_members", PopulationMember
                ),
            }
        )
