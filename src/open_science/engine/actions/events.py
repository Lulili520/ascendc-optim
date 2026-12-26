"""Dispatch optional algorithm actions at non-default workflow boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from open_science.core.protocols.components import (
    BaseResearchModule,
    ComponentSet,
    OperationContext,
)
from open_science.core.rules.invariants import ContractViolation
from open_science.core.schemas.candidate import Candidate
from open_science.core.schemas.run import RunConfig
from open_science.core.schemas.search_control import (
    PopulationMember,
    SearchEventInput,
    SearchOperation,
    SearchOperationReceipt,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.actions.followups import FollowupState, run_followups
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.storage.result_store import ResultStore


def run_search_event(
    store: ResultStore,
    config: RunConfig,
    run_id: str,
    components: ComponentSet,
    journal: OperationJournal,
    event: SearchEventInput,
    state: FollowupState,
) -> tuple[FollowupState, tuple[SearchOperationReceipt, ...]]:
    """Execute and receipt event actions in deterministic module order."""

    owners: tuple[
        tuple[
            Literal["idea", "execution", "evolve"],
            BaseResearchModule,
        ],
        ...,
    ] = (
        ("idea", components.idea),
        ("execution", components.execution),
        ("evolve", components.evolve),
    )

    def owned(
        owner: Literal["idea", "execution", "evolve"],
        values: Iterable[SearchOperation],
    ) -> tuple[SearchOperation, ...]:
        return tuple(
            SearchOperation.model_validate(value).model_copy(update={"origin": owner})
            for value in values
        )

    def context(owner: str, count: int) -> OperationContext:
        return OperationContext(
            run_id=run_id,
            operation_id=f"{run_id}/{event.round_index}/{event.phase}/{owner}/hooks/{count}",
            round_index=event.round_index,
            seed=config.seed,
            run_dir=str(store.root),
            candidate_id=(
                event.candidate.candidate_id if event.candidate is not None else None
            ),
            budget=config.budget,
            history=store.records,
        )

    pending = tuple(
        action
        for owner, module in owners
        for action in owned(
            owner, module.on_search_event(event, context=context(owner, 0))
        )
    )
    results: tuple[SearchOperationReceipt, ...] = ()
    count = 0
    while pending:
        if count + len(pending) > 512:
            raise ContractViolation("modules requested too many event operations")
        before = store.record_count("search_operations")
        state = run_followups(
            store,
            config,
            run_id,
            event.round_index,
            components,
            journal,
            event,
            pending,
            state,
            offset=count,
            phase=event.phase,
        )
        count += len(pending)
        all_operations = store.records("search_operations", SearchOperationReceipt)
        batch = all_operations[before:]
        if len(batch) != len(pending):
            raise ContractViolation(
                "event action batch did not produce one receipt per action"
            )
        results += batch
        event = event.model_copy(
            update={
                "archive": state.archive,
                "search": event.search.model_copy(
                    update={
                        "candidates": store.records("candidates", Candidate),
                        "trials": store.records("search_trials", SearchTrial),
                    }
                ),
                "previous_operations": all_operations,
                "population_members": store.records(
                    "population_members", PopulationMember
                ),
            }
        )
        pending = tuple(
            action
            for owner, module in owners
            for action in owned(
                owner,
                module.continue_search_event(
                    event,
                    tuple(item for item in batch if item.origin == owner),
                    context=context(owner, count),
                ),
            )
        )
    return state, results
