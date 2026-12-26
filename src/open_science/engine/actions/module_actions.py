"""Plan and continue post-admission module actions through the host gateway."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from open_science.core.contracts import Candidate, RunConfig
from open_science.core.protocols.components import (
    BaseResearchModule,
    ComponentSet,
    OperationContext,
)
from open_science.core.rules.invariants import ContractViolation
from open_science.core.schemas.search_control import (
    PopulationMember,
    PostRoundActionInput,
    SearchControlInput,
    SearchOperation,
    SearchOperationReceipt,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.engine.actions.followups import FollowupState, run_followups
from open_science.engine.runtime.operation_journal import OperationJournal
from open_science.engine.storage.result_store import ResultStore


@dataclass(frozen=True)
class ModuleActionOutcome:
    state: FollowupState
    control: SearchControlInput
    operations: tuple[SearchOperationReceipt, ...]


def run_module_actions(
    store: ResultStore,
    config: RunConfig,
    run_id: str,
    components: ComponentSet,
    journal: OperationJournal,
    request: PostRoundActionInput,
    state: FollowupState,
    context: Callable[[str], OperationContext],
    previous_results: tuple[SearchOperationReceipt, ...] = (),
) -> ModuleActionOutcome:
    """Modules own decisions; the gateway owns execution and sealed receipts."""
    owners: tuple[
        tuple[Literal["idea", "execution", "evolve"], BaseResearchModule], ...
    ] = (
        ("idea", components.idea),
        ("execution", components.execution),
        ("evolve", components.evolve),
    )

    def owned(
        owner: Literal["idea", "execution", "evolve"],
        actions: Iterable[SearchOperation],
    ) -> tuple[SearchOperation, ...]:
        return tuple(
            SearchOperation.model_validate(action).model_copy(update={"origin": owner})
            for action in actions
        )

    pending = tuple(
        action
        for owner, module in owners
        for action in owned(
            owner, module.plan_actions(request, context=context(f"{owner}/actions"))
        )
    )
    operations = previous_results
    count = 0
    control = request.control
    while pending:
        if count + len(pending) > 512:
            raise ContractViolation("modules requested too many followup operations")
        before = len(control.previous_operations)
        state = run_followups(
            store,
            config,
            run_id,
            control.round_index,
            components,
            journal,
            control,
            pending,
            state,
            offset=count,
        )
        count += len(pending)
        all_operations = store.records("search_operations", SearchOperationReceipt)
        batch = all_operations[before:]
        if len(batch) != len(pending):
            raise ContractViolation(
                "action batch did not produce one receipt per action"
            )
        operations += batch
        control = control.model_copy(
            update={
                "archive": state.archive,
                "search": control.search.model_copy(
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
        request = request.model_copy(update={"control": control})
        by_owner = {
            owner: tuple(item for item in batch if item.origin == owner)
            for owner, _ in owners
        }
        pending = tuple(
            action
            for owner, module in owners
            if by_owner[owner]
            for action in owned(
                owner,
                module.continue_actions(
                    request,
                    by_owner[owner],
                    context=context(f"{owner}/actions/{count}"),
                ),
            )
        )
    return ModuleActionOutcome(state, control, operations)
