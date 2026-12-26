"""Bridge controller decisions and facts sealed by the host in one round."""

from dataclasses import dataclass

from open_science.core.contracts import (
    Checkpoint,
    CostEvent,
    ExperimentResult,
    FailureRecord,
    Idea,
)
from open_science.core.protocols.workflow import (
    CompleteRound,
    Dispatch,
    Finish,
    Transition,
    Wait,
    WorkflowController,
    WorkflowPhase,
    WorkflowView,
)
from open_science.core.rules.invariants import ContractViolation, ledger_for
from open_science.core.schemas.search_control import (
    BatchArchiveDirective,
    SearchOperationReceipt,
)
from open_science.engine.interaction import WorkflowProgress
from open_science.engine.storage.result_store import ResultStore


@dataclass
class WorkflowSession:
    """Transient cursor. Durable recovery starts with the frozen first dispatch."""

    controller: WorkflowController
    view: WorkflowView
    pending: Dispatch

    def advance(
        self,
        store: ResultStore,
        current: Checkpoint,
        *,
        phase: WorkflowPhase,
        receipts: tuple[SearchOperationReceipt, ...] = (),
        batch_decision: BatchArchiveDirective | None = None,
        idea: Idea | None = None,
        experiment: ExperimentResult | None = None,
        failure: FailureRecord | None = None,
    ) -> Transition:
        # Include module followups and recovery actions, not just pre-round requests.
        if phase in ("settled", "failed", "controlled"):
            receipts = tuple(
                op
                for op in store.records("search_operations", SearchOperationReceipt)
                if op.round_index == self.view.round_index
            )
        # A dispatch that omits state carries the current view state forward.
        state = self.view.state if self.pending.state is None else self.pending.state
        self.view = self.view.model_copy(
            update={
                "phase": phase,
                "receipts": receipts,
                "idea": idea,
                "experiment": experiment,
                "batch_decision": batch_decision,
                "failure": failure,
                "state": state,
                "candidate_ids": current.candidate_ids,
                "parent_ids": current.next_parent_ids,
                "archive": current.archive,
                "cost_ledger": current.cost_ledger
                if current.next_round > self.view.round_index
                else ledger_for(store.records("cost_events", CostEvent)),
            }
        )
        transition = self.controller.advance(self.view.model_copy(deep=True))
        if isinstance(transition, Dispatch):
            self.pending = transition
        return transition

    def component_failed(
        self, store: ResultStore, checkpoint: Checkpoint
    ) -> Checkpoint:
        """Expose a recovered component failure at the same commit boundary."""
        transition = self.advance(
            store,
            checkpoint,
            phase="failed",
            idea=self.view.idea,
            experiment=self.view.experiment,
            failure=store.latest("failures", FailureRecord),
        )
        if not isinstance(transition, (CompleteRound, Finish)):
            raise ContractViolation("Recovered failure requires a terminal transition")
        return self.complete(store, checkpoint, transition)

    def complete(
        self,
        store: ResultStore,
        checkpoint: Checkpoint,
        transition: CompleteRound | Finish,
    ) -> Checkpoint:
        key = f"{self.view.run_id}/{self.view.round_index}"
        waiting = (
            isinstance(transition, Wait)
            and checkpoint.next_round < self.view.max_rounds
        )
        progress = WorkflowProgress(
            round_index=self.view.round_index,
            state={} if isinstance(transition, Finish) else transition.state,
            question=transition.question
            if isinstance(transition, Wait) and waiting
            else None,
            question_id=key if waiting else None,
            finish=transition.reason if isinstance(transition, Finish) else None,
        )
        store.put("workflow_progress", key, progress)
        if checkpoint.status == "stopped":
            return checkpoint
        if progress.question_id:
            return checkpoint.model_copy(
                update={"status": "paused", "stop_reason": "waiting_for_reply"}
            )
        if progress.finish:
            return checkpoint.model_copy(
                update={"status": "completed", "stop_reason": progress.finish}
            )
        return checkpoint
