"""Fixed planning rounds. Compiler repairs stay within the current round."""

from open_science.core.protocols.workflow import CompleteRound, Dispatch, Finish
from open_science.core.schemas.search_control import SearchOperation


class AscendWorkflow:
    version = "3"

    def __init__(self, *, rounds, max_repairs, verify=False):
        self.rounds = rounds
        self.max_repairs = max_repairs
        self.verify = verify

    def advance(self, view):
        state = dict(view.state) or dict(
            best_id=view.candidate_ids[0], version=0, repairs=0, replans=0, completed=0
        )
        parent = state["best_id"]

        def action(kind, **params):
            return Dispatch(
                operation=SearchOperation(kind=kind, source_ids=(parent,), **params),
                state=state,
            )

        def complete():
            state.update(completed=state["completed"] + 1, repairs=0)
            if state["completed"] >= self.rounds:
                return Finish(reason="fixed_rounds")
            return CompleteRound(state=state)

        if view.phase == "start":
            if view.cost_ledger.eval_units >= view.budget.eval_units:
                return Finish(reason="budget_exhausted")
            return action(
                "ascend.plan",
                payload={k: state[k] for k in ("version", "repairs", "replans")},
            )
        receipt = view.receipts[-1]
        if receipt.status == "skipped":
            return Finish(reason=receipt.reason or "budget_exhausted")
        if receipt.kind == "experiment":
            return action(
                "ascend.review", payload={"candidate": receipt.primary_result_id}
            )
        if receipt.status == "failed":
            return Finish(reason=receipt.reason or "operation_failed")
        if receipt.kind == "ascend.plan":
            if receipt.payload["plan_id"] is None:
                return complete()
            return action("experiment", goal=receipt.payload["plan_id"])
        decision = receipt.payload["decision"]
        if self.verify:
            return Finish(
                reason="verification_complete"
                if decision in ("accept", "no_improvement")
                else decision
            )
        if decision == "accept":
            state.update(
                best_id=receipt.payload["best_id"],
                version=state["version"] + 1,
                repairs=0,
            )
        elif decision == "build_failed" and state["repairs"] < self.max_repairs:
            state["repairs"] += 1
            return CompleteRound(state=state)
        elif decision in ("build_failed", "precision_failed", "implementation_invalid"):
            if state["replans"] >= self.rounds - 1:
                return Finish(reason="implementation_blocked")
            state.update(replans=state["replans"] + 1, repairs=0)
        elif decision != "no_improvement":
            return Finish(reason=decision)
        return complete()
