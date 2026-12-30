"""Monotone single-parent selection. The measured seed is outside the archive."""

from open_science.ascendc.contract import improves
from open_science.core.contracts import ArchiveDirective, Contract
from open_science.core.protocols.components import (
    BaseSearchOperationHandler,
    EvolveModule,
)
from open_science.core.rules.invariants import comparison_key, is_valid
from open_science.core.schemas.search_control import SearchOperationEffect


def timing(candidate, spec):
    ev = candidate.evaluation
    (value,) = (m.value for m in ev.metrics if m.name == "elapsed_us")
    if (
        not is_valid(ev, spec)
        or spec.direction != "minimize"
        or spec.primary_metric != "elapsed_us"
        or ev.fidelity_level != "full"
        or value <= 0
        or ("panel" not in ev.artifacts and round(value, 2) != value)
    ):
        raise ValueError("invalid AscendC evaluation")
    return value


def select(search, candidate):
    spec = search.task_spec
    previous = [
        c for c in search.candidates if c.candidate_id != candidate.candidate_id
    ]
    for old in previous:
        if (
            comparison_key(old.evaluation) != comparison_key(candidate.evaluation)
            or old.evaluation.mode != candidate.evaluation.mode
        ):
            raise ValueError("incomparable AscendC measurements")
    best = min(
        (c for c in previous if c.evaluation.artifacts["accepted"]),
        key=lambda c: timing(c, spec),
    )
    if candidate.lineage.parent_ids != (best.candidate_id,):
        raise ValueError("candidate was not derived from the incumbent")
    improved = improves(timing(candidate, spec), timing(best, spec))
    if "panel" in candidate.evaluation.artifacts:
        from open_science.ascendc.panel import confirmed, decision

        old = best.evaluation.artifacts["panel"]
        new = candidate.evaluation.artifacts["panel"]
        if [(x["measurement_id"], x["elapsed_us"]) for x in old] != [
            (x["measurement_id"], x["parent_us"]) for x in new
        ]:
            raise ValueError("panel parent mismatch")
        improved = decision(
            [x["elapsed_us"] for x in old], [x["elapsed_us"] for x in new]
        )
        if "initial_us" in new[0]:
            repeat = [x["confirmation_us"] for x in new]
            improved = confirmed(
                [x["elapsed_us"] for x in old],
                [x["elapsed_us"] for x in new],
                [x["initial_us"] for x in new],
                None if all(x is None for x in repeat) else repeat,
            )
    if candidate.evaluation.artifacts["accepted"] is not improved:
        raise ValueError("worker and OpenRSI acceptance decisions disagree")
    return improved, candidate if improved else best


class ReviewInput(Contract):
    candidate: str | None


class ReviewResult(Contract):
    candidate: str | None
    decision: str
    best_id: str


class Review(BaseSearchOperationHandler):
    kind = "ascend.review"
    version = "1"
    parameter_model = ReviewInput
    result_model = ReviewResult
    replay_safe = True

    def __init__(self, backend):
        self.backend = backend
        self.mode = backend.mode

    def execute(self, operation, parameters, request, *, context):
        if parameters.candidate is None:
            decision = self.backend.failure_stage(context.round_index)
            (best_id,) = operation.source_ids
        else:
            (new,) = (
                c
                for c in request.search.candidates
                if c.candidate_id == parameters.candidate
            )
            improved, best = select(request.search, new)
            decision = "accept" if improved else "no_improvement"
            best_id = best.candidate_id
        if self.mode == "real" and not self.backend.frozen:
            from open_science.cannbot.reflection import reflect

            reflect(
                self.backend,
                context.round_index,
                decision,
                new.evaluation.artifacts if parameters.candidate else None,
            )
        return SearchOperationEffect(
            payload={
                "decision": decision,
                "best_id": best_id,
                "candidate": parameters.candidate,
            }
        )


class AscendEvolve(EvolveModule):
    replay_safe = True

    def __init__(self, backend):
        self.backend = backend
        self.mode = backend.mode

    def operation_handlers(self):
        return (Review(self.backend),)

    def propose(self, request, *, context=None):
        accepted, best = select(request.search, request.candidate)
        return ArchiveDirective(
            accept=accepted, niche_key=(0,), next_parent_ids=(best.candidate_id,)
        )
