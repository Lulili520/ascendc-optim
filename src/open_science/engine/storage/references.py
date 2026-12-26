"""Verify aggregate snapshots against the immutable records they embed.

Aggregates keep full copies so a run can be read without a hydrate step. The
write boundary proves those copies are identical to the sealed records; audits
call the same check without trusting the aggregate.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from open_science.core.contracts import (
    Candidate,
    Contract,
    Evaluation,
    ExperimentResult,
    ExperimentRun,
    ExperimentSpec,
    FailureRecord,
    Feedback,
    Implementation,
    Record,
)
from open_science.core.rules.invariants import ContractViolation

if TYPE_CHECKING:
    from open_science.engine.storage.result_store import ResultStore


def require_same(
    store: ResultStore,
    kind: str,
    model: type[Record],
    records: Iterable[Record],
) -> None:
    for record in records:
        if store.get(kind, record.id, model) != record:
            raise ContractViolation(f"stored {kind} record differs from the copy")


def check_embedded(store: ResultStore, kind: str, value: Contract) -> None:
    """Reject aggregates whose embedded copies disagree with sealed records."""
    if kind == "candidates" and isinstance(value, Candidate):
        require_same(store, "implementations", Implementation, (value.implementation,))
        require_same(store, "evaluations", Evaluation, (value.evaluation,))
        require_same(store, "feedbacks", Feedback, value.feedbacks)
    elif kind == "experiment_results" and isinstance(value, ExperimentResult):
        for fact_kind, model, facts in (
            ("implementations", Implementation, value.implementations),
            ("evaluations", Evaluation, value.evaluations),
            ("experiment_specs", ExperimentSpec, value.experiments),
            ("experiment_runs", ExperimentRun, value.runs),
            ("feedbacks", Feedback, value.feedbacks),
        ):
            require_same(store, fact_kind, model, facts)
        if value.analysis is not None:
            require_same(
                store,
                "experiment_reports",
                type(value.analysis),
                (value.analysis,),
            )
        require_same(store, "failures", FailureRecord, value.failures)
