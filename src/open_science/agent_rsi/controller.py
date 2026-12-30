"""Turn one complete generation into a reviewed candidate Agent."""

from open_science.ascendc import contract as c
from open_science.core.checkpoint import once
from open_science.core.files import read
from open_science.harness.runner import profile_for, stage_models

from . import methods, scorecard
from .evaluation import metrics, retrospective
from .evolution import propose
from .state import freeze


def finish(
    root,
    state,
    names,
    incumbent,
    previous,
    reference,
    results,
    *,
    archived_lessons=None,
):
    if set(results) != set(names) or any(
        sum(not row["repair"] for row in results[n]["rows"]) != state.rounds
        or any(row["operator"] != n for row in results[n]["rows"])
        for n in names
    ):
        raise RuntimeError("incomplete operator histories")
    stats = metrics(results)
    if stats["rounds"] != len(names) * state.rounds:
        raise RuntimeError("generation incomplete")
    rows = [r for n in names for r in results[n]["rows"]]
    once(root / "analysis.json", dict(metrics=stats, reflections=rows))
    once(
        root / "scorecard.json",
        scorecard.report(results, stats, stage_models(profile_for(state), state.model)),
    )
    verdict = retrospective(results, previous, reference)
    selected = incumbent if verdict["accept"] is False else state
    once(
        root / "assessment.json",
        dict(verdict, evaluated=state.id, selected=selected.id),
    )
    evaluated_lessons = read(state.root / "knowledge/lessons.json")
    config_errors = [
        dict(id=row["id"], operator=row["operator"], reason=row["diagnostic"])
        for row in rows
        if row.get("failure_type") == "agent_config"
    ]
    if config_errors:
        once(root / "agent_config_errors.json", dict(errors=config_errors))
    evidence = [r for r in rows if r.get("failure_type") != "agent_config"]
    review = methods.review(evaluated_lessons, evidence)
    once(root / "method_review.json", review)
    lessons = (
        propose(root, selected, evidence)
        if archived_lessons is None
        else archived_lessons
    )
    proposal = freeze(
        root / "candidate", selected.model, selected, evidence, lessons, evidence=state
    )
    once(
        root / "proposal.json",
        dict(
            parent=selected.id,
            candidate=proposal.id,
            status="pending_next_generation",
            training=c.digest(rows),
            training_operators=list(names),
            training_rounds=stats["rounds"],
        ),
    )
    record = dict(
        verdict,
        evaluated=state.id,
        incumbent=incumbent.id,
        selected=selected.id,
        next_candidate=proposal.id,
        winners={n: r["winner"] for n, r in results.items()},
    )
    once(root / "decision.json", record)
    return record
