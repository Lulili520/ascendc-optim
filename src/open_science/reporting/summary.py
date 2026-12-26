"""Export one completed or paused run using validated timings from the controller."""

from open_science.core.files import save


def publish(backend, checkpoint, candidates, best, durations, operations):
    root = backend.root
    start = next(c for c in candidates if c.seed_id)
    history = [
        dict(
            candidate_id=c.candidate_id,
            parent_ids=list(c.lineage.parent_ids),
            elapsed_us=durations[c.candidate_id],
            **c.evaluation.artifacts,
        )
        for c in candidates
    ]
    actions = [
        dict(
            round=r.round_index,
            kind=r.kind,
            status=r.status,
            reason=r.reason,
            payload=r.payload,
        )
        for r in operations
    ]
    summary = dict(
        task=backend.problem.id,
        run_id=checkpoint.run_id,
        backend=backend.identity,
        mode=backend.mode,
        status=checkpoint.status,
        reason=checkpoint.stop_reason,
        agent_state=backend.agent_state.id
        if getattr(backend, "agent_state", None)
        else None,
        operator=backend.row["operator"],
        provider=backend.row.get("provider"),
        revision=backend.row.get("revision"),
        source=backend.row["source"],
        case=backend.case,
        question=backend.row["question"],
        family=backend.row["family"],
        baseline_us=durations[start.candidate_id],
        best_us=durations[best.candidate_id],
        speedup=durations[start.candidate_id] / durations[best.candidate_id],
        best_id=best.candidate_id,
        version=best.evaluation.artifacts["version"],
        planning_rounds=sum(
            a["kind"] == "ascend.plan"
            and a["status"] == "completed"
            and not a["payload"].get("repair", 0)
            for a in actions
        ),
        history=history,
        actions=actions,
        cost=checkpoint.cost_ledger.model_dump(exclude={"event_ids"}),
    )
    if getattr(backend, "fixed", False):
        summary.update(
            cases=backend.panel_cases,
            aggregation="geometric_mean",
            max_regression_pct=5,
        )
    save(root / "summary.json", summary)
    patch = best.implementation.artifact
    save(root / "best.json", patch.model_dump(mode="json"))
    (root / "best.patch").write_text(patch.diff)
    return summary
