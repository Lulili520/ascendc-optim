"""Provenance graph for measured observations. No model-generated causal claims."""

from collections import Counter

from open_science.core.contracts import digest
from open_science.core.files import read, save


def build(directory):
    nodes = {}
    edges = []
    runs = set()
    outcomes = Counter()

    def node(kind, key, **facts):
        ident = digest([kind, key])
        nodes[ident] = dict(kind=kind, key=key, **facts)
        return ident

    def link(a, b, relation):
        edges.append(dict(source=a, target=b, relation=relation))

    for path in sorted(directory.rglob("summary.json")):
        if path.parent.name == "rsi" or not (path.parent / "best.json").is_file():
            continue
        r = read(path)
        if (
            r.get("backend") != "direct-launch-v1"
            or r.get("mode") != "real"
            or r["run_id"] in runs
        ):
            continue
        runs.add(r["run_id"])
        root = path.parent
        task = node("question", [r["operator"], r["question"]], family=r["family"])
        run = node(
            "experiment",
            r["run_id"],
            case=r["case"],
            provider=r.get("provider"),
            revision=r.get("revision"),
            source=r.get("source"),
            reason=r["reason"],
            location=str(root.relative_to(directory)),
            cost=r["cost"],
        )
        link(task, run, "tested_by")
        candidates = {}
        by_id = {}
        for c in r["history"]:
            identity = node("measurement", c["candidate_id"], **c)
            candidates[c["candidate_id"]] = identity
            by_id[c["candidate_id"]] = c
            link(run, identity, "measured")
            if not c["parent_ids"]:
                continue
            parent = by_id[c["parent_ids"][0]]
            if parent["measurement_id"] != c["measurement_id"]:
                raise ValueError("heterogeneous evidence")
            old = candidates[parent["candidate_id"]]
            link(old, identity, "parent")
            outcomes[
                "regression_limit"
                if any(x["regression"] for x in c.get("panel", []))
                else "faster"
                if c["accepted"]
                else "tie"
                if parent["elapsed_us"] == c["elapsed_us"]
                else "slower"
            ] += 1
        plans = {}
        for a in r["actions"]:
            payload = a["payload"]
            if a["kind"] == "ascend.plan" and payload.get("plan_id", "") is None:
                outcomes["no_strategy"] += 1
            if a["kind"] == "ascend.plan" and payload.get("plan_id"):
                plan = read(root / "plans" / (payload["plan_id"] + ".json"))
                key = node(
                    "hypothesis",
                    payload["plan_id"],
                    summary=plan["summary"],
                    kinds=plan["kinds"],
                    static_work=plan.get("planning", {}).get("work"),
                )
                link(candidates[plan["parent_id"]], key, "proposed_on")
                plans[a["round"]] = key
            if a["kind"] == "ascend.review" and "decision" in payload:
                decision = payload["decision"]
                verdict = node(
                    "decision",
                    [r["run_id"], a["round"]],
                    decision=decision,
                    round_index=a["round"],
                )
                link(plans[a["round"]], verdict, "outcome")
                link(verdict, candidates[payload["best_id"]], "retained")
                if payload.get("candidate"):
                    link(verdict, candidates[payload["candidate"]], "tested")
                if decision.endswith("failed"):
                    outcomes[decision] += 1
    report = dict(runs=len(runs), observations=dict(outcomes), nodes=nodes, edges=edges)
    save(directory / "knowledge.json", report)
    return {
        "runs": len(runs),
        "nodes": len(nodes),
        "edges": len(edges),
        "observations": dict(outcomes),
    }
