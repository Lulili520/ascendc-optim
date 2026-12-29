"""Reconcile OpenRSI archives before learning or inheriting any source."""

import tempfile
from pathlib import Path

from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc.patches import replay
from open_science.cannbot import workflow
from open_science.cannbot.reflection import summarize
from open_science.cannbot.search import design_key
from open_science.core.contracts import Patch
from open_science.core.files import read, save
from open_science.knowledge.collect import extract


def audit(root, name, state, inherit, *, readonly=False):
    s = read(root / "summary.json")
    pin = read(root / "pinned.json")
    if not (
        s["mode"] == "real"
        and s["operator"] == name
        and s["reason"] in ("fixed_rounds", "implementation_blocked")
        and s["planning_rounds"] == state.rounds
        and s["agent_state"] == pin["agent_state"] == state.id
        and pin["inherited"] == (c.digest(inherit) if inherit else None)
        and s["cases"] == [i["case"] for i in panel.targets(panel.resolve(name))]
    ):
        raise ValueError(f"incomplete or mixed generation: {name}")
    # Recheck the entire accepted lineage, not just its last measurement.
    list(extract(root, s))
    history = s["history"]
    winner = None
    rows = []
    memory = list((inherit or {}).get("memory", []))
    measured = {}
    for i, item in enumerate(history):
        token = item["operation_id"]
        req = read(root / "receipts" / (token + ".json"))
        response = read(root / "evidence" / (token + ".json"))
        checksum = req.pop("request")
        if (
            c.digest(req) != checksum
            or req["operation"] != token
            or req["run"] != s["run_id"]
            or req["operator"] != name
        ):
            raise ValueError("measurement identity changed")
        result = panel.aggregate(req, response)
        if any(
            item[k] != result[k]
            for k in (
                "source_fingerprint",
                "accepted",
                "elapsed_us",
                "panel",
                "evidence_sha256",
            )
        ):
            raise ValueError("measurement differs from summary")
        if i == 0:
            if req["version"] != 0 or req.get("inherited") != (
                c.digest(inherit["results"]) if inherit else None
            ):
                raise ValueError("unexpected initial kernel")
        else:
            measured[token] = item
        if item["accepted"]:
            winner = item
    if (
        not winner
        or winner["candidate_id"] != s["best_id"]
        or winner["elapsed_us"] != s["best_us"]
        or s["baseline_us"] != history[0]["elapsed_us"]
    ):
        raise ValueError("wrong selected kernel")
    patch = Patch.model_validate(read(root / "best.json"))
    with tempfile.TemporaryDirectory() as tmp:
        if (
            replay(root / "starter", patch, Path(tmp) / "best")
            != winner["source_fingerprint"]
        ):
            raise ValueError("best patch does not reproduce verified source")
    reviews = {
        a["round"]: a["payload"]
        for a in s["actions"]
        if a["kind"] == "ascend.review" and a["status"] == "completed"
    }
    parent = history[0]
    use_cannbot = (
        workflow.enabled(state)
        if hasattr(state, "root")
        else getattr(state, "cannbot", False)
    )
    for action in s["actions"]:
        if action["kind"] != "ascend.plan" or action["status"] != "completed":
            continue
        folder = root / "attempts" / str(action["round"])
        row = read(folder / "reflection.json")
        if (
            row["plan_id"] != action["payload"]["plan_id"]
            or row["attempt"] != action["round"]
            or row["repair"] != action["payload"]["repair"]
            or row["operator"] != name
        ):
            raise ValueError("reflection mismatch")
        exp = None
        m = None
        verdict = (
            "planning_invalid" if action["payload"].get("invalid") else "no_strategy"
        )
        if row["plan_id"]:
            verdict = reviews[action["round"]]["decision"]
            plan = read(root / "plans" / (row["plan_id"] + ".json"))
            exp = plan["experiment"]
            if (
                c.digest(plan) != row["plan_id"]
                or plan.get("diagnosis_id") != action["payload"].get("diagnosis_id")
                or (
                    action["payload"].get("proposal_id")
                    and c.digest(plan.get("proposal"))
                    != action["payload"]["proposal_id"]
                )
                or read(folder / "experiment.json") != plan["experiment"]
            ):
                raise ValueError("plan or prediction changed")
        if row.get("operation"):
            m = measured.pop(row["operation"])
            if (
                row["outcome"] != ("accept" if m["accepted"] else "no_improvement")
                or row["source"] != m["source_fingerprint"]
            ):
                raise ValueError("incorrect reflection verdict")
        elif row["outcome"] != "no_strategy":
            if read(folder / "failure.json")["failure"] != row["outcome"]:
                raise ValueError("missing failure evidence")
        if (
            summarize(name, action["round"], action["payload"], exp, verdict, m, folder)
            != row
        ):
            raise ValueError("reflection not supported by evidence")
        if use_cannbot:
            workflow.Attempt(folder).verify(action["payload"], row, parent)
        if m and m["accepted"]:
            parent = m
        rows.append(
            dict(row, id=c.digest([s["run_id"], row["attempt"]]), family=s["family"])
        )
        if row["plan_id"]:
            memory.append(
                dict(
                    id=rows[-1]["id"],
                    parent=plan["source"],
                    design=design_key(plan),
                    source=row.get("source") if m else None,
                    confirmed=bool(m) and not row.get("review", {}).get("unconfirmed"),
                    outcome=row["outcome"],
                    mechanism=row.get("mechanism"),
                    error=row.get("error_signature") or row.get("diagnostic"),
                    delta_pct=[round(x["delta_pct"], 2) for x in row["cases"]],
                    next_check=row.get("next_check"),
                )
            )
    if measured or sum(not r["repair"] for r in rows) != state.rounds:
        raise ValueError("incomplete reflections")
    carry = dict(
        patch=patch.model_dump(mode="json"),
        fingerprint=winner["source_fingerprint"],
        results=read(root / "evidence" / (winner["operation_id"] + ".json"))["results"],
    )
    if memory:
        carry["memory"] = memory
    if readonly:
        if read(root / "winner.json") != carry:
            raise ValueError("winner archive changed")
    else:
        save(root / "winner.json", carry)
    return dict(
        rows=rows,
        baseline=s["baseline_us"],
        best=s["best_us"],
        tokens=s["cost"]["tokens"],
        speedup=s["baseline_us"] / s["best_us"],
        winner=c.digest(carry),
        run=s["run_id"],
    )
