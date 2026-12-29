"""Reconcile OpenRSI archives before learning or inheriting any source."""

import math
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from open_science.agents.reflection import summarize
from open_science.agents.search import design_key
from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc.patches import replay
from open_science.core.contracts import Patch
from open_science.core.files import read, save
from open_science.knowledge.collect import extract

from .learning import calibration
from .scorecard import archived_rates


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


def metrics(results):
    rows = [r for v in results.values() for r in v["rows"]]
    planned = [r for r in rows if not r["repair"]]
    built = [
        r
        for r in planned
        if r["outcome"]
        not in ("no_strategy", "planning_invalid", "implementation_invalid")
    ]
    counts = Counter(r["outcome"] for r in rows)
    failures = [
        (r["operator"], r.get("error_signature") or r["diagnostic"])
        for r in rows
        if "diagnostic" in r
    ]

    def ratio(a, b):
        return a / b if b else None

    # Preserve the full combination. Never assign its causal effect to one label.
    combinations = {}
    for row in rows:
        if not (row.get("optimization") and row.get("cases")):
            continue
        opt = row["optimization"]
        key = (
            opt["primary"],
            tuple(sorted(opt["supporting"])),
            opt["bottleneck"]["category"],
        )
        item = combinations.setdefault(
            key,
            dict(
                primary=key[0],
                supporting=list(key[1]),
                bottleneck=key[2],
                measured=0,
                accepted=0,
                regressions=0,
            ),
        )
        item["measured"] += 1
        item["accepted"] += int(row["outcome"] == "accept")
        item["regressions"] += int(bool(row["regressions"]))
    # Exposure is observable. Actual model reliance and causal effect are not.
    exposure = {}
    origins = {}
    critic_measured = critic_accepted = 0
    for row in rows:
        if not row["repair"]:
            origins[row["operator"]] = row
        origin = origins.get(row["operator"], {})
        if origin.get("critic_used"):
            critic_measured += int(bool(row["cases"]))
            critic_accepted += int(row["outcome"] == "accept")
        for key in origin.get("retrieved", []):
            tally = exposure.setdefault(key, dict(rounds=0, measured=0, accepted=0))
            tally["rounds"] += int(not row["repair"])
            tally["measured"] += int(bool(row["cases"]))
            tally["accepted"] += int(row["outcome"] == "accept")
    forecasts = calibration(x for r in rows for x in r.get("cases", []))
    slowdowns = sum(
        counts_by_result.get("slower", 0)
        for counts_by_result in forecasts["matrix"].values()
    )
    return dict(
        prediction_calibration=forecasts,
        slowdown_miss_rate=ratio(forecasts["missed_slowdowns"], slowdowns),
        regression_rate=ratio(
            sum(bool(r["regressions"]) for r in rows),
            sum(bool(r["cases"]) for r in rows),
        ),
        planning_hint_exposure=exposure,
        critic_tokens=sum(r.get("critic_tokens", 0) for r in planned),
        critic_advice_rounds=sum(bool(r.get("critic_used")) for r in planned),
        critic_measured=critic_measured,
        critic_accepted=critic_accepted,
        mechanism_combinations=[combinations[k] for k in sorted(combinations)],
        operators=len(results),
        rounds=len(planned),
        attempts=len(rows),
        outcomes=dict(counts),
        speedup=statistics.geometric_mean(v["speedup"] for v in results.values()),
        tokens=sum(v["tokens"] for v in results.values()),
        operator_seconds=sum(v["seconds"] for v in results.values()),
        tokens_per_round=ratio(
            sum(v["tokens"] for v in results.values()), len(planned)
        ),
        measured_round_rate=ratio(sum(bool(r["cases"]) for r in rows), len(planned)),
        operators_improved=sum(v["speedup"] > 1 for v in results.values()),
        first_compile_rate=ratio(
            sum(r["outcome"] != "build_failed" for r in built), len(built)
        ),
        precision_rate=ratio(
            sum(bool(r["cases"]) for r in rows),
            sum(
                r["outcome"]
                not in (
                    "build_failed",
                    "no_strategy",
                    "planning_invalid",
                    "implementation_invalid",
                )
                for r in rows
            ),
        ),
        measured_candidates=sum(bool(r["cases"]) for r in rows),
        branch_trials=sum("continued_from" in r and bool(r["cases"]) for r in rows),
        branch_accepts=sum(
            "continued_from" in r and r["outcome"] == "accept" for r in rows
        ),
        critic_calls=sum("critic_parent" in r and not r["repair"] for r in rows),
        retested=sum(bool(r.get("review", {}).get("retested")) for r in rows),
        unconfirmed=sum(bool(r.get("review", {}).get("unconfirmed")) for r in rows),
        empty_rate=ratio(counts["no_strategy"], len(planned)),
        acceptance_per_measurement=ratio(
            counts["accept"], sum(bool(r["cases"]) for r in rows)
        ),
        improvement_rate=ratio(counts["accept"], len(planned)),
        prediction_accuracy=ratio(
            sum(r["prediction_hits"] for r in rows), sum(len(r["cases"]) for r in rows)
        ),
        tokens_per_accepted=ratio(
            sum(v["tokens"] for v in results.values()), counts["accept"]
        ),
        seconds_per_accepted=ratio(
            sum(v["seconds"] for v in results.values()), counts["accept"]
        ),
        regressions=sum(bool(r["regressions"]) for r in rows),
        repeated_errors=len(failures) - len(set(failures)),
    )


def retrospective(results, previous, reference=None):
    """Evaluate an entire production generation, with no counterfactual runs."""
    if not results or previous and results.keys() != previous["operators"].keys():
        raise ValueError("operator set changed")
    operators = {}
    for name, result in results.items():
        start, best = result["baseline"], result["best"]
        if not all(math.isfinite(t) and t > 0 for t in (start, best)):
            raise ValueError("invalid generation latency")
        initial = start
        if previous:
            old = previous["operators"][name]
            if old["best"] != start:
                raise ValueError("generation did not inherit previous winner")
            initial = old["initial"]
        operators[name] = dict(
            initial=initial,
            baseline=start,
            best=best,
            speedup=start / best,
            cumulative_speedup=initial / best,
        )
    current = metrics(results)
    cumulative = statistics.geometric_mean(
        v["cumulative_speedup"] for v in operators.values()
    )
    shared = archived_rates(
        dict(
            metrics=current,
            reflections=[r for result in results.values() for r in result["rows"]],
        )
    )
    current.update({key: rate["value"] for key, rate in shared.items()})
    thresholds, checks, deltas = {}, {}, {}
    if previous:
        for key in shared:
            new = current[key]
            old = previous["metrics"].get(key)
            if new is not None and old is not None:
                deltas[key] = new - old
            target = thresholds[key] = (reference or previous)["metrics"].get(key)
            if target is None and key != "optimization_success_rate":
                continue
            checks[key] = new is not None and target is not None and new >= target
    return dict(
        mode="inherited_kernels",
        changes_from_previous=deltas,
        operators=operators,
        metrics=current,
        cumulative_speedup=cumulative,
        thresholds=thresholds,
        failed_checks=[k for k, v in checks.items() if not v],
        checks=checks,
        previous_speedup=previous["metrics"]["speedup"] if previous else None,
        accept=all(checks.values()) if previous else None,
    )
