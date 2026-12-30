"""Compare complete Agent generations using audited operator results."""

import math
import statistics
from collections import Counter

from .learning import calibration
from .scorecard import archived_rates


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
