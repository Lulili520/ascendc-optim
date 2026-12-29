"""Shared generation rates for Agent RSI and Model RSI."""

from collections import Counter, defaultdict
from statistics import mean

DIRECTIONS = ("faster", "tie", "slower")


def fraction(n, total):
    return dict(n=n, total=total, value=n / total if total else None)


def binary(pairs):
    counts = Counter(pairs)
    tp, fp, fn, tn = (
        counts[k] for k in ((True, True), (False, True), (True, False), (False, False))
    )
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=fraction(tp, tp + fp),
        recall=fraction(tp, tp + fn),
        f1=fraction(2 * tp, 2 * tp + fp + fn)["value"],
    )


def directions(pairs):
    """Rows are actual classes, columns predictions. Average classes with true support."""
    counts = Counter(pairs)
    if any(a not in DIRECTIONS or p not in DIRECTIONS for a, p in counts):
        raise ValueError("invalid direction")
    matrix = {a: {p: counts[a, p] for p in DIRECTIONS} for a in DIRECTIONS}
    f1 = {}
    for label in DIRECTIONS:
        support = sum(matrix[label].values())
        predicted = sum(r[label] for r in matrix.values())
        if support:
            f1[label] = 2 * counts[label, label] / (support + predicted)
    return dict(
        matrix=matrix,
        accuracy=fraction(sum(counts[k, k] for k in DIRECTIONS), counts.total()),
        class_f1=f1,
        macro_f1=mean(f1.values()) if f1 else None,
        slowdown=binary((a == "slower", p == "slower") for (a, p) in counts.elements()),
    )


def over_limit(case):
    # The forecast is relative to the parent. A V0-only violation is a separate gate.
    return round(case["elapsed_us"] * 100) * 100 > round(case["parent_us"] * 100) * 105


def confirmed(row):
    cases = row.get("cases", [])
    return (
        row.get("failure_type") != "agent_config"
        and row["outcome"] in ("accept", "no_improvement")
        and not row.get("review", {}).get("unconfirmed")
        and len(cases) == 5
        and len({x.get("case") for x in cases}) == 5
        and all(x.get("parent_us", 0) > 0 and x.get("elapsed_us", 0) > 0 for x in cases)
    )


def rounds(rows):
    """A repaired implementation still tests the original planning decision."""
    group = []
    for row in rows:
        if not row["repair"]:
            if group:
                yield group
            group = []
        elif not group or row["repair"] != len(group):
            raise ValueError("orphaned repair")
        group.append(row)
    if group:
        yield group


def eligible(groups):
    return [
        g for g in groups if all(r.get("failure_type") != "agent_config" for r in g)
    ]


def rates(groups, tokens):
    """Count first builds and final outcomes once per planning round."""
    builds = precision = failed = inaccurate = wins = 0
    for group in groups:
        first, last = group[0]["outcome"], group[-1]["outcome"]
        builds += first in (
            "build_failed",
            "precision_failed",
            "accept",
            "no_improvement",
        )
        failed += first == "build_failed"
        precision += last in ("precision_failed", "accept", "no_improvement")
        inaccurate += last == "precision_failed"
        wins += last == "accept"
    efficiency = fraction(wins, tokens)
    if efficiency["value"] is not None:
        efficiency["value"] *= 1_000_000
    efficiency["unit"] = "accepted_per_million_tokens"
    return dict(
        compile_success_rate=fraction(builds - failed, builds),
        precision_success_rate=fraction(precision - inaccurate, precision),
        optimization_success_rate=fraction(wins, len(groups)),
        token_efficiency=efficiency,
    )


def archived_rates(analysis):
    rows = analysis["reflections"]
    by_operator = defaultdict(list)
    for row in rows:
        by_operator[row["operator"]].append(row)
    return rates(
        eligible(g for history in by_operator.values() for g in rounds(history)),
        analysis.get("metrics", {}).get("tokens"),
    )


def report(results, stats, models):
    groups = [g for result in results.values() for g in rounds(result["rows"])]
    valid = eligible(groups)
    shared = rates(valid, stats["tokens"])
    risks = defaultdict(list)
    for group in valid:
        origin, row = group[0], group[-1]
        if not confirmed(row):
            continue
        key = (
            row.get("family", "unknown"),
            origin.get("optimization", {}).get("primary", "unknown"),
        )
        for x in row["cases"]:
            if over_limit(x) and x.get("predicted") in ("tie", "faster"):
                risks[key].append(
                    dict(
                        operator=row["operator"],
                        case=x["case"],
                        attempt=row["attempt"],
                        id=row["id"],
                        retrieved=origin.get("retrieved", []),
                    )
                )
    return dict(
        schema=3,
        stage_models=models,
        excluded_config_rounds=len(groups) - len(valid),
        agent_rsi=shared,
        model_rsi=shared,
        review_queue=[
            dict(
                family=k[0],
                mechanism=k[1],
                missed_cases=len(v),
                operators=len({x["operator"] for x in v}),
                evidence=v,
            )
            for k, v in sorted(risks.items(), key=lambda pair: (-len(pair[1]), pair[0]))
        ],
    )
