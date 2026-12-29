"""Paired five-case evidence for planning. Never change device or acceptance rules."""

from collections import Counter, defaultdict
from statistics import geometric_mean, median

from open_science.ascendc.contract import cases as public_cases
from open_science.ascendc.contract import digest, entry

GUIDE = """对照 generation.strategy_evidence 中相同瓶颈和整组机制的收益与反例。
它们是历史观测，机制和代价是当时的假设。先用当前源码核实适用条件，不能照搬参数或用接受率替代推导。
出现相反结果时，在 reason 说明哪项负载、搬运、容量或尾块差异可能改变结论。无证据时保留不确定性。
boundary 优先列出超限规格，否则列出相对父版退化最大的规格。delta_pct 为相对父版的时延变化，负值更快，超限也可能来自 V0。
对照 generation.calibration 中漏判的变慢和超限，逐例比较新增代价。tie 表示预计时延持平，不代表未知。
在风险和反证中指出最可能退化的规格及原因。不得为了匹配历史比例填报方向。"""


def calibration(cases):
    matrix = defaultdict(Counter)
    missed = limits = missed_limits = 0
    for case in cases:
        predicted = case.get("predicted")
        if predicted not in ("faster", "slower", "tie"):
            continue
        actual = case["actual"]
        matrix[predicted][actual] += 1
        missed += int(actual == "slower" and predicted != "slower")
        limits += int(case["regression"])
        missed_limits += int(case["regression"] and predicted != "slower")
    return dict(
        matrix=dict(matrix),
        missed_slowdowns=missed,
        limit_cases=limits,
        limits_without_slowdown_prediction=missed_limits,
    )


def measured_fact(row):
    cases = row.get("cases", [])
    if (
        len(cases) != 5
        or len({x["case"] for x in cases}) != 5
        or row["outcome"] not in ("accept", "no_improvement")
        or row.get("review", {}).get("unconfirmed")
        or not row.get("optimization")
    ):
        return None
    opt = row["optimization"]
    return dict(
        supporting=sorted(opt["supporting"]),
        mechanism=opt["mechanism"][:140],
        tradeoff=opt["tradeoff"][:140],
        ratio=geometric_mean(x["elapsed_us"] / x["parent_us"] for x in cases),
        cases=[
            {k: x[k] for k in ("case", "predicted", "actual", "regression")}
            for x in cases
        ],
    )


def summarize(observations):
    """Regroup existing immutable facts, counting a given attempt only once."""
    groups = defaultdict(dict)
    seen = set()
    for observation in observations:
        for uid, fact in observation["facts"].items():
            if "ratio" not in fact:
                continue
            if uid in seen:
                raise ValueError("duplicate strategy evidence")
            seen.add(uid)
            key = (fact["bottleneck"], fact["primary"], tuple(fact["supporting"]))
            groups[key][uid] = fact

    specs = {}

    def boundary(fact):
        # Prefer a violating shape, including a V0-only violation.
        operator = fact["operator"]
        if operator not in specs:
            specs[operator] = {x["case_id"]: x for x in public_cases(entry(operator))}
        case, delta = max(
            zip(fact["cases"], fact["delta_pct"], strict=True),
            key=lambda pair: (pair[0]["regression"], pair[1]),
        )
        spec = specs[operator][case["case"]]
        return dict(
            **case,
            delta_pct=delta,
            input_shape=spec["input_shape"],
            dtype=spec["dtype"],
        )

    profiles = []
    all_cases = []
    for (category, primary, supporting), facts in sorted(groups.items()):
        cases = [case for f in facts.values() for case in f["cases"]]
        all_cases.extend(cases)
        operators = sorted({f["operator"] for f in facts.values()})
        if len(operators) < 2:
            continue
        outcomes = Counter(f["outcome"] for f in facts.values())
        examples = []
        for outcome in ("accept", "regression_limit", "no_improvement"):
            subset = [uid for uid, f in facts.items() if f["outcome"] == outcome]
            if not subset:
                continue
            # A typical trial is more informative than a single extreme speedup.
            center = median(facts[k]["ratio"] for k in subset)
            uid = min(subset, key=lambda k: (abs(facts[k]["ratio"] - center), k))
            f = facts[uid]
            examples.append(
                dict(
                    id=uid,
                    operator=f["operator"],
                    pattern=f["pattern"],
                    outcome=outcome,
                    mechanism=f["mechanism"],
                    tradeoff=f["tradeoff"],
                    delta_pct=f["delta_pct"],
                    boundary=boundary(f),
                )
            )
        profiles.append(
            dict(
                key=digest(["strategy", sorted(facts)]),
                primary=primary,
                supporting=list(supporting),
                bottleneck=category,
                families=sorted({f["family"] for f in facts.values()}),
                operators=operators,
                support=len(operators),
                measured=len(facts),
                outcomes=dict(outcomes),
                examples=examples,
                median_delta_pct=round(
                    100 * (median(f["ratio"] for f in facts.values()) - 1), 2
                ),
                faster_but_over_limit=sum(
                    f["ratio"] < 1 and f["outcome"] == "regression_limit"
                    for f in facts.values()
                ),
                calibration=calibration(cases),
            )
        )
    return dict(
        measured=len(all_cases) // 5,
        calibration=calibration(all_cases),
        profiles=profiles,
    )


def retrieve(report, family, routes, limit=3):
    categories = {r["category"] for r in routes}
    options = {k for r in routes for k in r.get("options", [])}
    rows = [
        r
        for r in report["profiles"]
        if (r["bottleneck"] in categories if categories else family in r["families"])
    ]
    rows.sort(
        key=lambda r: (
            family not in r["families"],
            r["primary"] not in options,
            len(r["outcomes"]) == 1,
            -r["support"],
            r["key"],
        )
    )
    picked = []
    for r in rows:
        if r["primary"] in {item["primary"] for item in picked}:
            continue
        picked.append(
            {k: v for k, v in r.items() if k not in ("operators", "families")}
        )
        if len(picked) == limit:
            break
    return dict(strategy_evidence=picked, calibration=report["calibration"])
