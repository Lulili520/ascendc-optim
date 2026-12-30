"""Rank questions from comparable measurements. Never select an implementation by score."""

from collections import Counter, defaultdict
from statistics import geometric_mean

from open_science.ascendc.contract import digest

LENSES = (
    "核间负载与最慢核尾差",
    "连续段、对齐与写回事务",
    "数学主体、转换与跨 tile 状态",
    "驻留、预取与流水依赖",
)
RULES = {
    "tensor_index": "对照本机 SDK 核验 LocalTensor 元素读写接口、对象 const 限定和索引类型，不假定支持内置数组语法。",
    "lambda_call": "对照声明和调用点核对 lambda 的参数数量、引用限定、捕获和地址空间。",
    "record_format": "检查 summary 的长度、目标符号与实际变更，并执行实施记录校验。",
    "pipeline_proof": "分别证明当前阻断、目标新增重叠以及每个槽的生产、消费和释放次序。",
}


def signature(text):
    s = text.lower()
    if "localtensor" in s and "operator[]" in s:
        return "tensor_index"
    if "lambda" in s and "no matching function" in s:
        return "lambda_call"
    if "summary" in s or "attempt 摘要" in s:
        return "record_format"
    if "pipeline" in s and ("重叠" in s or "双槽" in s):
        return "pipeline_proof"
    return None


def prevention(rows):
    counts = Counter(signature(r.get("diagnostic", "")) for r in rows)
    return [
        dict(signature=k, count=n, check=RULES[k]) for k, n in counts.most_common() if k
    ]


def deferred(rows):
    """A changed parent needs a new audit even when the mechanism was deferred."""
    tried = {r.get("mechanism") for r in rows}
    candidates = {}
    for r in reversed(rows):
        for option in r.get("alternatives", []):
            name = option["mechanism"]
            if name not in tried:
                candidates.setdefault(
                    name,
                    dict(
                        attempt=r["attempt"],
                        mechanism=name[:180],
                        tradeoff=option["tradeoff"][:180],
                    ),
                )
    return list(candidates.values())[:3]


def direction(rows, stagnant):
    if not rows:
        return "核对最慢用例的源码路径和工作量，先确认可消除的开销"
    last = rows[-1]
    if last["outcome"] in (
        "build_failed",
        "precision_failed",
        "implementation_invalid",
        "planning_invalid",
    ):
        return "先核对失败证据、接口与形状边界，再决定是否保留该方向"
    if last.get("review", {}).get("unconfirmed"):
        return "首测收益未复现，优先寻找影响更大的机制"
    if len(last.get("mismatches", [])) >= 3:
        return "多数用例预测偏离，先用反例重审瓶颈假设"
    if stagnant >= 2:
        if all(r["outcome"] == "no_strategy" for r in rows[-2:]):
            return "复查阻塞条件和相似算子的算法路线，仍无证据可放弃"
        return "复核尚未尝试的备选，优先更换主机制"
    return "从新父版重新定位剩余开销" if not stagnant else "核实新增代价与退化用例"


def focus(context, rows):
    best = context["current_best"]
    stagnant = 0
    for row in reversed(rows):
        if row["outcome"] == "accept":
            break
        if not row.get("repair"):
            stagnant += 1
    regressions = Counter(i for r in rows for i in r.get("regressions", []))
    surprises = Counter(i for r in rows for i in r.get("mismatches", []))
    scores = defaultdict(list)
    for r in rows:
        if r.get("cases") and r["kinds"] and not r.get("review", {}).get("unconfirmed"):
            opt = r.get("optimization", {})
            scores[
                (
                    opt.get("primary"),
                    opt.get("bottleneck", {}).get("category"),
                    tuple(sorted(r["kinds"])),
                )
            ].append(r)
    ranked = []
    for (primary, category, kinds), group in scores.items():
        ratios = [geometric_mean(c["speedup"] for c in r["cases"]) for r in group]
        ranked.append(
            dict(
                **(dict(primary=primary, bottleneck=category) if primary else {}),
                kinds=list(kinds),
                trials=len(group),
                acceptance_rate=round(
                    sum(r["outcome"] == "accept" for r in group) / len(group), 4
                ),
                accepted=sum(r["outcome"] == "accept" for r in group),
                regressions=sum(bool(r["regressions"]) for r in group),
                paired_speedup=round(geometric_mean(ratios), 5),
            )
        )
    ranked.sort(
        key=lambda r: (
            -r["accepted"] / r["trials"],
            r["regressions"] / r["trials"],
            -r["paired_speedup"],
        )
    )
    points = best.get("panel") or [dict(best, case=context["local_case"])]
    cases = [
        dict(
            case=p["case"],
            regressions=regressions[p["case"]],
            mismatches=surprises[p["case"]],
            elapsed_us=p["elapsed_us"],
        )
        for p in points
    ]
    cases.sort(key=lambda r: (-r["regressions"], -r["mismatches"], -r["elapsed_us"]))
    return dict(
        rounds_since_accept=stagnant,
        next_step=direction(rows, stagnant),
        priority_cases=cases,
        measured_combinations=ranked,
        deferred=deferred(rows),
        review=LENSES[(stagnant - 1) % len(LENSES)]
        if stagnant
        else "先按实测热点和可消除工作量排序",
        compare_alternatives=stagnant >= 2,
        previous_checks=[r["next_check"] for r in rows[-2:] if r.get("next_check")],
    )


def prior_notes(memory, parent):
    notes = {}
    for r in sorted(reversed(memory), key=lambda x: x["parent"] != parent):
        notes.setdefault(
            (r["outcome"], r["confirmed"]),
            dict(
                same_parent=r["parent"] == parent,
                **{
                    k: r[k]
                    for k in (
                        "id",
                        "outcome",
                        "confirmed",
                        "mechanism",
                        "error",
                        "delta_pct",
                        "next_check",
                    )
                },
            ),
        )
    return list(notes.values())[:6]


def design_key(plan):
    structural = plan["planning"]
    return digest(
        [
            plan["source"],
            sorted(plan["strategy"]["strategy"].get("changes", [])),
            {
                k: structural.get(k)
                for k in (
                    "engine",
                    "task_mapping",
                    "parameters",
                    "work",
                    "buffers",
                    "transfers",
                    "compute",
                )
            },
        ]
    )


def compact(payload):
    """Bound the model input after ranking with all attempts. Keep audit files intact."""
    rows = payload["reflections"]
    payload["reflections"] = [
        {
            k: v
            for k, v in row.items()
            if k
            in {
                "attempt",
                "repair",
                "outcome",
                "kinds",
                "mechanism",
                "continued_from",
                "optimization",
                "mismatches",
                "regressions",
                "diagnostic",
                "review",
                "next_check",
                "error_signature",
                "selection",
            }
        }
        for row in rows[-6:]
    ]
    ctx = payload.get("performance_context")
    if not ctx:
        return
    # Full evidence remains available in performance_context.json.
    history = []
    for row in ctx["history"]:
        item = dict(row)
        item.pop("work", None)
        if "cases" in row:
            item["cases"] = [
                {
                    k: v
                    for k, v in c.items()
                    if k
                    in {
                        "case",
                        "elapsed_us",
                        "parent_us",
                        "delta_pct",
                        "range_pct",
                        "overlapping_samples",
                        "regression",
                        "speedup",
                    }
                    or (k == "pipeline" and v.get("status") != "not_collected")
                }
                for c in row["cases"]
            ]
        history.append(item)
    payload["performance_context"] = dict(ctx, history=history)
    payload["performance_context"].pop("initial_case", None)

    if "bottleneck" in payload and "panel" in ctx["current_best"]:
        # Public shapes, current statistics and original CSV evidence each have one home.
        lean = payload["performance_context"]
        lean.pop("representative_baseline", None)
        lean["current_best"] = dict(
            ctx["current_best"],
            panel=[
                {
                    k: v
                    for k, v in point.items()
                    if k
                    in {
                        "case",
                        "physical_npu",
                        "elapsed_us",
                        "range_pct",
                        "kernels",
                        "initial_us",
                    }
                    or (k == "pipeline" and v.get("status") == "observed")
                }
                for point in ctx["current_best"]["panel"]
            ],
        )


def compiler_key(text):
    """Normalize a diagnostic to an SDK identifier without retaining raw log text."""
    import re

    known = signature(text)
    if known in ("tensor_index", "lambda_call"):
        return known
    match = re.search(
        r"(?:no matching (?:member )?function for call to|no member named|"
        r"call to (?:member function )?|use of undeclared identifier)\s*['`\"]"
        r"(?:[A-Za-z_]\w*::)*([A-Za-z_]\w{0,63})['`\"]",
        text,
        re.ASCII | re.IGNORECASE,
    )
    return "api:" + match[1] if match else None
