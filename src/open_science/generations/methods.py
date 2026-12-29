"""Ground transferable planning methods in complete, independently measured trials."""

from open_science.core.files import read

FIELDS = ("title", "action", "benefit", "risk", "fallback")
SCHEMA = {
    "anyOf": [
        {"type": "null"},
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {k: {"type": "string"} for k in FIELDS},
            "required": list(FIELDS),
        },
    ]
}

INSTRUCTIONS = """规划阶段优先归纳可迁移的策略方法。method 填写 title 方法名、action 改动、benefit 节省的工作、risk 退化条件、fallback 失败后方向。
condition 写源码信号和适用边界，check 写可验证的成本比较与反证。每个字段为不超过 240 字的单行文本。
同一方法必须有至少两个不同算子的 accept，及至少一个 no_improvement（可为 regression_limit）。
所有引用须具有相同的瓶颈类别、主机制和辅助机制集合。检查改动实际内容是否相似，反例仅用于限制迁移，不能推断因果。
优先用 method_groups 中的编号组合。仅有风险线索时可写规划复核问题，method 为 null。其他阶段 method 必须为 null。
method_review 记录展示、主动引用及同组合下的实测编号，不能单独证明有效。旧方法只在新证据支持同一机制组合的修订时用 replaces 替换。"""

GUIDE = """generation.lessons 中的 method 是待验证的规划经验。结合当前源码检查 condition 和 check，比较 action 与 risk。
在 reason 中说明匹配或排除的具体依据，逐例验证 benefit。若最近同方向已退化，先检查反例并比较 fallback，缺少新证据不得照搬。
若主假设采用了该方法，在 reason 原样附上该条 citation，仅作比较时不要附上。案例只代表所列整项改动。仅对选中的主假设展开设计，仍须完成全路径审计。"""


def signature(example):
    opt = example["optimization"]
    return (
        opt["bottleneck"]["category"],
        opt["primary"],
        tuple(sorted(opt["supporting"])),
    )


def method_groups(sample):
    groups = {}
    for ex in sample:
        if (
            ex.get("optimization")
            and len(ex["delta"]) == 5
            and ex["stratum"] in ("accept", "regression_limit", "no_improvement")
        ):
            groups.setdefault(signature(ex), []).append(ex)
    return [
        [ex["id"] for ex in group]
        for group in groups.values()
        if len({ex["operator"] for ex in group if ex["outcome"] == "accept"}) >= 2
        and any(ex["outcome"] == "no_improvement" for ex in group)
    ]


def ground(item, evidence):
    method = item.get("method")
    if method is None:
        return {}
    if (
        item["stage"] != "planning"
        or not isinstance(method, dict)
        or set(method) != set(FIELDS)
        or any(
            not isinstance(t, str)
            or not 0 < len(t.strip()) <= 240
            or len(t.splitlines()) != 1
            for t in method.values()
        )
        or not all(e.get("optimization") for e in evidence)
        or len({signature(e) for e in evidence}) != 1
    ):
        raise ValueError("incorrect planning method or mixed mechanisms")
    successes = {e["operator"] for e in evidence if e["outcome"] == "accept"}
    if len(successes) < 2 or not any(
        e["outcome"] == "no_improvement" for e in evidence
    ):
        raise ValueError("method requires independent successes and a counterexample")
    category, primary, supporting = signature(evidence[0])
    return dict(
        bottleneck=category,
        primary=primary,
        supporting=list(supporting),
        successful_operators=sorted(successes),
        patterns=sorted({e["pattern"] for e in evidence if e.get("pattern")}),
        trials=[
            dict(
                id=e["id"],
                operator=e["operator"],
                outcome=e["stratum"],
                change=e["optimization"]["mechanism"][:120],
                delta_pct=e["delta"],
            )
            for e in evidence
        ],
    )


def reviewed_methods(path, training, rows):
    """Only apply curated first-generation evidence to that exact verified history."""
    from .evolution import stratum, validate

    doc = read(path)
    if doc["training"] != training:
        return []
    sample = [
        dict(
            r, stratum=stratum(r), delta=[round(x["delta_pct"], 2) for x in r["cases"]]
        )
        for r in rows
        if len(r["cases"]) == 5 and len({x["case"] for x in r["cases"]}) == 5
    ]
    methods = []
    for lesson in doc["lessons"]:
        if not lesson.get("method") or lesson["replaces"]:
            raise ValueError("invalid reviewed method")
        methods.extend(validate(dict(lessons=[lesson]), sample, []))
    return methods


def review(lessons, rows):
    """Distinguish display from planner citation. Neither identifies a causal effect."""
    result = {}
    origins = {}
    for row in rows:
        name = row["operator"]
        if not row.get("repair"):
            origins[name] = row
        origin = origins.get(name, {})
        for lesson in lessons:
            uid = lesson["id"]
            if not lesson.get("method") or uid not in origin.get("retrieved", []):
                continue
            record = result.setdefault(
                uid, dict(shown=0, cited=0, accepted=[], rejected=[])
            )
            record["shown"] += int(not row.get("repair"))
            if ("[method:" + uid[:12] + "]") not in origin.get("selection", ""):
                continue
            record["cited"] += int(not row.get("repair"))
            if (
                not row.get("optimization")
                or len(row["cases"]) != 5
                or row.get("review", {}).get("unconfirmed")
                or signature(row)
                != (
                    lesson["bottleneck"],
                    lesson["primary"],
                    tuple(lesson["supporting"]),
                )
            ):
                continue
            key = "accepted" if row["outcome"] == "accept" else "rejected"
            record[key].append(dict(operator=name, id=row["id"]))
    return result


def select(lessons, family, routes, history, limit):
    """Offer at most two methods. Give a different direction a chance after a loss."""
    categories = {r["category"] for r in routes}
    options = {k for r in routes for k in r.get("options", [])}
    previous = {
        signature(row)
        for row in history[-2:]
        if row.get("optimization") and row.get("outcome") == "no_improvement"
    }
    choices = [
        x
        for x in lessons
        if x.get("method")
        and (x["bottleneck"] in categories if categories else family in x["families"])
    ]

    def priority(x):
        return (
            (x["bottleneck"], x["primary"], tuple(x["supporting"])) in previous,
            family not in x["families"],
            x["primary"] not in options,
        )

    picked = []
    for x in sorted(choices, key=priority):
        if any(r["method"]["title"] == x["method"]["title"] for r in picked):
            continue
        picked.append(dict(x, citation="[method:" + x["id"][:12] + "]"))
        if len(picked) == 2:
            break
    return (picked + [x for x in lessons if not x.get("method")])[:limit]
