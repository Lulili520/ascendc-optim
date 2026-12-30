"""Derive scoped retrieval and review steps from independent observations."""

import re
from collections import Counter, defaultdict

from open_science.cannbot.search import compiler_key
from open_science.core.files import read
from open_science.knowledge.catalog import Catalog

from .adaptation import STAGE_OUTCOMES

# Actions are reviewed code. Neither logs nor generated lessons become instructions.
STEPS = {
    "planning_invalid": ("taxonomy", "先从源码逐项核对工作量和证据字段，再冻结候选。"),
    "no_strategy": (
        "bottleneck",
        "先区分缺失证据与已排除方向，补查一条仍未解决的约束。",
    ),
    "no_improvement": (
        "cost-model",
        "先找上次未减少的整次执行开销，再比较不同主机制的净收益。",
    ),
    "regression_limit": ("tiling", "先核算最差形状的尾块与重复搬运，再判断整体收益。"),
    "precision_failed": (
        "numerics",
        "先核对失败边界的有效范围、累加类型与特殊值，再检查同步。",
    ),
    "build_failed": (
        "sdk-check",
        "逐项比对当前 SDK 声明和调用点，核对重载、参数类型与地址空间。",
    ),
    "implementation_invalid": (
        "abi",
        "先把冻结目标映射到源码符号，再核对实际改动和实施记录。",
    ),
}


def symbol(failure):
    if failure == "tensor_index":
        return "LocalTensor"
    if failure and re.fullmatch(r"api:[A-Za-z_]\w{0,63}", failure, re.ASCII):
        return failure[4:]


def modules(catalog, outcome, api):
    names = [STEPS[outcome][0]]
    if api:
        for name, path in catalog.modules.items():
            if (
                path.startswith("api/")
                and name not in names
                and re.search(rf"\b{re.escape(api)}\b", catalog._text(path))
            ):
                names.insert(0, name)
    return names[:3]


def diagnose(root, rows):
    """Report what was supplied. Absence of a citation does not prove misuse."""
    catalog = Catalog(root / "knowledge")
    groups = defaultdict(list)
    for row in rows:
        if row.get("failure_type") == "agent_config" or row.get("review", {}).get(
            "unconfirmed"
        ):
            continue
        outcome = "regression_limit" if row.get("regressions") else row["outcome"]
        if outcome not in STEPS:
            continue
        stage = (
            "planning"
            if outcome in STAGE_OUTCOMES["planning"]
            else "compile_fix"
            if row.get("repair")
            else "implementation"
        )
        failure = (
            compiler_key(row.get("diagnostic") or "")
            if outcome == "build_failed"
            else None
        )
        groups[stage, row["family"], outcome, failure or ""].append(row)
    gaps = []
    for (stage, family, outcome, failure), group in sorted(groups.items()):
        if len({r["operator"] for r in group}) < 2:
            continue
        api = symbol(failure)
        names = modules(catalog, outcome, api)
        counts = Counter()
        for r in group:
            trace = r.get("agent_inputs", {}).get(stage)
            if not trace:
                reason = "unknown"
            elif failure and failure in trace["signatures"]:
                reason = "repeated_after_hint"
            elif api and names == ["sdk-check"]:
                reason = (
                    "sdk_match_supplied"
                    if api in trace.get("sdk_matches", [])
                    else "no_specific_reference"
                )
            elif names[0] not in trace["modules"]:
                reason = "reference_not_supplied"
            else:
                reason = "reference_supplied"
            counts[reason] += 1
        gaps.append(
            dict(
                stage=stage,
                family=family,
                outcome=outcome,
                signature=failure,
                modules=names,
                signals=dict(counts),
                evidence=sorted(r["id"] for r in group),
            )
        )
    return gaps


def compile_routes(root, observations, gaps, lessons):
    """Refresh from frozen sources and active facts. Omit any disputed group."""
    catalog = Catalog(root / "knowledge")
    routes = []
    for row in observations:
        if row["status"] != "active":
            continue
        outcome = next(iter(row["outcomes"]))
        if outcome not in STEPS:
            continue
        api = symbol(row["failure"])
        names = modules(catalog, outcome, api)
        stages = [s for s, kinds in STAGE_OUTCOMES.items() if outcome in kinds]
        priority = any(
            g["family"] == row["family"]
            and g["outcome"] == outcome
            and g["signature"] == (row["failure"] or "")
            and (
                {"reference_not_supplied", "repeated_after_hint"} & g["signals"].keys()
            )
            for g in gaps
        )
        linked = [
            x["id"]
            for x in lessons
            if x["stage"] in stages
            and not x.get("method")
            and (x["scope"] == "all" or row["family"] in x["families"])
            and len(
                {
                    row["facts"][k]["operator"]
                    for k in x["evidence"]
                    if k in row["facts"]
                }
            )
            >= 2
        ]
        routes.append(
            dict(
                key=row["key"],
                family=row["family"],
                stages=stages,
                outcome=outcome,
                signature=row["failure"],
                api=api,
                priority=priority,
                lessons=linked,
                support=row["support"],
                modules=names,
                check=row["check"],
                step=STEPS[outcome][1],
                bottleneck=row.get("bottleneck"),
                primary=row.get("primary"),
            )
        )
    return sorted(routes, key=lambda x: (not x["priority"], -x["support"], x["key"]))


def retrieve(root, stage, family, categories, query, exact):
    file = root / "knowledge/learned.json"
    if not file.exists():
        return []
    matches = []
    for rule in read(file):
        if stage not in rule["stages"]:
            continue
        same = exact and exact == rule["signature"]
        if exact and not same:
            continue
        if not same and family != rule["family"]:
            continue
        if (
            stage == "planning"
            and categories
            and rule["bottleneck"]
            and rule["bottleneck"] not in categories
        ):
            continue
        token = rule["api"] or rule["primary"]
        match = bool(token and re.search(rf"\b{re.escape(token)}\b", query))
        matches.append(
            (
                not same,
                not match,
                not rule["priority"],
                -rule["support"],
                rule["key"],
                rule,
            )
        )
    selected = []
    for *_, rule in sorted(matches):
        if any(
            (x["signature"], x["outcome"], x["primary"])
            == (rule["signature"], rule["outcome"], rule["primary"])
            for x in selected
        ):
            continue
        selected.append(dict(rule, lessons=rule["lessons"][:4]))
        if len(selected) == 3:
            break
    return selected


def workflow(stage, focus, routes):
    steps = [STEPS[k][1] for k in focus if k in STEPS]
    for r in routes:
        if stage in r["stages"] and r["step"] not in steps:
            steps.append(r["step"])
    return steps[:2]


def repaired_examples(rows):
    """Pair a compile failure and the next measured repair of the same plan."""
    previous = {}
    pairs = {}
    for r in rows:
        op = r["operator"]
        before = previous.get(op)
        previous[op] = r
        if not (
            before
            and before["outcome"] == "build_failed"
            and r.get("repair")
            and r.get("experiment_digest")
            and before.get("experiment_digest") == r["experiment_digest"]
            and r["repair"] == before.get("repair", 0) + 1
            and r.get("attempt") == before.get("attempt", -2) + 1
            and r.get("repair_summary")
            and r["outcome"] in ("accept", "no_improvement")
            and not r.get("review", {}).get("unconfirmed")
            and len({x["case"] for x in r["cases"] if "case" in x}) == 5
            and all(x.get("failure_type") != "agent_config" for x in (before, r))
        ):
            continue
        pairs[before["id"]] = dict(
            id=r["id"], summary=r["repair_summary"], outcome=r["outcome"]
        )
    return pairs
