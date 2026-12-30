"""Compile confirmed experience into bounded guidance for the next frozen Agent."""

from collections import defaultdict

from open_science.cannbot.search import compiler_key
from open_science.core.files import read

from . import methods


def ledger(root):
    path = root / "memory/agent_update.json"
    return read(path) if path.is_file() else {}


def update(parent, observed, rows, lessons, observations):
    """Carry facts through a rollback but inherit executable advice only from parent."""
    old = {x["id"]: x for x in read(parent / "knowledge/lessons.json")}
    current = {x["id"]: x for x in lessons}
    previous = ledger(parent)
    history = ledger(observed)
    review = methods.review(read(observed / "knowledge/lessons.json"), rows)
    valid = {
        r["id"]
        for r in rows
        if r.get("failure_type") != "agent_config"
        and not r.get("review", {}).get("unconfirmed")
        and r["outcome"] in ("accept", "no_improvement")
        and len({x["case"] for x in r.get("cases", []) if x.get("case") is not None})
        == 5
    }
    for item in review.values():
        for side in ("accepted", "rejected"):
            item[side] = [x for x in item[side] if x["id"] in valid]
    records = {}
    for uid, lesson in current.items():
        if not lesson.get("method"):
            continue
        prior = previous.get("methods", {}).get(uid, {})
        last = history.get("methods", {}).get(uid, {})
        record = {}
        for side in ("accepted", "rejected"):
            facts = {}
            for source in (prior, last, review.get(uid, {})):
                facts.update({x["id"]: x["operator"] for x in source.get(side, [])})
            record[side] = [dict(id=k, operator=v) for k, v in sorted(facts.items())]
        # Only explicit citations with the same full mechanism count. A display
        # or a different implementation alone cannot contradict the advice.
        rejected = {r["operator"] for r in record["rejected"]}
        accepted = {r["operator"] for r in record["accepted"]}
        disputed = (
            prior.get("status") == "disputed"
            or last.get("status") == "disputed"
            or (len(rejected) >= 2 and not accepted)
        )
        record["status"] = "disputed" if disputed else "active"
        records[uid] = record
    replacements = {
        x["replaces"]: x["id"]
        for x in lessons
        if x.get("replaces") in old and x["id"] not in old
    }
    before = {x["key"]: x["status"] for x in read(parent / "memory/observations.json")}
    changes = defaultdict(list)
    for item in observations:
        if before.get(item["key"]) != item["status"]:
            changes[item["status"]].append(item["key"])
    return dict(
        added=sorted(current.keys() - old.keys()),
        superseded=replacements,
        evicted=sorted(old.keys() - current.keys() - replacements.keys()),
        methods=records,
        observations=dict(changes),
    )


def disputed(root):
    return {
        uid
        for uid, info in ledger(root).get("methods", {}).items()
        if info["status"] == "disputed"
    }


STAGE_OUTCOMES = {
    "planning": (
        "no_improvement",
        "regression_limit",
        "no_strategy",
        "planning_invalid",
        "accept",
    ),
    "implementation": ("build_failed", "precision_failed", "implementation_invalid"),
    "compile_fix": ("build_failed",),
}

PROMPTS = {
    "planning": "对照 generation 中的适用条件和反例，核对当前代码的代价与最差形状。历史收益不能替代本轮证据。",
    "implementation": "先按 generation 中与冻结改动有关的检查项核对 API、边界和同步，再修改目标代码。",
    "compile_fix": "优先匹配 generation 中与本次首条编译错误一致的检查项。依据当前 SDK 声明定位实参差异，仅修复本次错误。",
}


def guidance(stage, focus, observations, checks):
    """Render trusted templates only. Never interpolate model prose or raw logs."""
    rows = [
        r
        for r in observations
        if r["status"] == "active"
        and set(r["outcomes"]).intersection(STAGE_OUTCOMES[stage])
    ]
    rows.sort(key=lambda r: (-r["support"], r["key"]))
    items = [checks[k] for k in focus]
    for r in rows:
        if r["check"] not in items:
            items.append(r["check"])
    return items[:4]


def recurring(rows):
    """Group independent incidents before the bounded synthesis sample is drawn."""
    groups = defaultdict(dict)
    allowed = set().union(*STAGE_OUTCOMES.values()) - {"accept"}
    for row in rows:
        if row.get("failure_type") == "agent_config" or row.get("review", {}).get(
            "unconfirmed"
        ):
            continue
        outcome = "regression_limit" if row.get("regressions") else row["outcome"]
        if outcome not in allowed:
            continue
        failure = (
            compiler_key(row.get("diagnostic") or "")
            if outcome == "build_failed"
            else None
        )
        key = (outcome, failure or row.get("error_signature") or "", row["family"])
        groups[key].setdefault(row["operator"], row["id"])
    return [
        dict(
            outcome=key[0],
            signature=key[1],
            family=key[2],
            evidence=sorted(group.values()),
        )
        for key, group in sorted(
            groups.items(), key=lambda pair: (not pair[0][1], -len(pair[1]), pair[0])
        )
        if len(group) >= 2
    ][:16]
