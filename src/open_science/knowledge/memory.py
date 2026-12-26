"""Versioned local memory. Only bounded, structured checks cross into planning."""

import fcntl
import re
from collections import Counter, defaultdict

from open_science import PROJECT
from open_science.core.files import read, save
from open_science.core.ids import digest

MODERN = set(read(PROJECT / "knowledge/optimization/taxonomy.json")["mechanisms"]) | {
    "experimental"
}
KINDS = frozenset(MODERN) | frozenset(
    (
        "vectorize",
        "reuse_onchip",
        "batch_transfer",
        "cube",
        "parallelize",
        "resize_tile",
        "pipeline",
    )
)


def checklist(project=PROJECT):
    rules = read(project / "memory/checks.json")
    if not isinstance(rules, dict) or rules.keys() != KINDS:
        raise ValueError("invalid memory check kinds")
    for kind, pair in rules.items():
        if (
            not isinstance(pair, dict)
            or pair.keys() != {"faster", "slower"}
            or not all(
                isinstance(q, str)
                and 0 < len(q.strip()) <= 200
                and len(q.splitlines()) == 1
                for q in pair.values()
            )
        ):
            raise ValueError(f"invalid memory checks: {kind}")
    return rules


def consolidate(facts, retired):
    """Never attribute a combined patch's outcome to an individual change."""
    groups = defaultdict(list)
    for key, fact in sorted(facts.items()):
        group = digest([fact["scope"], fact["kinds"]])
        groups[group].append(key)
    items = []
    for group, keys in sorted(groups.items()):
        first = facts[keys[0]]
        current = [key for key in keys if key not in retired]
        outcomes = {facts[k]["outcome"] for k in current}
        runs = {facts[k]["run"] for k in current}
        if len(outcomes) > 1:
            status = "disputed"
        elif len(runs) < 2 or outcomes == {"tie"} or outcomes == {"regression_limit"}:
            status = "pending"
        else:
            status = "active"
        items.append(
            dict(
                id=group,
                scope=first["scope"],
                kinds=first["kinds"],
                status=status,
                evidence=current,
                direction=next(iter(outcomes)) if len(outcomes) == 1 else None,
            )
        )
    return items


def snapshot(store, version=None):
    if version is None:
        pointer = store / "active.json"
        if not pointer.exists():
            return None, {}
        version = read(pointer)["version"]
    if not re.fullmatch("[0-9a-f]{64}", version):
        raise ValueError("invalid knowledge version")
    data = read(store / "versions" / f"{version}.json")
    if digest(data) != version or data["schema"] != 1:
        raise ValueError("knowledge snapshot changed")
    return version, data


def update(store, observations, *, publish=False, activate=None, retest=None):
    store.mkdir(parents=True, exist_ok=True)
    with (store / "memory.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous, old = snapshot(store, activate)
        if activate:
            save(store / "active.json", {"version": previous})
            return {"activated": previous}
        facts = dict(old.get("facts", {}))
        for item in observations:
            key = digest([item["run"], item["operation"]])
            if facts.setdefault(key, item) != item:
                raise ValueError("inconsistent duplicate observation")
        retired = set(old.get("retired", []))
        if retest:
            target = next((i for i in old.get("items", []) if i["id"] == retest), None)
            if not target or target["status"] != "disputed":
                raise ValueError("only a disputed knowledge item can be retested")
            retired.update(target["evidence"])
        data = dict(
            schema=1,
            previous=previous,
            facts=facts,
            retired=sorted(retired),
            items=consolidate(facts, retired),
        )
        version = previous
        if retest or facts != old.get("facts", {}):
            version = digest(data)
            if publish:
                save(store / "versions" / f"{version}.json", data)
                save(store / "active.json", {"version": version})
        return dict(
            previous=previous,
            version=version,
            active=version if publish else previous,
            observations=len(facts),
            added=len(facts) - len(old.get("facts", {})),
            states=dict(Counter(i["status"] for i in data["items"])),
            disputed=[i["id"] for i in data["items"] if i["status"] == "disputed"],
        )


def freeze(store, scope, project=PROJECT):
    version, data = snapshot(store)
    rules = checklist() if project == PROJECT else checklist(project)
    entries = []
    for item in data.get("items", []):
        if item["status"] != "active" or item["scope"]["task"] != scope:
            continue
        entries.append(
            dict(
                id=item["id"],
                source=item["scope"]["source"],
                kinds=item["kinds"],
                direction=item["direction"],
                questions=[
                    rules["experimental" if k.startswith("experimental:") else k][
                        item["direction"]
                    ]
                    for k in item["kinds"]
                ],
            )
        )
    return dict(version=version, entries=entries)


def checks(frozen, source):
    hints = []
    for item in frozen["entries"]:
        if item["source"] == source:
            hints.append(
                dict(
                    id=item["id"],
                    kinds=item["kinds"],
                    focus="核查适用条件"
                    if item["direction"] == "faster"
                    else "核查额外开销",
                    checks=list(item["questions"]),
                )
            )
    return hints
