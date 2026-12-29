"""Separate planning gaps from missing context and implementation failures."""

import re
from collections import defaultdict

from open_science import PROJECT
from open_science.agents.runner import MODEL
from open_science.ascendc import contract as c
from open_science.core.files import read
from open_science.generations.scorecard import confirmed

REFERENCES = {
    "api": ("sdk-check", "abi"),
    "dataflow": ("lifetime", "transfer"),
    "capacity": ("tiling", "lifetime"),
    "bottleneck": ("cost-model", "bottleneck"),
    "strategy": ("tiling", "cost-model"),
    "feasibility": ("numerics", "abi"),
    "reflection": ("cost-model", "contention"),
    "protocol": ("taxonomy",),
}


def classify(first, last):
    if first["outcome"] == "planning_invalid":
        diagnostic = first.get("diagnostic") or ""
        for topic, pattern in [
            ("capacity", r"\b(UB|L0[ABC]?|L1|buffer|workspace)\b|容量|溢出"),
            ("api", r"\b(API|SDK|dtype)\b|重载|实参"),
            ("dataflow", r"同步|流水|所有权|依赖|搬运|pipeline"),
            ("feasibility", r"对齐|越界|tail|边界|合法"),
        ]:
            if re.search(pattern, diagnostic, re.I):
                return topic
        return "protocol"
    if first["outcome"] == "no_strategy":
        return "strategy"
    if confirmed(last) and last["outcome"] == "no_improvement":
        return "reflection" if last.get("regressions") else "bottleneck"


def diagnosis(groups, planner):
    issues = defaultdict(dict)
    for group in groups:
        first, last = group[0], group[-1]
        if any(r.get("failure_type") == "agent_config" for r in group):
            continue
        topic = classify(first, last)
        if not topic:
            continue
        modules = set(
            first.get("agent_inputs", {}).get("planning", {}).get("modules", [])
        )
        needed = {"cost-model", "taxonomy", REFERENCES[topic][0]}
        missing = tuple(sorted(needed - modules))
        mechanism = (first.get("optimization") or {}).get("primary", "unknown")
        key = (topic, last["outcome"], mechanism, missing)
        issues[key].setdefault(first["operator"], first.get("id"))
    return [
        dict(
            capability=topic,
            problem=problem,
            mechanism=mechanism,
            operators=sorted(ops),
            evidence=sorted(filter(None, ops.values())),
            missing=list(missing),
            references=list(REFERENCES[topic]),
            route="teacher_history"
            if planner != MODEL
            else "check_retrieval"
            if missing
            else "model_review",
        )
        for (topic, problem, mechanism, missing), ops in sorted(issues.items())
        if len(ops) >= 2
    ]


def queue(root, groups, signals, catalog, state):
    """Keep unresolved Qwen cases separate from supervised positives."""
    selected = {
        uid: g for g in signals if g["route"] == "model_review" for uid in g["evidence"]
    }
    for group in groups:
        r = group[0]
        gap = selected.get(r["id"])
        if not gap or "continued_from" in r:
            continue
        name = r["operator"]
        op = root / "operators" / name
        folder = op / "attempts" / str(r["attempt"])
        action = read(folder / "action.json")
        project = folder / f"{name}_{action['version']}"
        parent = c.fingerprint(project)
        draft = {}
        if r.get("plan_id"):
            plan = read(op / "plans" / (r["plan_id"] + ".json"))
            if parent != plan["source"] or c.digest(plan) != r["plan_id"]:
                raise ValueError("teacher parent changed")
            draft = (plan.get("proposal") or {}).get("design") or {}
        elif r.get("diagnosis_id"):
            report = read(folder / "bottleneck.json")
            if (
                c.digest(report) != r["diagnosis_id"]
                or parent != report["source_fingerprint"]
            ):
                raise ValueError("teacher diagnosis changed")
        else:
            continue
        hw = read(folder / "hardware/device_0.json")
        references = {
            key: catalog._text(catalog.modules[key]) for key in gap["references"]
        }
        if gap["capability"] == "protocol":
            references["proposal"] = (
                (PROJECT / "skills/kernel-strategy/references/proposal.md")
                .read_text()
                .split("```json")[0]
            )
        if gap["capability"] == "api":
            references["compatibility"] = catalog._text(
                catalog.modules["compatibility"]
            )
        if (
            not draft
            and gap["problem"] == "planning_invalid"
            and not r.get("diagnostic")
        ):
            continue
        context = dict(
            operator=name,
            capability=gap["capability"],
            profile=c.profile(hw),
            hardware={k: hw[k] for k in ("compute", "memory_capacity")},
            specs=[
                {k: x.get(k) for k in ("case_id", "input_shape", "dtype", "attrs")}
                for x in c.cases(c.entry(name))
            ],
            sources={k: v.decode() for k, v in c.sources(project).items()},
            references=references,
            previous_design=draft,
            issue=gap["problem"],
            diagnostic=r.get("diagnostic"),
        )
        yield dict(
            context=context,
            meta=dict(
                operator=name,
                family=r["family"],
                state=state,
                parent=parent,
                evidence=r["id"],
                capability=gap["capability"],
                mechanism=gap["mechanism"],
            ),
        )
