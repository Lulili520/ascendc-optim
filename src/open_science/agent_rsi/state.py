"""Immutable copies of the four agent inputs. Only bounded advice can evolve."""

import math
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from open_science import PROJECT
from open_science.ascendc import contract as c
from open_science.cannbot import workflow
from open_science.cannbot.search import RULES, compiler_key
from open_science.core.files import read, save
from open_science.harness.runner import (
    check_profile,
    profile_for,
    profile_model,
    runtime_config,
)
from open_science.knowledge.memory import snapshot

from . import adaptation, methods
from . import guidance as learning_steps
from .learning import GUIDE, measured_fact, retrieve, summarize

LAYERS = ("prompts", "skills", "knowledge", "memory", "AGENTS.md", "policy.json")
CHECKS = {
    "implementation_invalid": "复查静态校验日志，逐项核实策略目标、实现记录与源码变更。",
    "build_failed": "实施前逐项核对已用 SDK 的模板参数、重载、地址空间和实参类型。",
    "precision_failed": "检查失败边界对应的累加精度、同步和尾块有效范围，再实施变换。",
    "regression_limit": "逐形状比较额外搬运、并行度和尾差，显式解释最差形状的退化风险。",
    "no_improvement": "核算新增同步和重复加载，比较改动前后整次执行的净工作量。",
    "no_strategy": "复核尚无证据的约束，证据不足时保持空策略。",
    "planning_invalid": "依据校验报告复核维度、静态工作量和依赖证据，无法证明的动作不得提交。",
    "accept": "复核历史受益路径的容量和负载条件，不能直接套用历史参数。",
}


def rank_lessons(query, lessons):
    """Sparse TF-IDF on SDK identifiers and Chinese bigrams. Rank scoped evidence only."""

    def terms(text):
        result = Counter(re.findall(r"[a-z][a-z0-9_]+", text.lower()))
        for word in re.findall(r"[一-鿿]+", text):
            result.update(word[i : i + 2] for i in range(len(word) - 1))
        return result

    docs = [
        terms(
            r["condition"]
            + " "
            + r["check"]
            + " "
            + " ".join((r.get("method") or {}).values())
        )
        for r in lessons
    ]
    counts = Counter(k for d in docs for k in d)

    def unit(d):
        weights = {
            k: (1 + math.log(v)) * (1 + math.log((1 + len(docs)) / (1 + counts[k])))
            for k, v in d.items()
            if k in counts
        }
        norm = math.sqrt(sum(x * x for x in weights.values())) or 1
        return {k: v / norm for k, v in weights.items()}

    vector = unit(terms(query))
    scores = [sum(vector.get(k, 0) * v for k, v in unit(doc).items()) for doc in docs]
    return [lessons[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i])]


@dataclass(frozen=True)
class State:
    root: Path
    id: str
    model: str
    recovery: Path | None = None
    rounds: int = c.PLANNING_ROUNDS

    def check(self):
        actual = c.tree_hash(*(self.root / name for name in LAYERS))
        if actual != self.id or read(self.root / "policy.json")["model"] != self.model:
            raise ValueError("agent state changed")
        check_profile(profile_for(self), self.model)
        if (
            workflow.enabled(self)
            and read(self.root / "knowledge/cannbot.json") != workflow.identity()
        ):
            raise ValueError("CANNBot workflow changed")

    def hints(
        self, name, stage, family, routes=(), query="", history=(), diagnostic=""
    ):
        self.check()
        data = read(self.root / "memory/observations.json")
        policy = read(self.root / "policy.json")

        index = read(self.root / "knowledge/semantics/operators.json")
        topics = set(index.get(name, {}).get("topics", []))
        categories = {item["category"] for item in routes}

        def similarity(r):
            return max(
                (
                    len(topics.intersection(index.get(op, {}).get("topics", [])))
                    for op in r["operators"]
                ),
                default=0,
            )

        exact = compiler_key(diagnostic) if stage == "compile_fix" else None
        routes_for_stage = learning_steps.retrieve(
            self.root, stage, family, categories, query, exact
        )
        preferred = {x["key"] for x in routes_for_stage}
        rows = [
            r
            for r in data
            if r["status"] == "active"
            and set(r["outcomes"]).intersection(adaptation.STAGE_OUTCOMES[stage])
            and (
                (exact and exact == r["failure"])
                or r["family"] == family
                or (
                    stage == "planning"
                    and not r["failure"]
                    and similarity(r)
                    and r.get("bottleneck") in categories
                )
            )
            and (stage != "compile_fix" or not exact or r["failure"] == exact)
        ]
        rows.sort(
            key=lambda r: (
                not (exact and exact == r["failure"]),
                r["key"] not in preferred,
                r.get("bottleneck") not in categories,
                name not in r["operators"],
                -similarity(r),
                -r["support"],
            )
        )
        suspended = adaptation.disputed(self.root)
        lessons = [
            r
            for r in read(self.root / "knowledge/lessons.json")
            if r["id"] not in suspended
            and r["stage"] == stage
            and (r["scope"] == "all" or family in r["families"])
        ]
        if len(lessons) > 1:
            text = " ".join(
                [
                    name,
                    index.get(name, {}).get("check", ""),
                    *sorted(topics),
                    *sorted(categories),
                    query,
                    diagnostic,
                    *(
                        x["api"] or x["primary"] or x["outcome"]
                        for x in routes_for_stage
                    ),
                ]
            )
            lessons = rank_lessons(text, lessons)
            linked = {uid for r in routes_for_stage for uid in r["lessons"]}
            lessons.sort(key=lambda x: x["id"] not in linked)
        if stage == "planning":
            lessons = methods.select(
                lessons, family, routes, history, policy["retrieval_limit"]
            )
        lessons = lessons[: policy["retrieval_limit"]]
        visible = {x["id"] for x in lessons}
        for rule in routes_for_stage:
            rule["lessons"] = [uid for uid in rule["lessons"] if uid in visible]
        learning = self.root / "memory/strategy.json"
        advice = {}
        if stage == "planning" and learning.exists():
            advice = retrieve(read(learning), family, routes)
        return dict(
            **advice,
            state=self.id,
            stage=stage,
            lessons=lessons,
            review_steps=routes_for_stage,
            observations=[
                {k: v for k, v in r.items() if k != "facts"}
                for r in rows[: policy["retrieval_limit"]]
            ],
            checks=read(self.root / "knowledge/experience.json")[stage],
        )


def with_profile(source, dest, profile):
    """Create a distinct short-run state. Never rewrite an evaluated candidate."""
    source.check()
    model = profile_model(profile, source.model)
    check_profile(profile, model)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "state"
        shutil.copytree(
            source.root, root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        policy = read(root / "policy.json")
        if not workflow.enabled(source):
            workflow.seed(root)
        policy.update(model=model, profile=profile, runtime=runtime_config(profile))
        save(root / "policy.json", policy)
        identity = c.tree_hash(*(root / name for name in LAYERS))
        if not dest.exists():
            root.rename(dest)
        state = State(dest, identity, model, rounds=source.rounds)
        state.check()
        return state


def freeze(
    dest, model, previous=None, rows=None, lessons=None, evidence=None, *, profile=None
):
    """Build in a temporary sibling and publish exactly one immutable state."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if previous:
        previous.check()
        inherited = profile_for(previous)
        if profile and profile != inherited:
            raise ValueError("agent profile changed")
        profile = inherited
    if evidence:
        evidence.check()
    check_profile(profile, model)
    source = previous.root if previous else PROJECT
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp) / "state"
        root.mkdir()
        for name in ("skills", "prompts", "knowledge"):
            shutil.copytree(
                source / name,
                root / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        shutil.copyfile(source / "AGENTS.md", root / "AGENTS.md")
        if not previous:
            workflow.seed(root)
        if previous:
            shutil.copytree(source / "memory", root / "memory")
        else:
            (root / "memory").mkdir()
            shutil.copyfile(source / "memory/checks.json", root / "memory/checks.json")
            version, data = snapshot(source / "memory")
            if version:
                save(root / "memory/versions" / f"{version}.json", data)
                save(root / "memory/active.json", dict(version=version))
        observations, focus = derive(
            rows or [],
            read((evidence or previous).root / "memory/observations.json")
            if evidence or previous
            else [],
        )
        if lessons is None:
            lessons = read(source / "knowledge/lessons.json") if previous else []
        learned = []
        if previous:
            gaps = learning_steps.diagnose((evidence or previous).root, rows or [])
            learned = learning_steps.compile_routes(root, observations, gaps, lessons)
            save(root / "knowledge/learned.json", learned)
            changes = adaptation.update(
                source, (evidence or previous).root, rows or [], lessons, observations
            )
            changes["diagnosis"] = gaps
            changes["routes"] = [r["key"] for r in learned]
            save(root / "memory/agent_update.json", changes)
        save(root / "knowledge/lessons.json", lessons)
        save(root / "memory/observations.json", observations)
        checks = {
            stage: adaptation.guidance(stage, kinds, observations, CHECKS)
            for stage, kinds in focus.items()
        }
        save(root / "knowledge/experience.json", checks)
        suspended = adaptation.disputed(root)
        active = [x for x in lessons if x["id"] not in suspended]
        report = summarize(observations)
        if report["measured"]:
            save(root / "memory/strategy.json", report)
        policy = dict(
            strategy_schema=3,
            model=model,
            retrieval_limit=4 if len(observations) > 50 else 6,
            focus=focus,
            parent=previous.id if previous else None,
            evidence=c.digest(rows or []),
        )
        if profile:
            policy["profile"] = profile
        policy["runtime"] = runtime_config(profile)
        save(root / "policy.json", policy)
        # Replace the prior appendix, leaving method contracts and validators unchanged.
        for stage in focus:
            steps = learning_steps.workflow(stage, focus[stage], learned)
            for path in [
                root / "prompts" / f"{stage}.md",
                root
                / "skills"
                / (
                    "kernel-strategy"
                    if stage == "planning"
                    else "kernel-implementation"
                )
                / "SKILL.md",
            ]:
                marker = f"\n\n<!-- generation {stage} -->"
                text = path.read_text()
                if marker in text:
                    start, rest = text.split(marker, 1)
                    text = start + rest.split("<!-- end generation -->", 1)[1]
                guidance = checks[stage].copy()
                if path.parent.name == "prompts":
                    guidance = (
                        [adaptation.PROMPTS[stage], *steps]
                        if (guidance or any(x["stage"] == stage for x in active))
                        else []
                    )
                    if any(stage in r["stages"] and r["lessons"] for r in learned):
                        guidance.append(
                            "按 generation.review_steps 关联的经验编号核对 lessons 中的适用条件与反证。与源码或 SDK 不符时忽略该建议。"
                        )
                elif any(stage in r["stages"] and r["api"] for r in learned):
                    guidance.append(
                        "按 generation.review_steps 的匹配符号核查变更行。可从 generation.sdk_locations 定位当前头文件，匹配位置不保证是声明。执行经验检查后逐项核对调用与重载。"
                    )
                if (
                    stage == "planning"
                    and report["measured"]
                    and path.parent.name == "prompts"
                ):
                    guidance.append(GUIDE)
                    if any(r.get("method") for r in active):
                        guidance.append(methods.GUIDE)
                if guidance:
                    text += (
                        marker
                        + f"\n仅在 {stage} 阶段按适用条件复核，仍须遵守完整扫描和冻结策略。\n"
                        + "\n".join("- " + hint for hint in guidance)
                        + "\n<!-- end generation -->"
                    )
                path.write_text(text)
        identity = c.tree_hash(*(root / name for name in LAYERS))
        state = State(dest, identity, model)
        if not dest.exists():
            root.rename(dest)
        state.check()
        return state


def derive(rows, old):
    """Group whole strategies only. Conflicts suspend a hint, never rewrite an API contract."""
    groups = defaultdict(dict)
    totals = defaultdict(set)
    for item in old:
        groups[item["key"]].update(item["facts"])
    for r in rows:
        if r.get("failure_type") == "agent_config" or r.get("review", {}).get(
            "unconfirmed"
        ):
            continue
        outcome = "regression_limit" if r["regressions"] else r["outcome"]
        if outcome not in CHECKS:
            continue
        totals[outcome].add(r["operator"])
        group = dict(
            family=r["family"],
            pattern=r["pattern"],
            kinds=sorted(r["kinds"]),
            failure=compiler_key(r.get("diagnostic") or "")
            if outcome == "build_failed"
            else None,
        )
        if group["failure"]:
            group.update(pattern=None, kinds=[])
        elif r.get("optimization") and r.get("error_signature") not in RULES:
            opt = r["optimization"]
            group.update(
                primary=opt["primary"],
                bottleneck=opt["bottleneck"]["category"],
                resources=sorted(opt["resources"]),
                auxiliary=sorted(opt.get("supporting", [])),
            )
        if r.get("error_signature") in RULES:
            group.update(pattern=None, kinds=[], failure=r["error_signature"])
        if outcome in (
            "build_failed",
            "planning_invalid",
            "implementation_invalid",
            "precision_failed",
        ):
            group["incident"] = outcome
        key = c.digest(group)
        groups[key][r["id"]] = dict(
            **group,
            **((measured_fact(r) or {}) if "primary" in group else {}),
            operator=r["operator"],
            outcome=outcome,
            delta_pct=[
                round(x["delta_pct"], 2) for x in r.get("cases", []) if "delta_pct" in x
            ],
        )
    output = []
    for key, facts in sorted(groups.items()):
        example = next(iter(facts.values()))
        outcomes = {f["outcome"] for f in facts.values()}
        ops = sorted({f["operator"] for f in facts.values()})
        status = (
            "disputed"
            if len(outcomes) > 1
            else "active"
            if len(ops) >= 2
            else "pending"
        )
        output.append(
            dict(
                key=key,
                facts=facts,
                operators=ops,
                support=len(ops),
                outcomes=dict(Counter(f["outcome"] for f in facts.values())),
                delta_pct_range=[min(deltas), max(deltas)]
                if (
                    deltas := [
                        x for f in facts.values() for x in f.get("delta_pct", [])
                    ]
                )
                else None,
                status=status,
                **{k: example[k] for k in ("family", "pattern", "kinds", "failure")},
                **{
                    k: example[k]
                    for k in ("primary", "bottleneck", "resources", "auxiliary")
                    if k in example
                },
                check=RULES.get(example["failure"], CHECKS[example["outcome"]])
                if status == "active"
                else None,
            )
        )
    focus = {}
    for stage, allowed in adaptation.STAGE_OUTCOMES.items():
        focus[stage] = [
            k
            for k in sorted(allowed, key=lambda k: -len(totals[k]))
            if len(totals[k]) >= 2
        ][:2]
    return output, focus
