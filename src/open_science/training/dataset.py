"""Build supervision from audited parent snapshots, never from benchmark items."""

import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from open_science import PROJECT
from open_science.agents.runner import MODEL
from open_science.ascendc import contract as c
from open_science.core.files import read, save, sha
from open_science.generations.benchmark import archive
from open_science.generations.schedule import archive_rounds
from open_science.generations.scorecard import confirmed, rounds
from open_science.knowledge.catalog import Catalog

from .diagnosis import diagnosis, queue

SYSTEM = "你是 AscendC 算子策略 Agent。仅依据给定的父版源码、算子契约和硬件证据回答。区分静态代价与实测事实，不按用例特判。"
TASKS = {
    "source": "还原算子语义、当前数据流和源码证据。",
    "bottleneck": "说明结构开销和可能的瓶颈，列出源码依据与证据局限。",
    "strategy": "给出一个可实施的 V3 design 和对应 planning，涵盖改动、工作量、资源推导和边界证明。",
    "reflection": "结合上一次同父版的无收益试验，提出不同的改动，说明新方向解决的开销、依据和代价。",
    "correction": "复核前一次规划的问题，依据给定资料提出修订策略、约束和验证步骤，不声称已经实测。",
    "knowledge": "说明该 AscendC 主题的适用条件、资源约束与风险。",
}


def dump(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def reserved():
    """Only read split metadata. Never read benchmark prompts, labels or predictions."""
    held = set()
    for path in (PROJECT / "runs/evaluations").glob("*/manifest.json"):
        for family, subset in read(path).get("families", {}).items():
            if subset in ("test", "validation"):
                held.add(family)
    return held


def example(task, context, target, meta):
    messages = [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=TASKS[task] + "\n" + dump(context)),
        dict(role="assistant", content=dump(target)),
    ]
    return dict(id=c.digest(messages), task=task, messages=messages, meta=meta)


def parent_context(project, name, folder, row):
    hw = read(folder / "hardware/device_0.json")
    return dict(
        operator=name,
        profile=c.profile(hw),
        hardware={key: hw[key] for key in ("compute", "memory_capacity")},
        specs=[
            {k: case.get(k) for k in ("case_id", "input_shape", "dtype", "attrs")}
            for case in c.cases(c.entry(name))
        ],
        parent_us={str(x["case"]): x["parent_us"] for x in row["cases"]},
        sources={k: v.decode() for k, v in c.sources(project).items()},
    )


def targets(design, planning):
    # No experiment, effects, predictions, child measurements or implementation.
    return {
        "strategy": dict(
            design=design,
            planning={k: v for k, v in planning.items() if k != "source_fingerprint"},
        ),
        "source": {k: design[k] for k in ("task", "current", "evidence")},
        "bottleneck": dict(
            problem=design["problem"],
            evidence=design["evidence"],
            bottleneck=design["optimization"]["bottleneck"],
        ),
    }


def trials(root, name, groups, planner, skipped):
    op = root / "operators" / name
    prior = None
    for group in groups:
        first, row = group[0], group[-1]
        previous, prior = prior, None
        if (
            not confirmed(row)
            or any(r.get("failure_type") == "agent_config" for r in group)
            or "continued_from" in first
        ):
            skipped["ineligible_round"] += 1
            continue
        plan = read(op / "plans" / (first["plan_id"] + ".json"))
        doc = plan.get("proposal") or {}
        if doc.get("version") != 3 or not doc.get("design"):
            skipped["legacy"] += 1
            continue
        folder = op / "attempts" / str(first["attempt"])
        project = folder / f"{name}_{plan['version']}"
        req = read(op / "receipts" / (row["operation"] + ".json"))
        if (
            c.fingerprint(project) != plan["source"]
            or req["parent"] != plan["source"]
            or plan["experiment"]
            != read(op / "attempts" / str(row["attempt"]) / "experiment.json")
            or plan["planning"]["source_fingerprint"] != plan["source"]
        ):
            raise ValueError(f"changed planning evidence: {name}")
        design = doc["design"]
        mechanism = design["optimization"]["primary"]
        identity = c.digest([plan["source"], req["targets"], req["measurement_id"]])
        if row["outcome"] != "accept":
            prior = (
                identity,
                mechanism,
                dict(
                    edits=design["edits"],
                    delta_pct={str(x["case"]): x["delta_pct"] for x in row["cases"]},
                ),
                row["id"],
            )
            continue
        meta = dict(
            operator=name,
            family=row["family"],
            mechanism=mechanism,
            teacher=planner,
            parent=plan["source"],
            plan=first["plan_id"],
            evidence=row["id"],
        )
        context = parent_context(project, name, folder, row)
        yield context, targets(design, plan["planning"]), meta
        if previous and previous[0] == identity and previous[1] != mechanism:
            yield (
                dict(context, prior_trial=previous[2]),
                dict(
                    reflection=dict(
                        problem=design["problem"],
                        solution=design["solution"],
                        evidence=design["evidence"],
                        tradeoff=design["optimization"]["tradeoff"],
                    )
                ),
                dict(meta, prior=previous[3]),
            )


class NoEligibleSamples(ValueError):
    """No trainable evidence survived archive filtering."""


def build(roots, dest, limit=6):
    roots = [x.resolve() for x in roots]
    dest = dest.resolve()
    if (
        not roots
        or limit < 1
        or dest.exists()
        or any(dest.is_relative_to(x) for x in roots)
    ):
        raise ValueError("choose full generations, a positive cap and a fresh output")
    held = reserved()
    catalog = Catalog(PROJECT / "knowledge")
    tax = read(catalog.root / catalog.modules["taxonomy"])["mechanisms"]
    skipped = Counter()
    provenance = []
    pending = {}
    candidates = defaultdict(list)
    seen = set()
    for root in roots:
        if not (root / "decision.json").is_file() or (root / "results.json").exists():
            raise ValueError(
                "SFT requires complete generation archives, not evaluation or short runs"
            )
        results, models = archive(root)
        manifest = read(root.parent / "manifest.json")
        budget = archive_rounds(manifest)
        if any(
            sum(not r["repair"] for r in result["rows"]) != budget
            for result in results.values()
        ):
            raise ValueError("incomplete planning rounds")
        planner = models["planning"]
        runtime = manifest.get("runtime", {})
        adapter = runtime.get("planning", {}).get("adapter")
        archive_id = read(root / "input.json")["state"]
        if len(results) != 60:
            raise ValueError("expected 60 operators")
        groups = []
        for name, result in sorted(results.items()):
            if result["rows"][0]["family"] in held:
                skipped["reserved_operator"] += 1
                continue
            batch = list(rounds(result["rows"]))
            groups.extend(batch)
            for ctx, outputs, meta in trials(root, name, batch, planner, skipped):
                edits = (
                    outputs["strategy"]["design"]["edits"]
                    if "strategy" in outputs
                    else outputs["reflection"]
                )
                key = c.digest([meta["parent"], edits])
                if key in seen:
                    skipped["duplicate"] += 1
                    continue
                if re.search(
                    r"<\|(?:im_start|im_end|endoftext)\|>|\[method:|/root/|/tmp/",
                    dump([ctx, outputs]),
                ):
                    skipped["nonportable"] += 1
                    continue
                seen.add(key)
                candidates[name].append((ctx, outputs, dict(meta, state=archive_id)))
        signals = diagnosis(groups, planner)
        for job in queue(root, groups, signals, catalog, archive_id):
            if not re.search(r"<\||/root/|/tmp/|\[method:", dump(job["context"])):
                pending[c.digest(job)] = job
            else:
                skipped["nonportable_teacher_case"] += 1
        provenance.append(
            dict(
                path=str(root),
                state=archive_id,
                teacher=planner,
                **(dict(adapter=adapter) if adapter else {}),
                decision=c.digest(read(root / "decision.json")),
                signals=signals,
            )
        )
    data = []
    mechanisms = set()
    profiles = {job["context"]["profile"] for job in pending.values()}
    priority = {
        signal["mechanism"]
        for src in provenance
        for signal in src["signals"]
        if signal["route"] == "model_review"
    }
    for name, items in sorted(candidates.items()):
        # Prefer distinct mechanisms before repeated trials on the same operator.
        counts = Counter()

        def order(item):
            m = item[2]["mechanism"]
            return (counts[m], m not in priority, item[2]["evidence"])

        for _ in range(min(limit, len(items))):
            item = min(items, key=order)
            items.remove(item)
            ctx, outputs, meta = item
            counts[meta["mechanism"]] += 1
            mechanisms.add(meta["mechanism"])
            profiles.add(ctx["profile"])
            for task, target in outputs.items():
                data.append(example(task, ctx, target, meta))
        skipped["operator_cap"] += len(items)
    if not data and not pending:
        raise NoEligibleSamples("no eligible planning samples")
    for profile in sorted(profiles):
        for topic, text in catalog._architecture(profile).items():
            data.append(
                example(
                    "knowledge",
                    dict(profile=profile, topic=topic),
                    dict(constraint=text),
                    dict(reference=catalog.profiles[profile], topic=topic),
                )
            )
    for key in sorted((mechanisms | priority) & tax.keys()):
        data.append(
            example(
                "knowledge",
                dict(mechanism=key),
                tax[key],
                dict(mechanism=key, reference=catalog.modules["taxonomy"]),
            )
        )
    unique = {r["id"]: r for r in data}
    raw = "".join(dump(r) + "\n" for r in unique.values()).encode()
    manifest = dict(
        teaching=c.digest(pending),
        pending=len(pending),
        schema="planning-sft-v1",
        model=MODEL,
        role="planning",
        archives=provenance,
        knowledge=c.tree_hash(catalog.root),
        reserved=sorted(held),
        cap=limit,
        skipped=dict(skipped),
        operators=len(candidates),
        counts=dict(Counter(r["task"] for r in unique.values())),
        data_sha256=sha(raw),
    )
    manifest["id"] = c.digest(manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "dataset"
        save(out / "manifest.json", manifest)
        save(out / "teaching.json", pending)
        (out / "sft.jsonl").write_bytes(raw)
        (out / "sft.jsonl").chmod(0o600)
        out.rename(dest)
    return dict(
        output=str(dest),
        **{k: manifest[k] for k in ("id", "counts", "operators", "skipped", "pending")},
    )
