"""Create immutable, local planning problems from reconciled real-device archives."""

import itertools
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean
from types import SimpleNamespace

from open_science.ascendc import contract as c
from open_science.core.files import read, save
from open_science.harness.runner import stage_models
from open_science.model_rsi import schedule
from open_science.operator_rsi.audit import audit

from . import scorecard
from .evaluation import metrics


def archive(root):
    task = read(root / "input.json")
    short = (root / "results.json").is_file()
    record = read(root / ("results.json" if short else "decision.json"))
    config = record if short else read(root.parent / "manifest.json")
    rounds = task["rounds"] if short else schedule.archive_rounds(config)
    if task.get("rounds", rounds) != rounds:
        raise ValueError("changed generation budget")
    state = SimpleNamespace(
        id=task["state"], rounds=rounds, cannbot=bool(config.get("operator_workflow"))
    )
    if (
        state.id != record["agent" if short else "evaluated"]
        or set(record["winners"]) != set(task["operators"])
        or len(task["operators"]) != 60
    ):
        raise ValueError("incomplete or inconsistent archive")
    models = stage_models(config.get("profile"), config["model"])
    if config.get("stage_models", models) != models:
        raise ValueError("stage models changed")
    results = {}
    for name in task["operators"]:
        c.entry(name)
        op = root / "operators" / name
        prior = (
            read(Path(task["previous"]) / name / "winner.json")
            if task.get("previous")
            else None
        )
        result = audit(op, name, state, prior, readonly=True)
        saved = read(op / "complete.json")
        result["seconds"] = saved["seconds"]
        if result != saved or result["winner"] != record["winners"][name]:
            raise ValueError(f"archive changed: {name}")
        results[name] = result
    if read(root / "analysis.json")["reflections"] != [
        r for v in results.values() for r in v["rows"]
    ]:
        raise ValueError("changed experiment rows")
    return results, models


def samples(root, results, skipped):
    for name, result in results.items():
        op = root / "operators" / name
        for group in scorecard.rounds(result["rows"]):
            first, row = group[0], group[-1]
            if not scorecard.confirmed(row):
                skipped["unconfirmed" if row.get("cases") else "unmeasured"] += 1
                continue
            if "continued_from" in first:
                skipped["branch"] += 1
                continue
            plan = read(op / "plans" / (first["plan_id"] + ".json"))
            doc = plan.get("proposal")
            if not doc or doc["version"] != 3:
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
            ):
                raise ValueError("parent or repaired plan changed")
            cases = sorted(row["cases"], key=lambda x: x["case"])
            hw = read(folder / "hardware/device_0.json")
            context = dict(
                operator=name,
                parent=plan["source"],
                hardware={k: hw[k] for k in ("compute", "memory_capacity")},
                specs=[
                    {k: x.get(k) for k in ("case_id", "input_shape", "dtype", "attrs")}
                    for x in c.cases(c.entry(name))
                ],
                parent_us={str(x["case"]): x["parent_us"] for x in cases},
                sources={k: v.decode() for k, v in c.sources(project).items()},
            )
            # Only the proposed edits are visible. Never include the original forecast,
            # implementation, retrieved memories, reflections or future measurement.
            edits = doc["design"]["edits"]
            yield dict(
                family=row["family"],
                id=row["id"],
                context=context,
                edits=edits,
                identity=c.digest([context, req["targets"], req["measurement_id"]]),
                source=row["source"],
                accepted=row["outcome"] == "accept",
                ratio=geometric_mean(x["elapsed_us"] / x["parent_us"] for x in cases),
                answer=dict(
                    directions={str(x["case"]): x["actual"] for x in cases},
                    regression=any(scorecard.over_limit(x) for x in cases),
                ),
            )


def partitions(items):
    """Keep connected groups of families, operators and source descendants together."""
    groups = {}
    for item in items:
        ctx = item["context"]
        keys = {
            ("family", item["family"]),
            ("operator", ctx["operator"]),
            ("source", ctx["parent"]),
            ("source", item["source"]),
        }
        merged = keys.union(*(groups.get(k, set()) for k in keys))
        for key in merged:
            groups[key] = merged
    families = {r["family"] for r in items}
    blocks = {
        tuple(sorted(v for k, v in groups["family", f] if k == "family"))
        for f in families
    }
    if len(blocks) < 3:
        raise ValueError("need at least three independent family groups")
    result = {}
    for i, block in enumerate(sorted(blocks, key=c.digest)):
        subset = ("test", "validation", "train", "train", "train")[i % 5]
        result.update(dict.fromkeys(block, subset))
    return result


def build_split(items):
    prompts, labels, contexts, groups = {}, {}, {}, defaultdict(list)

    def add(question, answer, ids):
        uid = c.digest(question)
        if uid in prompts:
            raise ValueError("duplicate question")
        prompts[uid] = question
        labels[uid] = dict(answer=answer, evidence=ids)

    for item in items:
        key = c.digest(item["context"])
        contexts[key] = item["context"]
        groups[item["identity"]].append(item)
        add(
            dict(task="forecast", context=key, edits=item["edits"]),
            item["answer"],
            [item["id"]],
        )
    pairs = []
    for group in groups.values():
        for a, b in itertools.combinations(group, 2):
            if (
                a["source"] == b["source"]
                or a["edits"] == b["edits"]
                or min(a["ratio"], b["ratio"]) / max(a["ratio"], b["ratio"]) >= 0.99
            ):
                continue
            # Predict latency only. A faster candidate may still fail the single-case gate.
            if a["ratio"] > b["ratio"]:
                a, b = b, a
            pairs.append((a, b))
    for i, (fast, slow) in enumerate(
        sorted(pairs, key=lambda pair: c.digest([r["id"] for r in pair]))
    ):
        a, b = (fast, slow) if i % 2 == 0 else (slow, fast)
        add(
            dict(
                task="pair", context=c.digest(a["context"]), A=a["edits"], B=b["edits"]
            ),
            "A" if i % 2 == 0 else "B",
            [a["id"], b["id"]],
        )
    for k in contexts:
        add(dict(task="planning", context=k), None, [])
    return dict(contexts=contexts, questions=dict(sorted(prompts.items()))), labels


def build(root, dest):
    root, dest = root.resolve(), dest.resolve()
    if dest.exists() or dest.is_relative_to(root):
        raise ValueError("choose a new output directory outside the archive")
    results, models = archive(root)
    report = scorecard.report(results, metrics(results), models)
    skipped = Counter()
    items = list(samples(root, results, skipped))
    split = partitions(items)
    manifest = dict(
        schema=1,
        source_state=read(root / "input.json")["state"],
        stage_models=models,
        excluded=dict(skipped),
        families=split,
        subsets={},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "benchmark"
        save(folder / "scorecard.json", report)
        for subset in ("train", "validation", "test"):
            selected = [r for r in items if split[r["family"]] == subset]
            data, labels = build_split(selected)
            for kind, content in (("inputs", data), ("labels", labels)):
                save(folder / subset / (kind + ".json"), content)
            manifest["subsets"][subset] = dict(
                operators=len({r["context"]["operator"] for r in selected}),
                counts=dict(Counter(r["task"] for r in data["questions"].values())),
                inputs=c.digest(data),
                labels=c.digest(labels),
            )
        manifest["benchmark"] = c.digest(manifest["subsets"])
        save(folder / "manifest.json", manifest)
        folder.rename(dest)
    return manifest
