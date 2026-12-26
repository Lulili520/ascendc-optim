"""Validate the experiment decision and project it onto the device contract."""

import argparse
import json
import re
import runpy
from pathlib import Path


def fields(obj, names):
    expected = set(names.split())
    if not isinstance(obj, dict) or set(obj) != expected:
        raise ValueError(f"expected fields: {names}")


def line(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 600
        or "\n" in value
    ):
        raise ValueError("expected nonempty single-line text up to 600 characters")
    return value.strip()


def entries(rows, names):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"expected nonempty list: {names}")
    for row in rows:
        fields(row, names)
        for value in row.values():
            line(value)
    return rows


def mechanisms(opt):
    taxonomy = json.loads(
        (
            Path(__file__).resolve().parents[3] / "knowledge/optimization/taxonomy.json"
        ).read_text()
    )
    fields(
        opt,
        "primary supporting bottleneck resources mechanism expected_effects tradeoff",
    )
    primary = line(opt["primary"])
    known = taxonomy["mechanisms"]
    if primary not in known and not re.fullmatch(
        r"experimental:[a-z][a-z0-9_]{2,47}", primary
    ):
        raise ValueError("unknown primary mechanism")
    supporting = opt["supporting"]
    if not isinstance(supporting, list) or any(
        not isinstance(k, str) or k not in known for k in supporting
    ):
        raise ValueError("unknown supporting mechanism")
    kinds = [primary, *supporting]
    if len(set(kinds)) != len(kinds) or primary != opt["primary"]:
        raise ValueError("duplicate or invalid mechanism")
    bottleneck = opt["bottleneck"]
    fields(bottleneck, "category confidence evidence")
    if bottleneck["category"] not in taxonomy["routes"] or bottleneck[
        "confidence"
    ] not in ("low", "medium", "high"):
        raise ValueError("invalid bottleneck")
    for values in (opt["resources"], bottleneck["evidence"]):
        if (
            not isinstance(values, list)
            or not values
            or len({line(v) for v in values}) != len(values)
        ):
            raise ValueError("expected distinct resources or evidence")
    line(opt["mechanism"])
    line(opt["tradeoff"])
    effects = entries(opt["expected_effects"], "metric direction")
    if len({e["metric"].strip() for e in effects}) != len(effects) or any(
        e["direction"] not in ("increase", "decrease") for e in effects
    ):
        raise ValueError("invalid expected effects")
    return [primary, *sorted(supporting)]


def validate_effects(doc, planning):
    if doc["version"] != 3 or doc["choice"] is None:
        return
    opt = doc["design"]["optimization"]
    work = planning["work"]
    for effect in opt["expected_effects"]:
        metric = effect["metric"].strip()
        if metric in work["current"]:
            delta = work["target"][metric] - work["current"][metric]
            if delta == 0 or (delta > 0) != (effect["direction"] == "increase"):
                raise ValueError(f"expected effect contradicts work: {metric}")


def project_proposal(doc, cases):
    branch = isinstance(doc, dict) and "continue_from" in doc
    if branch and (
        doc.get("version") != 3
        or doc.get("choice") is None
        or type(doc["continue_from"]) is not int
        or doc["continue_from"] < 0
    ):
        raise ValueError("invalid branch choice")
    fields(
        doc,
        "version observations alternatives choice reason next_check design experiment"
        + (" continue_from" if branch else ""),
    )
    if type(doc["version"]) is not int or doc["version"] not in (2, 3):
        raise ValueError("expected version 2 or 3")
    line(doc["reason"])
    line(doc["next_check"])
    ids = {str(x) for x in cases}
    obs = entries(doc["observations"], "case signal")
    if any(r["case"] not in ids for r in obs):
        raise ValueError("observation outside measured panel")
    options = entries(doc["alternatives"], "mechanism tradeoff")
    if len(options) > 3 or len({o["mechanism"].strip() for o in options}) != len(
        options
    ):
        raise ValueError("provide 1-3 distinct mechanisms")
    choice = doc["choice"]
    design = doc["design"]
    test = doc["experiment"]
    if choice is None:
        if design is not None or test is not None:
            raise ValueError("abstention must have null design and experiment")
        return {"strategy": None}, None
    if type(choice) is not int or not 0 <= choice < len(options):
        raise ValueError("choice must be a zero-based index")
    fields(test, "hypothesis bottleneck risk validation falsifier effects")
    for key in test.keys() - {"effects"}:
        line(test[key])
    effects = test["effects"]
    if (
        not isinstance(effects, dict)
        or set(effects) != ids
        or any(v not in ("faster", "slower", "tie") for v in effects.values())
    ):
        raise ValueError("predict every measured case exactly once")
    fields(
        design,
        ("optimization" if doc["version"] == 3 else "kinds")
        + " task current problem solution derivation boundaries evidence edits invariants",
    )
    evidence = entries(design["evidence"], "symbol fact cost")
    edits = entries(design["edits"], "target before after")
    invariants = entries(design["invariants"], "object constraint")
    if any(x["before"].strip() == x["after"].strip() for x in edits):
        raise ValueError("unchanged edit")
    labels = zip(
        "任务 现状 问题 策略 推导 边界".split(),
        "task current problem solution derivation boundaries".split(),
        strict=True,
    )
    return dict(
        strategy=dict(
            kinds=mechanisms(design["optimization"])
            if doc["version"] == 3
            else design["kinds"],
            reasoning=[f"[{tag}] {line(design[key])}" for tag, key in labels],
            targets=sorted({x["target"] for x in edits}),
            evidence=[f"{x['symbol']} | {x['fact']} | {x['cost']}" for x in evidence],
            changes=[f"{x['target']} | {x['before']} -> {x['after']}" for x in edits],
            guards=[f"{x['object']} | {x['constraint']}" for x in invariants],
        )
    ), test


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--project-dir", type=Path, required=True)
    cli.add_argument("--cases", type=int, nargs="+", required=True)
    args = cli.parse_args()
    project = args.project_dir.resolve()
    folder = project / "strategy"
    try:
        doc = json.loads((folder / "proposal.json").read_text())
        strategy, test = project_proposal(doc, args.cases)
        if test:
            runpy.run_path(str(Path(__file__).with_name("validate_planning.py")))[
                "validate"
            ](folder / "planning.json", project)
            validate_effects(doc, json.loads((folder / "planning.json").read_text()))
        # Check the derived wire representation without writing into the parent.
        import tempfile

        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp)
            if test:
                (path / "planning.json").write_bytes(
                    (folder / "planning.json").read_bytes()
                )
            (path / "strategy.json").write_text(
                json.dumps(strategy, ensure_ascii=False)
            )
            runpy.run_path(str(Path(__file__).with_name("validate_strategy.py")))[
                "validate"
            ](path / "strategy.json", project)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        raise SystemExit(f"INVALID_PROPOSAL: {exc}") from exc
    print("proposal=PASS")


if __name__ == "__main__":
    main()
