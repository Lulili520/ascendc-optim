"""Cross-run experiments: select on a common split, then test ONE fixed artifact."""

import json
import math
import subprocess
from statistics import geometric_mean

from open_science.cannbench.catalog import PILOTS
from open_science.core.contracts import Patch
from open_science.core.files import read, save

FEATURES = ("dtype", "rank", "tail", "size", "attrs")


def features(case):
    shapes = [
        s
        for s in case["input_shape"]
        if isinstance(s, list) and s and all(isinstance(x, int) for x in s)
    ]
    return {
        "dtype": str(case["dtype"]),
        "rank": tuple(map(len, shapes)),
        "tail": tuple(s[-1] % 16 == 0 for s in shapes),
        "size": tuple(int(math.log2(max(1, math.prod(s)))) // 3 for s in shapes),
        "attrs": json.dumps(case["attrs"], sort_keys=True),
    }


def design(rows, targets=2, select=(2, 6), holdout=(1, 3, 15, 19)):
    if (
        not select
        or not holdout
        or len(set(select + holdout)) != len(select + holdout)
        or targets < 1
    ):
        raise ValueError("selection and holdout must be nonempty and disjoint")
    tasks = []
    for row in rows:
        cases = {c["case_id"]: features(c) for c in row["cases"]}
        excluded = set(select + holdout)
        available = sorted(set(cases) - excluded)
        if (
            not excluded <= cases.keys()
            or len(available) < targets
            or not row["source"]
        ):
            raise ValueError(
                "missing source, split or target cases for " + row["operator"]
            )
        first = PILOTS.get(row["operator"])
        chosen = [first if first in available else available[0]]
        while len(chosen) < targets:

            def novelty(i, cases=cases, chosen=chosen):
                return sum(
                    cases[i][k] not in [cases[j][k] for j in chosen] for k in FEATURES
                )

            chosen.append(max((i for i in available if i not in chosen), key=novelty))
        tasks.append(
            dict(
                operator=row["operator"],
                provider=row.get("provider"),
                revision=row.get("revision"),
                source=row["source"],
                family=row["family"],
                question=row["question"],
                targets={"ordered": available[:targets], "coverage": chosen},
                selection=list(select),
                holdout=list(holdout),
            )
        )
    return tasks


def score_pair(summary, patch):
    history = summary["history"]
    if summary["mode"] != "real" or len(history) != (2 if patch.diff else 1):
        raise ValueError("missing paired measurement")
    if patch.diff and summary["reason"] != "verification_complete":
        raise ValueError("held-out measurement incomplete")
    if history[0]["measurement_id"] != history[-1]["measurement_id"]:
        raise ValueError("incomparable pair")
    # Use the actual frozen child, even if the optimizer would retain the seed.
    return history[0]["elapsed_us"] / history[-1]["elapsed_us"]


def conduct(root, tasks, launch):
    """launch(path, op, case, patch) runs or resumes one isolated OpenRSI run."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "design.json"
    if path.exists() and read(path) != tasks:
        raise ValueError("study plan changed")
    save(path, tasks)
    results = []
    measurements = {}
    for task in tasks:
        op = task["operator"]
        for method, targets in task["targets"].items():
            folder = root / op / method
            trials = []
            costs = {"tokens": 0, "llm_calls": 0, "eval_units": 0}

            def measured(path, case, patch=None, op=op, costs=costs):
                summary = launch(path, op, case, patch)
                if (
                    summary["mode"] != "real"
                    or summary["case"] != case
                    or summary["operator"] != op
                ):
                    raise ValueError("unexpected run")
                for k in costs:
                    costs[k] += summary["cost"][k]
                m = summary["history"][0]["measurement_id"]
                if measurements.setdefault((op, case), m) != m:
                    raise ValueError("measurement protocol drift")
                return summary

            try:
                for target in targets:
                    work = folder / f"target-{target}"
                    summary = measured(work, target)
                    if summary["reason"] not in (
                        "no_strategy",
                        "no_improvement",
                        "four_accepted",
                        "fixed_rounds",
                        "budget_exhausted",
                    ):
                        raise ValueError(f"failed target {target}: {summary['reason']}")
                    patch = Patch.model_validate_json((work / "best.json").read_bytes())
                    ratios = [
                        score_pair(
                            measured(work / f"selection-{case}", case, patch), patch
                        )
                        for case in task["selection"]
                    ]
                    trials.append(
                        dict(
                            target=target,
                            patch_id=patch.content_digest(),
                            selection=ratios,
                            score=geometric_mean(ratios),
                        )
                    )
                winner = max(trials, key=lambda x: x["score"])
                patch = Patch.model_validate_json(
                    (folder / f"target-{winner['target']}" / "best.json").read_bytes()
                )
                if patch.content_digest() != winner["patch_id"]:
                    raise ValueError("selected patch changed")
                freeze = folder / "selected.json"
                if freeze.exists() and read(freeze) != winner:
                    raise ValueError("attempt to change frozen test candidate")
                save(freeze, winner)
                ratios = {
                    str(i): score_pair(
                        measured(folder / f"holdout-{i}", i, patch), patch
                    )
                    for i in task["holdout"]
                }
                effects = list(ratios.values())
                result = dict(
                    status="complete",
                    winner=winner,
                    holdout=ratios,
                    geometric_speedup=geometric_mean(effects),
                    worst=min(effects),
                    regressions=[k for k, v in ratios.items() if v < 1],
                    unchanged_seed=not bool(patch.diff),
                )
            except (
                ValueError,
                RuntimeError,
                OSError,
                subprocess.SubprocessError,
            ) as error:
                result = dict(status="incomplete", error=str(error)[:500])
            results.append(
                dict(operator=op, method=method, trials=trials, cost=costs, **result)
            )
            save(root / "results.json", results)
    totals = {}
    for method in ("ordered", "coverage"):
        completed = [
            r for r in results if r["method"] == method and r["status"] == "complete"
        ]
        totals[method] = dict(
            completed=len(completed),
            expected=len(tasks),
            improved=sum(r["geometric_speedup"] > 1 for r in completed),
            regressions=sum(len(r["regressions"]) for r in completed),
            geometric_speedup=geometric_mean(r["geometric_speedup"] for r in completed)
            if len(completed) == len(tasks) and completed
            else None,
        )
    save(root / "comparison.json", totals)
    return totals
