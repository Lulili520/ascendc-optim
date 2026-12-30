"""Final public-case verification outside the Agent training loop."""

from statistics import geometric_mean

from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc.evaluator import verify
from open_science.core.contracts import Patch
from open_science.core.files import read, save


def verified_case(folder, name, case, record, patch, fp):
    summary = read(folder / "summary.json")
    runtime = record["cases"][0]["meta"]["runtime"]
    mid = c.digest(c.spec(c.entry(name), case, runtime, record["provider"]))
    if (
        summary["mode"] != "real"
        or summary["operator"] != name
        or summary["case"] != case
        or read(folder / "pinned.json")["frozen"] != patch.content_digest()
        or len(summary["history"]) != 1 + int(bool(patch.diff))
        or (patch.diff and summary["reason"] != "verification_complete")
    ):
        raise ValueError(f"incomplete frozen verification: {name} #{case}")
    times = []
    for item, expected in zip(summary["history"], [record["source_fingerprint"], fp]):
        token = item["operation_id"]
        receipt = read(folder / "evidence" / f"{token}.json")
        us = verify(
            receipt,
            dict(
                operator=name,
                case=case,
                fingerprint=expected,
                measurement_id=mid,
                soc=runtime["soc"],
            ),
        )
        if (
            item["elapsed_us"] != us
            or item["source_fingerprint"] != expected
            or item["evidence_sha256"] != receipt["latency"]["evidence_sha256"]
        ):
            raise ValueError("summary disagrees with frozen evidence")
        times.append(us)
    return times[0], times[-1]


def verify_all(root, output, session=None, operator=None):
    decision = read(root / "decision.json")
    winners = decision["winners"]
    names = [panel.resolve(operator)["operator"]] if operator else sorted(winners)
    if not names or decision["mode"] != "inherited_kernels":
        raise ValueError("expected a completed generation")
    plan = {}
    for name in names:
        record = panel.resolve(name)
        if record["operator"] != name:
            raise ValueError("noncanonical operator")
        carry = read(root / "operators" / name / "winner.json")
        if c.digest(carry) != winners[name]:
            raise ValueError("winner changed")
        patch = Patch.model_validate(carry["patch"])
        fp = carry["fingerprint"]
        if not patch.repo_ref.endswith("/910b2c-v0") or (
            not patch.diff and fp != record["source_fingerprint"]
        ):
            raise ValueError("expected frozen 910B2C winner")
        rows = {}
        for spec, receipt, initial in zip(
            panel.targets(record),
            carry["results"],
            panel.initial_times(name),
            strict=True,
        ):
            us = verify(receipt, dict(spec, operator=name, fingerprint=fp))
            rows[spec["case"]] = dict(
                initial_us=initial, elapsed_us=us, representative=True
            )
        cases = {x["case_id"] for x in c.cases(c.entry(name))}
        if len(cases) != 20 or len(rows) != 5 or not rows.keys() <= cases:
            raise ValueError("public panel changed")
        plan[name] = (record, patch, fp, rows, sorted(cases - rows.keys()))
    if session is None:
        return dict(
            operators=len(names), reuse=5 * len(names), remaining=15 * len(names)
        )
    results = {}
    for name, (record, patch, fp, rows, remaining) in plan.items():
        for case in remaining:
            folder = output / name / f"case_{case}"
            if not (folder / "summary.json").exists():
                session.launch(
                    folder,
                    name,
                    case,
                    frozen=patch,
                    baseline=not patch.diff,
                    use_memory=False,
                    provider=record["provider"],
                    resume=(folder / "task.json").exists(),
                )
            initial, us = verified_case(folder, name, case, record, patch, fp)
            rows[case] = dict(initial_us=initial, elapsed_us=us, representative=False)
        results[name] = dict(
            fingerprint=fp,
            cases=rows,
            speedup=geometric_mean(
                x["initial_us"] / x["elapsed_us"] for x in rows.values()
            ),
            additional_speedup=geometric_mean(
                rows[k]["initial_us"] / rows[k]["elapsed_us"] for k in remaining
            ),
            regressions_over_5pct=[
                k for k, x in rows.items() if x["elapsed_us"] > 1.05 * x["initial_us"]
            ],
        )
    path = output / ("report.json" if not operator else f"{names[0]}.json")
    save(path, dict(decision=c.digest(decision), operators=results))
    return dict(
        report=str(path),
        verified=20 * len(names),
        regressions=sum(len(x["regressions_over_5pct"]) for x in results.values()),
    )
