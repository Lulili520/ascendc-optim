"""Translate CLI arguments into requests and render their results."""

import json
from datetime import datetime
from functools import partial

from open_science import PROJECT
from open_science.cannbench.providers import describe
from open_science.core.files import save


def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def device(args):
    from open_science.ascendc.device import Device

    return Device(args.host, args.remote_root if args.host else PROJECT)


def doctor(args):
    from open_science.ascendc import runtime

    show(runtime.doctor(PROJECT))


def device_action(args):
    from open_science.ascendc.runtime import check, deploy

    action = deploy if args.command == "deploy" else check
    action(PROJECT, device(args))


def learn(args):
    from open_science.knowledge.collect import observations
    from open_science.knowledge.memory import update

    show(
        update(
            PROJECT / "memory",
            observations(args.directory) if args.directory else (),
            publish=args.publish or bool(args.retest),
            activate=args.activate,
            retest=args.retest,
        )
    )


def report(args):
    from open_science.reporting.knowledge import build

    if not args.directory.is_dir():
        raise ValueError("missing run directory")
    show(build(args.directory))


def sources(args):
    show(describe(PROJECT, args.operator, args.source))


def list_operators(args):
    from open_science.cannbench.catalog import inventory

    rows = list(inventory(PROJECT, args.source))
    print(
        f"{len(rows)} operators, "
        f"{sum(len(r['cases']) for r in rows)} cases, "
        f"{sum(bool(r['source']) for r in rows)} Direct Launch"
    )
    for r in rows:
        status = (
            "缺源码"
            if not r["source"]
            else "复核参考"
            if r["golden"] == "review"
            else "有源码"
        )
        print(
            r["level"],
            r["operator"],
            r["provider"],
            status,
            r["family"],
            r["question"],
            sep="  ",
        )


def selected(args):
    from open_science.cannbench.catalog import PILOTS, select_rows

    all_operators = getattr(args, "all", False)
    names = (
        args.operators
        if all_operators or args.command == "batch"
        else args.operators or PILOTS
    )
    return select_rows(PROJECT, names, args.source, all_operators=all_operators)


def plan(args):
    from open_science.experiments.study import design

    tasks = design(selected(args), args.targets)
    if args.output:
        save(args.output, tasks)
    show(tasks)


def session(args):
    from open_science.experiments.session import Session

    return Session(
        device(args), args.eval_limit, getattr(args, "steps", None), args.source
    )


def default_output():
    return PROJECT / "runs/ascendc" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def batch(args):
    from open_science.experiments.batch import conduct, queue

    spec = queue(selected(args), args.case, args.baseline, args.eval_limit)
    if args.case is None and not args.baseline and args.source == "auto":
        from open_science.ascendc.panel import V0, resolve, targets

        for task in spec["tasks"]:
            record = resolve(task["operator"])
            cases = [s["case"] for s in targets(record)]
            task.update(
                {
                    k: record[k]
                    for k in ("provider", "source", "revision", "source_fingerprint")
                }
            )
            task.update(case=cases[0], cases=cases, registry=V0)
    spec["device"] = [args.host, args.remote_root if args.host else None]
    if args.dry_run:
        show(spec)
        return
    launch = partial(session(args).batch_task, baseline=args.baseline)
    result = conduct(args.output, spec, launch)
    show(result)
    if result["counts"].get("failed"):
        raise SystemExit(2)


def study(args):
    from open_science.experiments.study import conduct, design

    tasks = design(selected(args), args.targets)
    result = conduct(args.output, tasks, session(args).study_case)
    show(result)
    if any(v["completed"] != v["expected"] for v in result.values()):
        raise SystemExit(2)


def single(args):
    if args.command == "resume":
        from open_science.experiments.session import resume_run

        folder = args.folder
        result = resume_run(device(args), folder, args.steps)
    else:
        folder = args.output or default_output()
        if args.command == "replay":
            from open_science.ascendc.replay import RECORDING, Replay
            from open_science.experiments.controller import run

            if folder.exists():
                raise FileExistsError(folder)
            result = run(Replay(folder, PROJECT, args.archive or RECORDING))
        else:
            from open_science.core.contracts import Patch

            patch = (
                Patch.model_validate_json(args.patch.read_bytes())
                if args.command == "verify"
                else None
            )
            result = session(args).launch(
                folder,
                args.operator,
                args.case if args.source == "auto" or args.case is not None else 1,
                frozen=patch,
                baseline=args.command == "baseline",
            )

    show(
        dict(
            output=str(folder),
            **{
                k: result[k]
                for k in ("cases", "aggregation", "max_regression_pct")
                if k in result
            },
            **{
                k: result[k]
                for k in (
                    "mode",
                    "backend",
                    "operator",
                    "case",
                    "reason",
                    "version",
                    "baseline_us",
                    "best_us",
                    "speedup",
                    "cost",
                )
            },
        )
    )
    if result["reason"] == "verification_complete":
        measured = result["history"][-1]["elapsed_us"]
        show(dict(frozen_us=measured, frozen_speedup=result["baseline_us"] / measured))
    if result["reason"] not in (
        None,
        "no_strategy",
        "no_improvement",
        "four_accepted",
        "fixed_rounds",
        "verification_complete",
    ):
        raise SystemExit(2)


def generations(args):
    from open_science.generations.controller import conduct, design

    if args.cycles < 1:
        raise ValueError("目标代数必须为正整数")
    if args.dry_run:
        plan = design()
        show(
            dict(
                plan,
                diagnostics=args.diagnostics,
                cycles=args.cycles,
                total_planning_rounds=args.cycles * plan["planning_rounds"],
            )
        )
        return
    if not args.output:
        raise ValueError("运行时必须指定 --output")
    target = device(args)
    target.diagnostics = args.diagnostics
    show(conduct(args.output, target, args.model, args.cycles, args.recover_from))


def verify_all(args):
    from open_science.experiments.session import Session
    from open_science.generations.verification import verify_all as verify_generation

    session = None if args.dry_run else Session(device(args), 2)
    show(
        verify_generation(
            args.generation,
            args.output or args.generation / "verification",
            session,
            args.operator,
        )
    )
