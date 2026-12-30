"""One generation produces an Agent candidate. Two generations feed one model cycle."""

import fcntl
from dataclasses import replace

from open_science import PROJECT
from open_science.agent_rsi import methods, scorecard
from open_science.agent_rsi.controller import finish
from open_science.agent_rsi.evaluation import metrics
from open_science.agent_rsi.state import State, freeze, with_profile
from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.cannbot import workflow
from open_science.core.checkpoint import once
from open_science.core.files import read
from open_science.harness.runner import (
    check_profile,
    preflight,
    profile_for,
    profile_model,
    runtime_config,
    stage_models,
)
from open_science.model_rsi import schedule
from open_science.operator_rsi import pool


def design(rounds=schedule.ROUNDS):
    tasks = {n: panel.targets(r) for n, r in panel.registry().items()}
    if len(tasks) != 60 or any(
        len({s["case"] for s in specs}) != 5 for specs in tasks.values()
    ):
        raise ValueError("expected 60 complete five-case groups")
    return dict(
        registry=panel.V0,
        rounds=rounds,
        operators=len(tasks),
        planning_rounds=len(tasks) * rounds,
        training_operators=len(tasks),
        comparison_rounds=0,
        evaluation="next_generation",
        physical_cards=sorted(
            {s["physical_npu"] for specs in tasks.values() for s in specs}
        ),
        tasks=tasks,
    )


def advance(
    root, device, state, names, incumbent, previous, prior=None, reference=None
):
    once(
        root / "input.json",
        dict(
            state=state.id,
            operators=list(names),
            previous=str(prior) if prior else None,
        ),
    )
    results = pool.batch(root / "operators", names, device, state, prior)
    return finish(root, state, names, incumbent, previous, reference, results)


def conduct(root, device, model, cycles, recover_from=None, *, profile=None):
    if not model or not model.strip() or cycles < 1:
        raise ValueError("代际运行需要明确的模型名和正整数目标代数")
    check_profile(profile, model)
    workflow.validate()
    layout = design()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "generation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = root / "manifest.json"
        if not plan.exists() and any(
            p.name not in ("generation.lock", "initial") for p in root.iterdir()
        ):
            raise ValueError("请选择独立实验目录")
        settings = dict(
            layout=layout,
            operator_workflow=workflow.identity(),
            model=model,
            host=device.host,
            checkout=str(device.checkout),
            worker=c.device_version(),
            diagnostics=getattr(device, "diagnostics", False),
            controller=c.tree_hash(PROJECT / "src/open_science"),
            sources=c.tree_hash(PROJECT / "ports/910b2c"),
        )
        if profile:
            settings.update(profile=profile)
        settings["runtime"] = runtime_config(profile)
        settings["stage_models"] = stage_models(profile, model)
        if plan.exists():
            saved = read(plan)
            state = State(root / "initial", saved["initial"], model)
            state.check()
        else:
            state = freeze(root / "initial", model, profile=profile)
        if recover_from is not None:
            previous_root = recover_from.resolve()
            old = read(previous_root / "manifest.json")
            if (
                previous_root == root
                or old["initial"] != state.id
                or any(
                    old.get(k) != v for k, v in settings.items() if k != "controller"
                )
            ):
                raise ValueError("incompatible recovery manifest")
            settings["recovery"] = str(previous_root)
            state = State(
                state.root, state.id, model, previous_root / "generation_000/operators"
            )
        once(plan, dict(settings, initial=state.id))
        state = replace(state, rounds=layout["rounds"])
        parent = schedule.initial_parent(profile)
        updates = []
        prior = previous = reference = None
        incumbent = state
        for index in range(cycles):
            folder = root / f"generation_{index:03d}"
            decision = folder / "decision.json"
            if decision.exists():
                record = read(decision)
                if "token_efficiency" not in record["metrics"]:
                    shared = scorecard.archived_rates(read(folder / "analysis.json"))
                    record["metrics"].update({k: v["value"] for k, v in shared.items()})
            else:
                # A model-only resume can use the GPU previously serving Qwen.
                preflight(profile)
                record = advance(
                    folder,
                    device,
                    state,
                    tuple(layout["tasks"]),
                    incumbent,
                    previous,
                    prior,
                    reference,
                )
            proposal = read(folder / "proposal.json")
            expected = None if index == 0 else all(record["checks"].values())
            if (
                proposal["training_rounds"] != layout["planning_rounds"]
                or record["metrics"]["rounds"] != layout["planning_rounds"]
                or record["accept"] is not expected
                or record["incumbent"] != incumbent.id
                or record["evaluated"] != state.id
                or read(folder / "input.json")["state"] != state.id
                or set(record["winners"]) != set(layout["tasks"])
                or proposal["candidate"] != record["next_candidate"]
            ):
                raise ValueError("broken generation chain")
            if expected is not False:
                incumbent = state
                reference = record
            if proposal["parent"] != incumbent.id or record["selected"] != incumbent.id:
                raise ValueError("inconsistent rollback")
            incumbent.check()
            state = State(
                folder / "candidate",
                proposal["candidate"],
                model,
                rounds=layout["rounds"],
            )
            state.check()
            prior = folder / "operators"
            previous = record
            if (index + 1) % schedule.AGENTS_PER_MODEL == 0:
                update = schedule.model_step(root, index + 1, parent)
                updates.append(update)
                if update["status"] == "candidate":
                    parent = schedule.cycle_dir(root, index + 1) / "adapter"
            if index + 1 < cycles:
                for n in layout["tasks"]:
                    if (
                        record["winners"][n]
                        != read(prior / n / "complete.json")["winner"]
                    ):
                        raise ValueError("inconsistent kernel lineage")
        return dict(
            completed=cycles,
            model_cycles=updates,
            state=incumbent.id,
            evaluated=record["evaluated"],
            next_candidate=state.id,
            next_status="pending_next_generation",
            decision=str(decision),
        )


def iterate(root, source, device, rounds, *, dry_run=False, profile=None):
    """Run a short inherited batch without promoting or rejecting the candidate."""
    if not 0 < rounds < c.PLANNING_ROUNDS:
        raise ValueError("短批次轮数必须为 1 到 9，完整代际使用 generations")
    root, source = root.resolve(), source.resolve()
    if root.is_relative_to(source.parent):
        raise ValueError("短批次须使用独立实验目录")
    original = read(source.parent / "manifest.json")
    prior = source / "operators"
    record = read(source / "decision.json")
    proposal = read(source / "proposal.json")
    layout = design(schedule.archive_rounds(original))
    names = list(layout["tasks"])
    if (
        original["layout"] != layout
        or original["worker"] != c.device_version()
        or original["sources"] != c.tree_hash(PROJECT / "ports/910b2c")
        or original["host"] != device.host
        or original["checkout"] != str(device.checkout)
        or set(record["winners"]) != set(names)
        or proposal["candidate"] != record["next_candidate"]
        or proposal["parent"] != record["selected"]
        or proposal["training_rounds"] != layout["planning_rounds"]
    ):
        raise ValueError("incompatible candidate, device or task set")
    state = State(
        source / "candidate", proposal["candidate"], original["model"], rounds=rounds
    )
    state.check()
    for name in names:
        folder = prior / name
        if record["winners"][name] != read(folder / "complete.json")[
            "winner"
        ] or record["winners"][name] != c.digest(read(folder / "winner.json")):
            raise ValueError(f"changed winner: {name}")
    layout.update(
        rounds=rounds,
        planning_rounds=len(names) * rounds,
        training_operators=0,
        evaluation="kernel_only",
    )
    plan = dict(
        operator_workflow=workflow.identity(),
        source=str(source),
        agent=state.id,
        model=state.model,
        rounds=rounds,
        operators=len(names),
        total=layout["planning_rounds"],
        cards=layout["physical_cards"],
    )
    workflow.validate()
    selected = profile or profile_for(state)
    if selected:
        plan["profile"] = selected
    model = profile_model(selected, state.model)
    plan.update(
        model=model,
        runtime=runtime_config(selected),
        stage_models=stage_models(selected, model),
    )
    if dry_run:
        return plan
    preflight(profile or profile_for(state))
    root.mkdir(parents=True, exist_ok=True)
    with (root / "generation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "manifest.json"
        if not manifest.exists() and any(
            p.name != "generation.lock" for p in root.iterdir()
        ):
            raise ValueError("请选择独立实验目录")
        once(
            manifest,
            dict(
                plan,
                layout=layout,
                source_manifest=c.digest(original),
                controller=c.tree_hash(PROJECT / "src/open_science"),
                winners=record["winners"],
            ),
        )
        if not workflow.enabled(state) or selected != profile_for(state):
            state = with_profile(state, root / "agent", selected)
            plan.update(source_agent=plan["agent"], agent=state.id)
        folder = root / "generation_001"
        once(
            folder / "input.json",
            dict(state=state.id, operators=names, previous=str(prior), rounds=rounds),
        )
        results = pool.batch(folder / "operators", names, device, state, prior)
        stats = metrics(results)
        if stats["rounds"] != plan["total"]:
            raise RuntimeError("short batch incomplete")
        rows = [row for result in results.values() for row in result["rows"]]
        once(folder / "analysis.json", dict(metrics=stats, reflections=rows))
        once(
            folder / "scorecard.json",
            scorecard.report(results, stats, plan["stage_models"]),
        )
        once(
            folder / "method_review.json",
            methods.review(read(state.root / "knowledge/lessons.json"), rows),
        )
        once(
            folder / "results.json",
            dict(
                plan,
                winners={n: r["winner"] for n, r in results.items()},
                metrics=stats,
            ),
        )
        return dict(
            plan, speedup=stats["speedup"], improved=stats["operators_improved"]
        )


def single(operator, rounds, device, output=None, *, dry_run=False, profile=None):
    """Run the same operator loop as a generation without evolving the Agent."""
    from open_science.harness import runner

    profile = profile or runner.CLAUDE
    if profile not in runner.CLAUDE_PROFILES:
        raise ValueError("expected Claude Code profile")
    model = runner.profile_model(profile, None)

    if not 1 <= rounds <= c.PLANNING_ROUNDS:
        raise ValueError(f"轮数应在 1 至 {c.PLANNING_ROUNDS} 之间")
    workflow.validate()
    base = panel.resolve(operator)
    name = base["operator"]
    plan = dict(
        operator=name,
        operator_workflow=workflow.identity(),
        rounds=rounds,
        targets=panel.targets(base),
        profile=profile,
        model=model,
        runtime=runner.runtime_config(profile),
        host=device.host,
        remote_root=str(device.checkout),
        controller=c.tree_hash(PROJECT / "src/open_science"),
    )
    if dry_run:
        return plan
    if not output:
        raise ValueError("请指定独立的 --output 目录")
    runner.preflight(profile)
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "generation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "manifest.json"
        if manifest.exists():
            state = State(
                root / "initial",
                read(manifest)["initial"],
                model,
                rounds=rounds,
            )
            state.check()
        else:
            if any(p.name != "generation.lock" for p in root.iterdir()):
                raise ValueError("请选择独立实验目录")
            state = replace(
                freeze(root / "initial", model, profile=profile),
                rounds=rounds,
            )
        once(manifest, dict(plan, initial=state.id))
        result = pool.execute_one(root / "operators" / name, name, device, state, None)
        return {k: v for k, v in result.items() if k != "rows"}
