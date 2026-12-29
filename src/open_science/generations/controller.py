"""One generation produces an Agent candidate. Two generations feed one model cycle."""

import fcntl
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from time import monotonic

from open_science import PROJECT
from open_science.agents.runner import (
    MIXED,
    MODEL,
    check_profile,
    preflight,
    profile_for,
    runtime_config,
    stage_models,
)
from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc.device import Device
from open_science.ascendc.live import Live
from open_science.core.files import read, save
from open_science.experiments.controller import run

from . import methods, schedule, scorecard
from .evaluation import audit, metrics, retrospective
from .evolution import propose
from .state import State, freeze, with_profile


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


def once(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"changed checkpoint: {path}")
    else:
        save(path, obj)


def execute_one(root, name, device, state, inherit):
    start = monotonic()
    state.check()
    done = root / "complete.json"
    if not done.exists():
        resume = (root / "rsi/state.sqlite").is_file()
        summary = root / "summary.json"
        if resume and summary.is_file():
            last = read(summary)
            if last["status"] in ("stopped", "completed") and last["reason"] not in (
                "fixed_rounds",
                "implementation_blocked",
            ):
                resume = False
        if root.exists() and not resume:
            # Preserve partial preparations instead of overlaying a failed starter.
            backup = root.with_name(name + ".partial")
            i = 0
            while backup.exists():
                i += 1
                backup = root.with_name(f"{name}.partial.{i}")
            root.rename(backup)
        backend = Live(
            root,
            PROJECT,
            name,
            None,
            device,
            resume=resume,
            agent_state=state,
            inherit=inherit,
        )
        if isinstance(device, Device) and device.host:
            backend.sdk_cache = (
                root.parent.parent
                / "sdk"
                / c.digest(
                    [device.host, device.checkout, backend.sdk, c.device_version()]
                )
            )
            device.sdk(backend.sdk, backend.sdk_cache)
        run(backend, resume=resume)
    result = audit(root, name, state, inherit)
    state.check()
    if done.exists():
        result["seconds"] = read(done)["seconds"]
    else:
        result["seconds"] = round(monotonic() - start, 3)
    once(done, result)
    return result


def batch(root, names, device, state, prior=None):
    root.mkdir(parents=True, exist_ok=True)
    progress = {}
    results = {}

    def task(name):
        inherit = None
        if prior:
            path = prior / name
            inherit = read(path / "winner.json")
            if c.digest(inherit) != read(path / "complete.json")["winner"]:
                raise ValueError("inherited archive changed")
        return execute_one(root / name, name, device, state, inherit)

    # Keep one lane per primary card. Split panels acquire their other card only
    # during its worker calls, never while holding a second physical device.
    lanes = {}
    for name in names:
        progress[name] = dict(status="queued")
        card = panel.targets(panel.resolve(name))[0]["physical_npu"]
        lanes.setdefault(card, []).append(name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {}

        def submit(card):
            if lanes[card]:
                name = lanes[card].pop(0)
                pending[pool.submit(task, name)] = (card, name)
                progress[name] = dict(status="running", card=card)

        for card in lanes:
            submit(card)
        save(root / "progress.json", progress)
        while pending:
            future = next(as_completed(pending))
            card, name = pending.pop(future)
            try:
                result = future.result()
                results[name] = result
                progress[name] = dict(
                    status="done",
                    card=card,
                    speedup=result["speedup"],
                    run=result["run"],
                )
            except Exception as exc:
                progress[name] = dict(status="blocked", card=card, reason=str(exc))
            submit(card)
            save(root / "progress.json", progress)
    if set(results) != set(names):
        raise RuntimeError(f"incomplete batch, see {root / 'progress.json'}")
    return {name: results[name] for name in names}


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
    results = batch(root / "operators", names, device, state, prior)
    return finish(root, state, names, incumbent, previous, reference, results)


def finish(
    root,
    state,
    names,
    incumbent,
    previous,
    reference,
    results,
    *,
    archived_lessons=None,
):
    if set(results) != set(names) or any(
        sum(not row["repair"] for row in results[n]["rows"]) != state.rounds
        or any(row["operator"] != n for row in results[n]["rows"])
        for n in names
    ):
        raise RuntimeError("incomplete operator histories")
    stats = metrics(results)
    if stats["rounds"] != len(names) * state.rounds:
        raise RuntimeError("generation incomplete")
    rows = [r for n in names for r in results[n]["rows"]]
    once(root / "analysis.json", dict(metrics=stats, reflections=rows))
    once(
        root / "scorecard.json",
        scorecard.report(results, stats, stage_models(profile_for(state), state.model)),
    )
    verdict = retrospective(results, previous, reference)
    selected = incumbent if verdict["accept"] is False else state
    once(
        root / "assessment.json",
        dict(verdict, evaluated=state.id, selected=selected.id),
    )
    evaluated_lessons = read(state.root / "knowledge/lessons.json")
    config_errors = [
        dict(id=row["id"], operator=row["operator"], reason=row["diagnostic"])
        for row in rows
        if row.get("failure_type") == "agent_config"
    ]
    if config_errors:
        once(root / "agent_config_errors.json", dict(errors=config_errors))
    evidence = [r for r in rows if r.get("failure_type") != "agent_config"]
    review = methods.review(evaluated_lessons, evidence)
    once(root / "method_review.json", review)
    lessons = (
        propose(root, selected, evidence)
        if archived_lessons is None
        else archived_lessons
    )
    proposal = freeze(
        root / "candidate", selected.model, selected, evidence, lessons, evidence=state
    )
    once(
        root / "proposal.json",
        dict(
            parent=selected.id,
            candidate=proposal.id,
            status="pending_next_generation",
            training=c.digest(rows),
            training_operators=list(names),
            training_rounds=stats["rounds"],
        ),
    )
    record = dict(
        verdict,
        evaluated=state.id,
        incumbent=incumbent.id,
        selected=selected.id,
        next_candidate=proposal.id,
        winners={n: r["winner"] for n, r in results.items()},
    )
    once(root / "decision.json", record)
    return record


def conduct(root, device, model, cycles, recover_from=None, *, profile=None):
    if not model or not model.strip() or cycles < 1:
        raise ValueError("代际运行需要明确的模型名和正整数目标代数")
    check_profile(profile, model)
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
        source=str(source),
        agent=state.id,
        model=state.model,
        rounds=rounds,
        operators=len(names),
        total=layout["planning_rounds"],
        cards=layout["physical_cards"],
    )
    selected = profile or profile_for(state)
    if selected:
        plan["profile"] = selected
    model = MODEL if profile and profile not in MIXED else state.model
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
        if profile and profile != profile_for(state):
            state = with_profile(state, root / "agent", profile)
            plan.update(source_agent=plan["agent"], agent=state.id)
        folder = root / "generation_001"
        once(
            folder / "input.json",
            dict(state=state.id, operators=names, previous=str(prior), rounds=rounds),
        )
        results = batch(folder / "operators", names, device, state, prior)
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
