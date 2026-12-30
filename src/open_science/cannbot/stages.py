"""Make one stage input and run an isolated, metered CLI process."""

import json
import shlex
import sys
from pathlib import Path

from open_science.ascendc.contract import (
    ROOT,
    SOURCE_SUFFIXES,
    cases,
    entry,
    fingerprint,
    load_json,
    profile,
)
from open_science.cannbot import exposure
from open_science.cannbot.search import compact, focus, prevention
from open_science.core.contracts import ResourceUsage
from open_science.core.files import read, save
from open_science.core.protocols.errors import ComponentError
from open_science.harness import runner
from open_science.knowledge.catalog import Catalog


def source_files(project: Path, folder: str) -> list[Path]:
    return sorted(
        path
        for path in (project / folder).rglob("*")
        if path.is_file() and path.suffix.lower() in SOURCE_SUFFIXES
    )


def project_source(project: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for folder in ("op_host", "op_kernel")
        for path in source_files(project, folder)
    )


def planning_contract(project: Path, profile: str, operator=None, root=ROOT) -> dict:
    return Catalog(root / "knowledge").planning(
        project_source(project), profile, operator
    )


def agent_contract(operator, project):
    row = entry(operator)
    meta = read(project / "cannbench.json")
    keys = ("case_id", "input_shape", "dtype", "attrs")
    return {
        "local_case": meta["case_id"],
        "schema": meta["schema"],
        "public_shapes": [{k: case.get(k) for k in keys} for case in cases(row)],
        "editable": ["op_kernel/"],
        "read_only": ["op_host/"],
        "rule": "对本地用例计算静态工作量，逐路径证明全部合法形状、类型和参数仍正确。禁止按用例特判。",
    }


def generation_hints(operator, action):
    state = action["agent_state"]
    return state.hints(
        operator,
        action["stage"],
        action["family"],
        action.get("diagnosis", {}).get("priorities", {}).get("routes", []),
        " ".join(
            str(x.get(k, ""))[:240]
            for x in action.get("reflections", [])[-2:]
            for k in ("diagnostic", "mechanism", "next_check")
        )
        + " "
        + " ".join(
            str((action.get("experiment") or {}).get(key, ""))[:900]
            for key in ("kinds", "changes", "optimization")
        ),
        history=action.get("reflections", []),
        diagnostic=action.get("compiler_diagnostic", ""),
    )


def stage_input(operator, action, folder, sdk_roots=()):
    project = action["project"]
    state = action.get("agent_state")
    root = state.root if state else ROOT
    runs = folder / "optimization_runs"
    runs.mkdir(parents=True, exist_ok=True)
    device = folder / "hardware/device_0.json"
    payload = dict(
        operator=operator,
        stage=action["stage"],
        version=action["version"],
        project=str(project),
        cannbench=agent_contract(operator, project),
    )
    if action.get("validation_feedback"):
        payload["validation_feedback"] = action["validation_feedback"]
    payload["reflections"] = action.get("reflections", [])
    if state:
        payload["generation"] = action.get("generation_hints") or generation_hints(
            operator, action
        )

    if action["stage"] == "planning":
        ctx = action.get("performance_context", {})
        payload["case_ids"] = [
            x["case"] for x in ctx.get("current_best", {}).get("panel", [])
        ] or [payload["cannbench"]["local_case"]]
        if report := action.get("diagnosis"):
            payload["search"] = report["priorities"]
            payload["bottleneck_report"] = str(folder / "bottleneck.json")
            payload["performance_report"] = str(folder / "performance_context.json")
            payload["bottleneck"] = {
                k: report[k]
                for k in (
                    "overview",
                    "hypotheses",
                    "history",
                    "shape_sensitivity",
                    "static_cost",
                )
            }
            payload["bottleneck"]["statistics"] = [
                dict(
                    case=r["case"],
                    initial_us=r["initial"]["elapsed_us"],
                    current=r["current"],
                    delta_pct=r["delta_pct"],
                    logical_gb_s=r["logical_gb_s"],
                    effective_gflops=r["effective_gflops"],
                    reference_speedup=r["reference_speedup"],
                    elapsed_over_hw=r["elapsed_over_hw"],
                    estimated_reference=r["estimated_reference"],
                )
                for r in report["cases"]
            ]
        elif ctx:
            payload["search"] = focus(ctx, payload["reflections"])
        precision = read(project / "precision/precision.json")
        chip = profile(read(device))
        row = entry(operator)
        inputs = precision["input_metadata"]
        payload.update(
            {
                "op": dict(
                    function=row["function"],
                    parameters=[arg["name"] for arg in inputs],
                    inputs=inputs,
                    init_args=[],
                    output_shape=precision["output_shape"],
                    output_dtype=precision["output_dtype"],
                ),
                "host_files": [str(path) for path in source_files(project, "op_host")],
                "kernel_files": [
                    str(path) for path in source_files(project, "op_kernel")
                ],
                "device": str(device),
                "previous_designs": action.get("previous_designs", []),
                "performance_context": action.get("performance_context", {}),
                "architecture_profile": chip,
                "source_fingerprint": fingerprint(project),
                "knowledge_contract": planning_contract(project, chip, operator, root),
                "memory_context": action.get("checks", []),
                "strategy_output_contract": {
                    "planning_fields": [
                        "source_fingerprint",
                        "pattern",
                        "engine",
                        "available_cores",
                        "used_cores",
                        "shape_model",
                        "task_mapping",
                        "parameters",
                        "buffers",
                        "transfers",
                        "compute",
                        "work",
                        "proofs",
                    ],
                    "patterns": [
                        "elementwise",
                        "prefix_scan",
                        "reduction",
                        "norm_softmax",
                        "window_pooling",
                        "scatter_transposed",
                        "existing_cube",
                        "fused_network",
                        "indexing",
                        "layout",
                        "sorting",
                        "sparse",
                        "sequence",
                        "other",
                    ],
                    "engines": ["aiv", "aic", "mixed"],
                    "text_array_fields": [
                        "shape_model",
                        "parameters",
                        "buffers",
                        "transfers",
                        "compute",
                        "proofs",
                    ],
                    "work_keys": [
                        "gm_bytes",
                        "dma_bursts",
                        "vector_repeat_blocks",
                        "cube_ops",
                        "scalar_iterations",
                        "task_lifecycles",
                        "state_initializations",
                        "sync_events",
                        "writeback_bursts",
                    ],
                    "optional_planning_fields": ["impact"],
                    "proposal_version": 3,
                    "optional_proposal_fields": ["continue_from"]
                    if payload.get("search", {}).get("branch")
                    else [],
                    "proposal_fields": [
                        "version",
                        "observations",
                        "alternatives",
                        "choice",
                        "reason",
                        "next_check",
                        "design",
                        "experiment",
                    ],
                },
                "output": str(project / "strategy/proposal.json"),
                "planning_output": str(project / "strategy/planning.json"),
            }
        )
        feedback = runs / f"{operator}.replan-feedback.json"
        if feedback.is_file():
            payload["replan_feedback"] = load_json(feedback)
    else:
        parent = project if action["stage"] == "implementation" else action["parent"]
        child = action.get("child", project)

        catalog = Catalog(root / "knowledge")
        refs = catalog.implementation(
            profile(read(device)),
            repair=action["stage"] == "compile_fix",
            operator=operator,
            source=project_source(
                child if action["stage"] == "compile_fix" else parent
            ),
        )
        payload.update(
            prevention=prevention(payload["reflections"]),
            experiment=action.get("experiment"),
            branch=action.get("branch"),
            parent=str(parent),
            child=str(child),
            strategy=str(parent / "strategy/strategy.json"),
            planning=str(parent / "strategy/planning.json"),
            implementation=str(child / "strategy/implementation.json"),
            architecture_profile=profile(read(device)),
            sdk_include_roots=[str(p) for p in sdk_roots],
            knowledge=refs,
            knowledge_route=catalog.route(operator),
        )
    if state:
        exposure.attach(root, payload)
    compact(payload)
    path = (
        runs
        / f"{operator}.stages"
        / f"v{action['version']}.{action['stage']}.input.json"
    )
    return path, payload


def prompt(path, action):
    state = action.get("agent_state")
    root = state.root if state else ROOT
    base = root / "prompts"
    stage = action["stage"]
    if stage not in ("planning", "implementation", "compile_fix"):
        raise ValueError(f"unsupported agent stage: {stage}")
    return "\n\n".join(
        [
            f"阶段输入文件为 {path}。遵守 {root / 'AGENTS.md'}。",
            (base / "common.md").read_text(encoding="utf-8").strip(),
            (base / f"{stage}.md").read_text(encoding="utf-8").strip(),
        ]
    )


def agent(folder, name, action, *, detail=None, sdk_roots=()):
    stage = action["stage"]
    skill = "kernel-strategy" if stage == "planning" else "kernel-implementation"
    state = action.get("agent_state")
    skill_root = (state.root if state else ROOT) / "skills" / skill
    if stage == "compile_fix" and detail:
        diagnostic = next(
            (line for line in detail.get("log_tail", []) if "error:" in line.lower()),
            detail.get("reason") or detail.get("message") or "",
        )
        action = dict(action, compiler_diagnostic=str(diagnostic)[:1024])
    path, payload = stage_input(name, action, folder, sdk_roots)
    from .workflow import Attempt, enabled

    if enabled(state):
        payload["cannbot"] = Attempt(folder).envelope(stage)
    payload["skill"] = str(skill_root / "SKILL.md")
    if detail is not None:
        payload["failure"] = detail
    if stage == "planning":
        payload["validation_commands"] = [
            shlex.join(
                [
                    sys.executable,
                    "-I",
                    str(skill_root / "scripts/validate_proposal.py"),
                    "--project-dir",
                    str(action["project"]),
                    "--cases",
                    *map(str, payload["case_ids"]),
                ]
            )
        ]
        writable = action["project"] / "strategy"
    else:
        writable = action.get("child", action["project"])
        payload["validation_commands"] = [
            shlex.join(
                [
                    sys.executable,
                    str(skill_root / "scripts/validate_implementation.py"),
                    "--strategy",
                    payload["strategy"],
                    "--implementation",
                    payload["implementation"],
                    "--parent",
                    payload["parent"],
                    "--project-dir",
                    str(writable),
                    "--require-attempts",
                ]
            )
        ]
    review = skill_root / "scripts/review_experience.py"
    if (
        state
        and stage != "planning"
        and review.is_file()
        and any(r["api"] for r in payload["generation"].get("review_steps", []))
    ):
        payload["validation_commands"].insert(
            0, shlex.join([sys.executable, "-I", str(review), str(path)])
        )
    save(path, payload)
    if state:
        exposure.record(folder, path, payload)
    writable.mkdir(exist_ok=True)
    message = (
        prompt(path, action)
        + f" 本阶段技能文件为 {payload['skill']}。"
        + " 当前为 OpenRSI 的本地离线源码阶段。静态校验使用 "
        + shlex.quote(sys.executable)
        + "，设备验证由独立工作进程执行。"
    )
    if stage != "planning":
        message += " 完成前执行输入中 validation_commands 的静态校验，在冻结策略内修正可解决的错误并重新验证。attempt 的 summary 使用一个原始 target 加空格、竖线、空格和变更说明。"
    if "cannbot" in payload:
        message = payload["cannbot"]["prompt"] + "\n" + message
    if stage == "planning" and action.get("validation_feedback"):
        message += " 请根据输入 validation_feedback 重新核验源码并修正方案，补全量化证据，移除无法证明的动作。无确定解时明确提交空策略。"
    log = folder / "optimization_runs" / (stage + ".jsonl")
    with log.open("w") as f:
        code = runner.run(
            state, cwd=writable, message=message, log=f, stage=(action, payload, path)
        ).returncode
    tokens = calls = 0
    for line in log.read_text(errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("type") == "turn.completed":
            usage = record.get("usage", {})
            calls += 1
            tokens += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    used = ResourceUsage(tokens=tokens, llm_calls=calls)
    target = Path(
        payload["output"] if stage == "planning" else payload["implementation"]
    )
    if code or not calls or not target.is_file() or not target.stat().st_size:
        runner.raise_if_config(log, stage, used)
    if code or not calls:
        raise ComponentError(f"Agent {stage} failed, see {log}", usage=used)
    return used
