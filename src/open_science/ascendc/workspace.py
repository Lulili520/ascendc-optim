"""Create isolated candidates and enforce the same frozen plan on both hosts."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from .contract import ROOT, digest, check_plugin, fingerprint, load_json, now


def strategy_ok(project: Path) -> bool:
    strategy = load_json(project / "strategy/strategy.json")
    if not strategy or "strategy" not in strategy:
        return False
    commands = [
        [
            sys.executable,
            str(ROOT / "skills/kernel-strategy/scripts/validate_strategy.py"),
            "--strategy",
            str(project / "strategy/strategy.json"),
            "--project-dir",
            str(project),
        ]
    ]
    if strategy["strategy"] is not None:
        commands.insert(
            0,
            [
                sys.executable,
                str(ROOT / "skills/kernel-strategy/scripts/validate_planning.py"),
                "--planning",
                str(project / "strategy/planning.json"),
                "--project-dir",
                str(project),
            ],
        )
    return all(
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ).returncode
        == 0
        for command in commands
    )


def strategy_value(project: Path) -> dict | None | object:
    report = load_json(project / "strategy/strategy.json")
    if report is None or "strategy" not in report:
        return ...
    return report["strategy"]


def implementation_ok(parent: Path, child: Path) -> bool:
    meta = load_json(parent / "cannbench.json")
    if not meta or digest(meta) != digest(load_json(child / "cannbench.json")):
        return False
    try:
        check_plugin(child, meta)
    except (ValueError, OSError):
        return False
    result = subprocess.run(
        [
            sys.executable,
            str(
                ROOT / "skills/kernel-implementation/scripts/validate_implementation.py"
            ),
            "--strategy",
            str(parent / "strategy/strategy.json"),
            "--implementation",
            str(child / "strategy/implementation.json"),
            "--parent",
            str(parent),
            "--project-dir",
            str(child),
            "--require-attempts",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return result.returncode == 0


def initial_implementation(strategy: dict) -> dict:
    value = strategy["strategy"]
    files = sorted({target.split("::", 1)[0] for target in value["targets"]})
    return {
        "strategy_kinds": value["kinds"],
        "summary": ["待实施。"],
        "modified_files": files,
        "attempts": [
            {
                "attempt": 1,
                "kind": "initial",
                "trigger": None,
                "summary": "待实施。",
                "modified_files": files,
            }
        ],
    }


def prepare_child(parent: Path, child: Path, operator: str) -> None:
    if child.exists():
        raise RuntimeError(f"child already exists: {child}")
    strategy = load_json(parent / "strategy/strategy.json")
    if not strategy or strategy.get("strategy") is None:
        raise RuntimeError("parent strategy missing")
    shutil.copytree(
        parent,
        child,
        symlinks=True,
        ignore=shutil.ignore_patterns(
            "precision",
            "performance",
            "bottleneck",
            "strategy",
            "workspace.json",
            "build",
            "build_out",
            "CMakeFiles",
            "*.log",
        ),
    )
    (child / "strategy").mkdir()
    shutil.copy2(parent / "strategy/strategy.json", child / "strategy/strategy.json")
    (child / "strategy/implementation.json").write_text(
        json.dumps(initial_implementation(strategy), ensure_ascii=False, indent=2)
        + "\n"
    )
    parent_ws = load_json(parent / "workspace.json") or {}
    version = int(child.name.rsplit("_", 1)[1])
    workspace = {
        "operator": operator,
        "version": version,
        "source_project": parent_ws.get("source_project"),
        "parent_version": version - 1,
        "vendor": parent_ws.get("vendor"),
        "status": "PREPARED",
        "source_fingerprint": fingerprint(child),
        "precision": None,
        "performance": None,
        "strategy": {"status": "IMPLEMENTING", "result": "strategy/strategy.json"},
        "updated_at": now(),
    }
    (child / "workspace.json").write_text(
        json.dumps(workspace, ensure_ascii=False, indent=2) + "\n"
    )
