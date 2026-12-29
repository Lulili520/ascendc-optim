"""Five plans per operator, two complete Agent generations per model update."""

import os
import subprocess
import sys
from pathlib import Path

from open_science import PROJECT
from open_science.ascendc.contract import PLANNING_ROUNDS, digest
from open_science.core.files import read, save
from open_science.harness.runner import PLANNER
from open_science.model_rsi import state

ROUNDS = 5
AGENTS_PER_MODEL = 2


def archive_rounds(manifest):
    """Legacy full generations used the standalone operator budget."""
    layout = manifest["layout"]
    count = layout["rounds"]
    if (
        count not in (ROUNDS, PLANNING_ROUNDS)
        or layout["planning_rounds"] != 60 * count
    ):
        raise ValueError("invalid full generation budget")
    return count


def cycle_dir(root, completed):
    return root / "model_rsi" / f"cycle_{completed // AGENTS_PER_MODEL - 1:03d}"


def model_step(root, completed, parent):
    """Block at the pair boundary until the model cycle finishes or needs more data."""
    if completed < AGENTS_PER_MODEL or completed % AGENTS_PER_MODEL:
        raise ValueError("incomplete Agent pair")
    sources = [
        root / f"generation_{i:03d}"
        for i in range(completed - AGENTS_PER_MODEL, completed)
    ]
    work = cycle_dir(root, completed)
    output = work / "adapter"
    done = work / "result.json"
    inputs = dict(
        decisions={p.name: digest(read(p / "decision.json")) for p in sources},
        parent=state.alias(parent) if parent else None,
    )
    if done.exists():
        record = read(done)
        if record["inputs"] != inputs:
            raise ValueError("model cycle inputs changed")
        if record["status"] == "waiting_for_data" and not output.exists():
            return record
        if record["status"] != "candidate" or not output.exists():
            raise ValueError("invalid model cycle receipt")
    if not output.exists():
        # Keep training allocations out of the long-lived experiment controller.
        cmd = [
            sys.executable,
            "-B",
            str(PROJECT / "run.py"),
            "model-cycle",
            *map(str, sources),
            "--work",
            str(work),
            "--execute",
            "--train",
            "--output",
            str(output),
        ]
        if parent:
            cmd.extend(["--parent", str(parent)])
        if (work / "adapter.checkpoints/latest.json").is_file():
            cmd.append("--resume")
        subprocess.run(cmd, check=True, stdout=sys.stderr)
    if output.exists():
        # An interruption after atomic adapter publication must not retrain it.
        model = state.verify(output, state.base_identity(state.BASE, full=False))
        approved = read(work / "approved/manifest.json")
        if (
            model["dataset"] != approved["id"]
            or {Path(a["path"]).name: a["decision"] for a in approved["archives"]}
            != inputs["decisions"]
            or model["parent"]
            != (read(parent / "model-state.json")["id"] if parent else None)
        ):
            raise ValueError("model candidate does not match generation pair")
        status = "candidate"
    else:
        report = read(work / "progress.json")
        if report.get("training", {}).get("mode") != "waiting_for_data" and report.get(
            "review", {}
        ).get("status") not in ("no_approved_samples", "no_eligible_samples"):
            raise RuntimeError("model cycle did not complete")
        status = "waiting_for_data"
    record = dict(
        inputs=inputs,
        status=status,
        work=str(work),
        adapter=state.alias(output) if status == "candidate" else None,
    )
    if done.exists():
        if read(done) != record:
            raise ValueError("model candidate changed")
    else:
        save(done, record)
    return record


def initial_parent(profile):
    folder = os.environ.get("OPENRSI_PLANNER_ADAPTER")
    return Path(folder).resolve() if profile == PLANNER and folder else None
