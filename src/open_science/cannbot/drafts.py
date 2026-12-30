"""Recover planning artifacts only. Device results always come from the live run."""

import json
import runpy
import sqlite3
import subprocess
import sys
from contextlib import closing

from open_science.ascendc import contract as c
from open_science.core.contracts import ResourceUsage
from open_science.core.files import read, save, sha


def project(source, cases, required):
    folder = source / "strategy"
    path = folder / "proposal.json"
    if not path.exists() and not required:
        return None
    if not path.is_file():
        raise ValueError("missing proposal.json")
    if folder.is_symlink() or path.is_symlink():
        raise ValueError("invalid proposal path")
    doc = read(path)
    validators = runpy.run_path(
        str(c.ROOT / "skills/kernel-strategy/scripts/validate_proposal.py")
    )
    strategy, prediction = validators["project_proposal"](doc, cases)
    if prediction and doc["version"] == 3:
        if not (folder / "planning.json").is_file():
            raise ValueError("missing planning.json")
        validators["validate_effects"](doc, read(folder / "planning.json"))
    save(folder / "strategy.json", strategy)
    if prediction:
        save(folder / "prediction.json", prediction)
    return doc


def diagnostics(source):
    errors = []
    for k in ("planning", "strategy"):
        cmd = [
            sys.executable,
            str(c.ROOT / f"skills/kernel-strategy/scripts/validate_{k}.py"),
            "--" + k,
            str(source / f"strategy/{k}.json"),
            "--project-dir",
            str(source),
        ]
        p = subprocess.run(
            cmd, cwd=c.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if p.returncode:
            errors.append(p.stdout.strip()[-2000:] or f"invalid {k}")
    return errors or ["invalid strategy.json"]


def recover(session, n, source, fp, action):
    base = getattr(session.agent_state, "recovery", None)
    if not base or action["version"] or not session.fixed:
        return None
    old = base / session.name
    attempt = old / "attempts" / str(n)
    if not attempt.is_dir() or (attempt / f"{session.name}_1").exists():
        return None
    pins = [read(path / "pinned.json") for path in (old, session.root)]
    for pin in pins:
        pin.pop("controller")
    if pins[0] != pins[1] or pins[0]["inherited"]:
        return None
    parent = attempt / source.name
    if (
        c.fingerprint(parent) != fp
        or c.digest(read(parent / "cannbench.json")) != session.measurement
    ):
        return None
    fail = c.load_json(attempt / "failure.json") or {}
    if fail.get("failure") == "planning_failed":
        action["validation_feedback"] = diagnostics(parent)
        return None
    if not (attempt / "action.json").exists():
        return None
    prior = read(attempt / "action.json")
    if prior["version"] or prior["repair"] or prior.get("invalid"):
        return None
    token = prior["plan_id"]
    if token and (n or fail.get("detail", {}).get("reason") != "unexpected SDK entry"):
        return None
    if n and (
        any(action["previous_designs"])
        or len(action["previous_designs"]) != n
        or any(r["outcome"] != "no_strategy" for r in action["reflections"])
    ):
        return None
    db = old / "rsi/operations.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute(
            "SELECT id,body FROM operations WHERE status='completed' AND id LIKE ?",
            (f"%/{n}/action/workflow/0/ascend.plan",),
        ).fetchall()
    if len(rows) != 1:
        return None
    op, body = rows[0]
    result = json.loads(body)["result"]
    if (
        result["payload"] != prior
        or read(old / "receipts" / (sha(op.encode()) + ".json")) != result
    ):
        raise ValueError("inconsistent prior planning receipt")
    if token:
        if len(token) != 64 or any(x not in "0123456789abcdef" for x in token):
            raise ValueError("invalid prior plan id")
        plan = read(old / "plans" / (token + ".json"))
        if (
            c.digest(plan) != token
            or plan["source"] != fp
            or plan["version"]
            or plan["repair"]
        ):
            raise ValueError("changed prior plan")
        files = dict(
            strategy=plan["strategy"],
            planning=plan["planning"],
            prediction=plan["experiment"]["prediction"],
        )
    else:
        files = dict(strategy=dict(strategy=None))
    if (parent / "strategy/proposal.json").exists():
        proposal = read(parent / "strategy/proposal.json")
        if c.digest(proposal) != prior.get("proposal_id") or (
            token and plan.get("proposal") != proposal
        ):
            raise ValueError("changed prior proposal")
        files["proposal"] = proposal
    elif session.agent_state:
        return None
    for key, value in files.items():
        if read(parent / f"strategy/{key}.json") != value:
            raise ValueError("changed prior draft")
    for key, value in files.items():
        save(source / f"strategy/{key}.json", value)
    save(
        source.parent / "recovery.json",
        dict(origin=str(attempt), operation=op, plan_id=token, usage=result["usage"]),
    )
    return ResourceUsage.model_validate(result["usage"])
