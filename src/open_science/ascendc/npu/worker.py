"""Standalone device process. Run inside the activated AscendC checkout.

Only JSON requests cross the device boundary. Files are restricted to existing
kernel sources. The controller owns the shared device lock and command protocol.
"""

import base64
import contextlib
import fcntl
import json
import re
import sys

from .. import contract as local
from .. import workspace
from . import hardware, stage, timing
from .failure import category, environment_failure, failure, write_failure_replan


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def update_sources(project, changes, suffixes):
    base = project / "op_kernel"
    check(
        not base.is_symlink() and not any(p.is_symlink() for p in base.rglob("*")),
        "symlink",
    )
    allowed = {
        p.relative_to(project).as_posix(): p
        for p in base.rglob("*")
        if p.is_file() and p.suffix in suffixes
    }
    check(set(changes) <= allowed.keys(), "out-of-scope kernel change")
    for name, encoded in changes.items():
        path = allowed[name]
        check(path.stat().st_nlink == 1, "hardlinked source")
        path.write_bytes(base64.b64decode(encoded, validate=True))


def probe(request):
    stage.LOCK.parent.mkdir(parents=True, exist_ok=True)
    with stage.LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if "logical_device" in request:
            hardware.bind_device(request["logical_device"])
        else:
            hardware.bind_operator(request["operator"])
        runtime = hardware.detect(request["baseline"])
        hw = hardware.probe(0, soc=runtime["soc"])
    runtime["identity"] = hw["identity"]
    return local.spec(
        local.entry(request["operator"]), request["case"], runtime, request["provider"]
    ), hw


def accepted(project):
    return (
        timing.latency(project) is not None
        and local.read(project / "performance/latency.json")["accepted"] is True
    )


def validate(req, directory, meta, *, session=None):
    name, version = req["operator"], req["version"]
    check(type(version) is int and 0 <= version <= local.PLANNING_ROUNDS, "version")
    check(
        local.digest(meta) == req["measurement_id"],
        "device, host, runtime or test data changed",
    )
    seed = directory / f"{name}_0"
    if req.get("seed_changes"):
        check(req["baseline"], "only frozen verification may use a V0 seed")
        if not seed.exists():
            local.prepare(seed, meta)
            update_sources(seed, req["seed_changes"], local.SOURCE_SUFFIXES)
            ws = local.read(seed / "workspace.json")
            local.write(
                seed / "workspace.json", dict(ws, source_fingerprint=req["base"])
            )
        check(
            local.digest(local.read(seed / "cannbench.json")) == req["measurement_id"],
            "changed V0 task",
        )
    else:
        local.prepare(seed, meta)
    local.check_plugin(seed, meta)
    check(local.fingerprint(seed) == req["base"], "wrong device baseline")
    project = directory / f"{name}_{version}"
    if version:
        parent = directory / f"{name}_{version - 1}"
        check(
            accepted(parent) and local.fingerprint(parent) == req["parent"],
            "unverified parent",
        )
        check(
            local.digest(local.read(parent / "cannbench.json")) == local.digest(meta),
            "parent task changed",
        )
        if project.exists():
            # A rejected sibling can occupy the next version slot. Keep its
            # evidence, but never move an accepted or unverified measurement.
            if timing.latency(project):
                check(
                    local.read(project / "performance/latency.json")["accepted"]
                    is False
                    and local.digest(local.read(project / "cannbench.json"))
                    == local.digest(meta),
                    "refusing to overwrite an accepted child",
                )
            archived = directory / "archives" / req["operation"] / project.name
            archived.parent.mkdir(parents=True, exist_ok=True)
            project.rename(archived)
        if req.get("verify_only"):
            # A held-out evaluation replays a previously frozen patch on its own seed.
            check(version == 1, "independent validation must start at seed")
            import shutil

            project.mkdir()
            for folder in ("op_host", "op_kernel"):
                shutil.copytree(seed / folder, project / folder)
            ws = local.read(seed / "workspace.json")
            ws.update(
                version=1,
                parent_version=0,
                status="PREPARED",
                precision=None,
                performance=None,
            )
            local.write(project / "workspace.json", ws)
            local.write(project / "cannbench.json", meta)
        else:
            for filename in ("planning", "strategy"):
                local.write(parent / f"strategy/{filename}.json", req[filename])
            check(workspace.strategy_ok(parent), "invalid frozen plan")
            workspace.prepare_child(parent, project, name)
        update_sources(project, req["changes"], local.SOURCE_SUFFIXES)
        if not req.get("verify_only"):
            local.write(project / "strategy/implementation.json", req["implementation"])
            check(
                workspace.implementation_ok(parent, project),
                "implementation does not match strategy",
            )
    else:
        check(not req.get("changes"), "seed must be unchanged")
    local.check_plugin(project, meta)
    check(local.fingerprint(project) == req["fingerprint"], "candidate source mismatch")

    return run_stages(req, project, session, ("precision", "performance"))


def run_stages(req, project, session, phases):
    for phase, valid in (
        ("precision", stage.precision_ok),
        ("performance", timing.latency),
    ):
        if phase not in phases:
            continue
        for attempt in (1, 2):
            if valid(project):
                break
            code = (
                stage.run(phase, project, attempt)
                if session is None
                else stage.run(phase, project, attempt, session)
            )
            if code == 0 and valid(project):
                break
            status = local.read(project / "workspace.json")["status"]
            if (
                phase == "precision"
                and status in ("PRECISION_FAILED", "BUILD_FAILED")
                and not environment_failure(project)
            ):
                detail = failure(project)
                kind = category(dict(failure=status.lower(), detail=detail))
                if kind != status.lower():
                    return dict(failure=kind, detail=detail, path=str(project))
                write_failure_replan(project)
                return dict(
                    failure=status.lower(),
                    detail=detail,
                    path=str(project),
                    feedback=local.read(project / "strategy/replan.json"),
                )
            if attempt == 2:
                reason = (
                    "performance_failed"
                    if phase == "performance"
                    else "environment_failed"
                )
                return dict(failure=reason, detail=failure(project), path=str(project))
    if "performance" not in phases:
        check(stage.precision_ok(project), "missing panel precision")
        return dict(passed=True)
    check(
        timing.latency(project) and local.fingerprint(project) == req["fingerprint"],
        "invalid device evidence",
    )
    samples = [
        {
            file: base64.b64encode(
                (project / "performance/samples" / str(i) / file).read_bytes()
            ).decode()
            for file in ("kernel_details.csv", "api_statistic.csv")
        }
        for i in range(5)
    ]
    return dict(
        precision=local.read(project / "precision/precision.json"),
        command_pass=local.read(project / "precision/command_pass.json"),
        latency=local.read(project / "performance/latency.json"),
        samples=samples,
        path=str(project),
    )


def evaluate_group(req, directory, meta, session):
    # Each operation has a private parent and child, so a rejected sibling
    # never becomes a device-side prior. Only OpenRSI selects the whole panel.
    token = req["panel_operation"]
    check(re.fullmatch("[a-f0-9]{64}", token), "invalid panel operation")
    v = req["version"]
    check(type(v) is int and 1 <= v <= local.PLANNING_ROUNDS, "panel version")
    name = req["operator"]
    group = req["group"]
    check(
        group
        == [s for s in req["targets"] if s["logical_device"] == req["logical_device"]]
        and len({s["case"] for s in req["targets"]}) == 5,
        "panel group",
    )
    projects = []
    for spec in group:
        case = spec["case"]
        m = local.spec(local.entry(name), case, meta["runtime"], req["provider"])
        check(local.digest(m) == spec["measurement_id"], "panel environment changed")
        folder = directory / "panel" / token / f"case_{case}"
        parent = folder / f"{name}_{v - 1}"
        project = folder / f"{name}_{v}"
        if not parent.exists():
            local.prepare(parent, m)
            update_sources(parent, req["parent_changes"], local.SOURCE_SUFFIXES)
            ws = local.read(parent / "workspace.json")
            local.write(
                parent / "workspace.json",
                dict(ws, version=v - 1, source_fingerprint=req["parent"]),
            )
        local.check_plugin(parent, m)
        check(local.fingerprint(parent) == req["parent"], "wrong panel parent")
        if not project.exists():
            for key in ("strategy", "planning"):
                local.write(parent / f"strategy/{key}.json", req[key])
            check(workspace.strategy_ok(parent), "invalid panel plan")
            workspace.prepare_child(parent, project, name)
            update_sources(project, req["changes"], local.SOURCE_SUFFIXES)
            local.write(project / "strategy/implementation.json", req["implementation"])
            local.write(project / "panel.json", dict(operation=token, case=case))
        check(
            workspace.implementation_ok(parent, project), "invalid panel implementation"
        )
        check(
            local.digest(local.read(project / "cannbench.json"))
            == spec["measurement_id"]
            and local.fingerprint(project) == req["fingerprint"],
            "panel candidate changed",
        )
        if req.get("reuse_panel"):
            check(
                req["phase"] == "performance" and token == req["reuse_panel"],
                "invalid confirmation",
            )
            first = project / "first_performance"
            if not first.exists():
                check(timing.latency(project), "missing first timing")
                (project / "performance").rename(first)
        projects.append((case, project))
    phases = {
        "both": ("precision", "performance"),
        "precision": ("precision",),
        "performance": ("performance",),
    }[req["phase"]]
    results = []
    for phase in phases:
        if phase == "performance":
            check(
                all(stage.precision_ok(p) for _, p in projects),
                "panel precision incomplete",
            )
        for case, project in projects:
            result = run_stages(req, project, session, (phase,))
            if result.get("failure"):
                return dict(result, failed_case=case)
            if phase == "performance":
                results.append(result)
    if results and req.get("diagnostic_case") is not None:
        for (case, project), result in zip(projects, results, strict=True):
            if case == req["diagnostic_case"]:
                result["diagnostic"] = diagnose(project, session, req, case)
    return dict(results=results)


def diagnose(project, session, req, case):
    # Official timing has completed. This separate command cannot change its verdict.
    try:
        if stage.run("diagnostic", project, 1, session) != 0:
            return dict(status="failed")
        data = (project / "diagnostic/kernel_details.csv").read_bytes()
        if len(data) > 1024 * 1024:
            return dict(status="oversize")
        return dict(
            status="captured",
            case=case,
            source=req["fingerprint"],
            measurement_id=local.digest(local.read(project / "cannbench.json")),
            sha256=local.sha(data),
            csv=base64.b64encode(data).decode(),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return dict(status="failed", error=type(exc).__name__)


def main(req):
    # Shared global lease excludes ordinary single-device commands. The physical
    # card lock is also used by the standalone official baseline collector.
    if "group" not in req or req["action"] == "lookup":
        return handle(req)
    original = stage.LOCK
    original.parent.mkdir(parents=True, exist_ok=True)
    with original.open("a+") as shared:
        fcntl.flock(shared, fcntl.LOCK_SH)
        card = hardware.device_identity(req["logical_device"])["physical_npu"]
        check(
            all(s["physical_npu"] == card for s in req["group"]),
            "wrong physical device",
        )
        stage.LOCK = original.with_name(f"device_validation.npu{card}.lock")
        try:
            return handle(req)
        finally:
            stage.LOCK = original


def handle(req):
    check(req["action"] in ("probe", "lookup", "evaluate"), "unknown device action")
    check(
        re.fullmatch(r"[A-Za-z0-9_]+", req["operator"]) and type(req["case"]) is int,
        "task",
    )
    if req["action"] == "probe":
        meta, hw = probe(req)
        return dict(
            device_version=local.device_version(),
            meta_json=json.dumps(meta),
            hardware=hw,
            measurement_id=local.digest(meta),
            sdk=str(hardware.sdk_root()),
        )
    check(
        re.fullmatch("[a-f0-9]{32}", req["run"])
        and re.fullmatch("[a-f0-9]{64}", req["operation"]),
        "invalid operation",
    )
    directory = local.BASE / "openrsi" / req["run"] / f"case_{req['case']}"
    path = directory / "receipts" / (req["operation"] + ".json")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "optimization.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            old = local.read(path)
            check(
                old["request"] == req["request"],
                "operation already bound to another request",
            )
            return old["response"]
        if req["action"] == "lookup":
            return None
        check(
            local.digest({k: v for k, v in req.items() if k != "request"})
            == req["request"],
            "request digest",
        )
        meta, hw = probe(req)
        local.write(directory / "hardware/device_0.json", hw)
        with stage.Session() as session:
            if "group" in req:
                result = evaluate_group(req, directory, meta, session)
            else:
                result = validate(req, directory, meta, session=session)
        local.write(path, dict(request=req["request"], response=result))
        if "group" in req and (req["phase"] != "precision" or result.get("failure")):
            # Never evict intermediate inputs between the two cross-card phases.
            if (
                req["phase"] == "both"
                and "initial_us" in req
                and not result.get("failure")
                and local.panel_gate(
                    req["parent_us"],
                    [r["latency"]["elapsed_us"] for r in result["results"]],
                    req["initial_us"],
                )
                == "confirm"
            ):
                return result
            scope = directory / "panel" / req["panel_operation"]
            for tmp in scope.glob("case_*/*/precision/inputs.pt"):
                tmp.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        result = main(json.load(sys.stdin))
    print("OPENRSI_RESULT=" + json.dumps(result, allow_nan=False))
