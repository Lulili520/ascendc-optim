"""Exercise the source, command and device boundaries without an NPU or Codex."""

import base64
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from open_science import PROJECT
from open_science.agents import codex
from open_science.ascendc import contract as loc
from open_science.ascendc import live
from open_science.ascendc.contract import fingerprint
from open_science.ascendc.device import Device
from open_science.ascendc.evaluator import TIMING, verify
from open_science.ascendc.npu import stage as commands
from open_science.ascendc.npu import worker
from open_science.ascendc.patches import diff, replay
from open_science.ascendc.replay import RECORDING, Replay
from open_science.core.files import read, save
from open_science.core.protocols.errors import EvaluationError
from open_science.experiments.controller import run


def test_ssh_config(monkeypatch, tmp_path):
    monkeypatch.delenv("ASCEND_SSH_CONFIG", raising=False)
    default = Device("npu910", tmp_path).prefix
    assert "-F" not in default and "-oBatchMode=yes" in default
    config = str(tmp_path / "ssh config")
    monkeypatch.setenv("ASCEND_SSH_CONFIG", config)
    assert Device("npu910", tmp_path).prefix == ["ssh", "-F", config, *default[1:]]
    assert Device(None, tmp_path).prefix == []
    with pytest.raises(ValueError):
        Device("-oOtherOption", tmp_path)


@pytest.fixture()
def recorded(tmp_path):
    assert (PROJECT / "kernel/CANNBench").is_dir()
    return Replay(tmp_path / "recorded", PROJECT, RECORDING)


def test_recorded(recorded):
    result = run(recorded)
    assert result["best_us"] == 4.30 and result["mode"] == "mock"
    assert result["cost"]["llm_calls"] == 0
    with pytest.raises(ValueError):
        recorded.measure(recorded.seed.model_copy(update={"diff": "change"}), None)


@pytest.mark.parametrize(
    "change", ["case", "precision", "csv", "median", "timing", "source"]
)
def test_invalid_evidence(recorded, change):
    expected, r = recorded.measure(recorded.seed, None)
    if change == "case":
        r["precision"]["case_id"] = 999
    if change == "precision":
        r["command_pass"]["exit_code"] = 1
    if change == "csv":
        r["samples"].pop()
    if change == "median":
        r["latency"]["elapsed_us"] = 0.001
    if change == "timing":
        r["latency"]["timing"]["warmup"] = 0
    if change == "source":
        expected["fingerprint"] = "other"
    with pytest.raises(EvaluationError):
        verify(r, expected, replay=True)


def test_replay_boundaries(recorded, tmp_path):
    a = recorded.starter
    b = tmp_path / "new"
    shutil.copytree(a, b)
    kernel = b / "op_kernel/exp_kernel.cpp"
    kernel.write_text(kernel.read_text() + "\n")
    patch = recorded.seed.model_copy(update={"diff": diff(a, b)})
    assert replay(a, patch, tmp_path / "applied") == fingerprint(b)
    with pytest.raises(ValueError):
        worker.update_sources(b, {"op_kernel/../op_host/exp_plugin.cpp": ""}, {".cpp"})
    with pytest.raises(ValueError):
        replay(
            a,
            patch.model_copy(
                update={"diff": patch.diff.replace("op_kernel/", "op_host/")}
            ),
            tmp_path / "bad",
        )
    (b / "op_host/exp_plugin.cpp").write_text("x")
    with pytest.raises(ValueError):
        diff(a, b)
    kernel.unlink()
    kernel.symlink_to(a / "op_kernel/exp_kernel.cpp")
    with pytest.raises(ValueError):
        fingerprint(b)


class OfflineDevice:
    """Emulate device facts, compiling and profiling only. No network or hardware."""

    def __init__(self, rec, store, monkeypatch):
        self.store = store
        self.steps = []
        self.hardware = {"identity": {"soc": "Ascend910B2"}}
        entry = loc.entry("Exp")
        self.meta = loc.spec(
            entry, 12, {"soc": "Ascend910B2", "device": 0, "timing": TIMING}
        )
        self.digest = loc.digest(self.meta)

        def stage(phase, p, attempt, session=None):
            self.steps.append((p.name, phase))
            f = loc.fingerprint(p)
            if phase == "precision":
                for file in ("inputs.pt", "_C.abi3.so"):
                    (p / "precision").mkdir(exist_ok=True)
                    (p / "precision" / file).write_bytes(b"test")
                report = dict(
                    rec.receipt["precision"],
                    precision_protocol=loc.PRECISION,
                    checker_passed=True,
                    measurement_id=self.digest,
                    source_fingerprint=f,
                    artifacts=loc.artifact_stats(p),
                )
                save(p / "precision/precision.json", report)
                save(
                    p / "precision/command_pass.json",
                    dict(exit_code=0, source_fingerprint=f),
                )
                ws = read(p / "workspace.json")
                ws.update(precision=dict(status="PASS"), source_fingerprint=f)
                save(p / "workspace.json", ws)
            else:
                for i, files in enumerate(rec.receipt["samples"]):
                    for name, content in files.items():
                        path = p / "performance/samples" / str(i) / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(base64.b64decode(content))
                save(
                    p / "performance/latency.json",
                    dict(
                        rec.receipt["latency"],
                        measurement_id=self.digest,
                        source_fingerprint=f,
                        accepted=p.name.endswith("_0"),
                    ),
                )
            return 0

        monkeypatch.setattr(commands, "run", stage)

    def request(self, req):
        if req["action"] == "probe":
            return dict(
                hardware=self.hardware,
                meta_json=json.dumps(self.meta),
                measurement_id=self.digest,
                sdk="/unused",
            )
        return worker.validate(req, self.store, self.meta)


def test_offline_full_boundary(tmp_path, recorded, monkeypatch):
    device = OfflineDevice(recorded, tmp_path / "device", monkeypatch)

    def fake_codex(args, stdout, **kwargs):
        assert args[0] == "codex" and "workspace-write" in args
        parent = Path(args[args.index("-C") + 1])
        save(parent / "strategy.json", {"strategy": None})
        inputs = read(next((tmp_path / "run" / "attempts").rglob("*.input.json")))
        skill = PROJECT / "skills/kernel-strategy/SKILL.md"
        assert skill.is_file() and inputs["skill"] == str(skill)
        assert str(skill) in args[-1]
        assert all(str(skill.parent) in cmd for cmd in inputs["validation_commands"])
        assert len(inputs["cannbench"]["public_shapes"]) == 20
        assert inputs["op"]["inputs"][0]["shape"] == [1000007]
        assert inputs["performance_context"]["current_best"]["elapsed_us"] == 4.30
        assert inputs["performance_context"]["local_case"] == 12
        stdout.write(
            '{"type":"turn.completed","usage":{"input_tokens":3,"output_tokens":2}}\n'
        )
        return SimpleNamespace(returncode=0)

    original = codex.subprocess.run
    monkeypatch.setattr(
        codex.subprocess,
        "run",
        lambda args, **kwargs: (
            fake_codex(args, **kwargs)
            if args[0] == "codex"
            else original(args, **kwargs)
        ),
    )
    backend = live.Live(tmp_path / "run", PROJECT, "Exp", 12, device)
    result = run(backend)
    assert result["reason"] == "fixed_rounds"
    assert result["cost"]["tokens"] == 50
    assert device.steps == [("Exp_0", "precision"), ("Exp_0", "performance")]


def test_frozen_tie(tmp_path, recorded, monkeypatch):
    device = OfflineDevice(recorded, tmp_path / "device", monkeypatch)
    child = tmp_path / "fixture"
    shutil.copytree(recorded.starter, child)
    path = child / "op_kernel/exp_kernel.cpp"
    path.write_text(path.read_text() + "\n")
    patch = recorded.seed.model_copy(update={"diff": diff(recorded.starter, child)})
    backend = live.Live(tmp_path / "run", PROJECT, "Exp", 12, device, frozen=patch)
    result = run(backend)
    assert result["reason"] == "verification_complete"
    assert result["version"] == 0 and len(result["history"]) == 2
    assert len(device.steps) == 4


def test_device_receipt_is_bound_to_request(tmp_path, recorded, monkeypatch):
    device = OfflineDevice(recorded, tmp_path / "device", monkeypatch)
    monkeypatch.setattr(loc, "BASE", tmp_path / "receipts")
    monkeypatch.setattr(worker, "probe", lambda *args: (device.meta, device.hardware))
    req = dict(
        operator="Exp",
        action="evaluate",
        case=12,
        run="1" * 32,
        operation="2" * 64,
        version=0,
        round=0,
        base=fingerprint(recorded.starter),
        fingerprint=fingerprint(recorded.starter),
        measurement_id=device.digest,
    )
    req["request"] = loc.digest(req)
    receipt = worker.main(req)
    assert worker.main(dict(req, action="lookup")) == receipt
    assert worker.main(req) == receipt
    assert len(device.steps) == 2
    with pytest.raises(ValueError):
        worker.main(dict(req, request="other"))


def test_graph_links_fixed_measurement(tmp_path, recorded, monkeypatch):
    from open_science.reporting.knowledge import build

    device = OfflineDevice(recorded, tmp_path / "device", monkeypatch)
    child = tmp_path / "fixture"
    shutil.copytree(recorded.starter, child)
    path = child / "op_kernel/exp_kernel.cpp"
    path.write_text(path.read_text() + "\n")
    patch = recorded.seed.model_copy(update={"diff": diff(recorded.starter, child)})
    root = tmp_path / "example"
    backend = live.Live(root, PROJECT, "Exp", 12, device, frozen=patch)
    run(backend)
    report = build(tmp_path)
    assert report["observations"] == {"tie": 1}
    data = read(tmp_path / "knowledge.json")
    assert {"proposed_on", "outcome", "retained", "tested"} <= {
        e["relation"] for e in data["edges"]
    }
    assert all(
        e[k] in data["nodes"] for e in data["edges"] for k in ("source", "target")
    )


def test_native_idea_exec_and_review_handoff(tmp_path, recorded, monkeypatch):
    """Use synthetic agent outputs and a tied receipt to test the module wiring."""
    from open_science.ascendc import workspace

    device = OfflineDevice(recorded, tmp_path / "device", monkeypatch)
    root = tmp_path / "study"
    sdk = tmp_path / "sdk"
    (sdk / "include").mkdir(parents=True)
    (sdk / "impl").mkdir()
    monkeypatch.setattr(device, "sdk", lambda remote, cache: sdk, raising=False)
    # Static schemas have independent tests. The simulated patch has no
    # performance significance and may only exist inside this test's tmp_path.
    monkeypatch.setattr(workspace, "strategy_ok", lambda p: True)
    monkeypatch.setattr(workspace, "implementation_ok", lambda p, c: True)
    calls = []
    original = codex.subprocess.run

    def simulated(argv, **kwargs):
        if argv[0] != "codex":
            return original(argv, **kwargs)
        dest = Path(argv[argv.index("-C") + 1])
        assert dest.is_relative_to(root)
        if dest.name == "strategy":
            calls.append("plan")
            payload = read(next(dest.parent.parent.rglob("*.planning.input.json")))
            assert len(payload["previous_designs"]) == calls.count("plan") - 1
            assert payload["memory_context"] == []
            facts = payload["performance_context"]
            assert len(facts["history"]) == calls.count("plan") - 1
            assert all(row["outcome"] == "tie" for row in facts["history"])
            assert "checks" not in payload["knowledge_contract"]
            save(
                dest / "strategy.json",
                dict(
                    strategy=dict(
                        kinds=["pipeline"],
                        reasoning=["fixture"],
                        targets=["op_kernel/exp_kernel.cpp::exp_kernel"],
                    )
                ),
            )
            save(dest / "planning.json", dict(fixture=True))
        else:
            calls.append("implement")
            payload = read(next(dest.parent.rglob("*.implementation.input.json")))
            assert Path(payload["child"]) == dest
            assert "memory_context" not in payload
            assert read(Path(payload["planning"])) == dict(fixture=True)
            assert payload["sdk_include_roots"] == [
                str(sdk / "include"),
                str(sdk / "impl"),
            ]
            assert "--require-attempts" in payload["validation_commands"][0]
            file = dest / "op_kernel/exp_kernel.cpp"
            file.write_text(file.read_text() + "\n")
        kwargs["stdout"].write('{"type":"turn.completed","usage":{"input_tokens":1}}\n')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(codex.subprocess, "run", simulated)
    result = run(live.Live(root, PROJECT, "Exp", 12, device))
    assert calls == ["plan", "implement"] * 10
    assert len(list((device.store / "archives").glob("*/Exp_1"))) == 9
    assert result["reason"] == "fixed_rounds" and result["version"] == 0
    assert (root / "best.patch").read_bytes() == b""
    assert device.steps == [
        (f"Exp_{i}", step)
        for i in [0] + [1] * 10
        for step in ("precision", "performance")
    ]

    # Exercise the archive reader against a completely isolated offline fixture.
    from open_science.knowledge.collect import observations

    rows = list(observations(root))
    assert len(rows) == 10 and all(r["outcome"] == "tie" for r in rows)
    assert rows[0]["kinds"] == ["pipeline"]
    assert read(root / "knowledge-lock.json")["entries"] == []
    evidence = next((root / "evidence").glob("*.json"))
    damaged = read(evidence)
    damaged["samples"][0]["kernel_details.csv"] = ""
    save(evidence, damaged)
    with pytest.raises(ValueError, match="invalid experiment evidence"):
        list(observations(root))


def test_resume_uses_pinned_experience_only(tmp_path, recorded, monkeypatch):
    device = OfflineDevice(recorded, tmp_path / "device", monkeypatch)
    root = tmp_path / "experiment"
    selection = dict(version="a", entries=[])
    monkeypatch.setattr(live, "freeze", lambda *args: selection)
    live.Live(root, PROJECT, "Exp", 12, device)
    monkeypatch.setattr(
        live, "freeze", lambda *args: pytest.fail("unexpected retrieval")
    )
    assert (
        live.Live(root, PROJECT, "Exp", 12, device, resume=True).knowledge == selection
    )
    assert (
        live.Live(
            tmp_path / "study", PROJECT, "Exp", 12, device, use_memory=False
        ).knowledge["version"]
        is None
    )
    save(root / "knowledge-lock.json", dict(version="b", entries=[]))
    with pytest.raises(ValueError, match="changed"):
        live.Live(root, PROJECT, "Exp", 12, device, resume=True)


def test_live_rejects_legacy_precision(recorded):
    expected, receipt = recorded.measure(recorded.seed, None)
    with pytest.raises(EvaluationError, match="invalid precision evidence"):
        verify(receipt, expected)
    receipt["precision"].update(precision_protocol=loc.PRECISION, checker_passed=True)
    assert verify(receipt, expected) == 4.30
    receipt["precision"]["checker_passed"] = False
    with pytest.raises(EvaluationError):
        verify(receipt, expected)
