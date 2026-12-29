"""Direct Launch tests that never touch an NPU, model, network or compiler."""

import fcntl
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from open_science.ascendc import contract
from open_science.ascendc.npu import precision, stage, timing, worker


@pytest.fixture
def seed(tmp_path):
    meta = contract.spec(
        contract.entry("Exp"),
        12,
        dict(soc="Ascend910B2", arch="ascend910b", device=0, timing=contract.TIMING),
    )
    work = tmp_path / "Exp_0"
    contract.prepare(work, meta)
    return work, meta


def test_template_and_baseline_are_isolated(tmp_path, seed):
    work, meta = seed
    target = tmp_path / "launch"
    contract.materialize(work, target, meta)
    assert (target / "csrc/ops/exp/op_plugin/exp_plugin.cpp").is_file()
    assert not (target / "csrc/ops/add").exists()
    assert not (target / "csrc/ops/sqrt").exists()
    (work / "op_host/exp_plugin.cpp").write_text("changed")
    with pytest.raises(ValueError):
        contract.check_plugin(work, meta)


@pytest.mark.parametrize(
    "status,reason,attempts",
    [
        ("PRECISION_FAILED", "precision_failed", 1),
        ("BUILD_FAILED", "build_failed", 1),
        ("ENVIRONMENT_FAILED", "environment_failed", 2),
        ("BUILD_FAILED", "environment_failed", 2),
    ],
)
def test_failure_never_profiles(seed, monkeypatch, status, reason, attempts):
    project, meta = seed
    history = []

    def fail(phase, work, attempt):
        history.append((phase, attempt))
        path = work / "precision"
        path.mkdir(exist_ok=True)
        contract.write(work / "workspace.json", dict(status=status))
        contract.write(
            path / "precision.json",
            dict(
                status=status,
                log="precision/details.log",
                failure_type="precision_mismatch"
                if status == "PRECISION_FAILED"
                else None,
            ),
        )
        (path / "details.log").write_text(
            "No space left on device" if reason == "environment_failed" else "failed"
        )
        return 1

    monkeypatch.setattr(stage, "run", fail)
    fp = contract.fingerprint(project)
    req = dict(
        operator="Exp",
        version=0,
        round=0,
        base=fp,
        fingerprint=fp,
        measurement_id=contract.digest(meta),
    )
    response = worker.validate(req, project.parent, meta)
    assert response["failure"] == reason
    assert history == [("precision", i + 1) for i in range(attempts)]


def test_command_receipt_requires_success_marker(seed, monkeypatch, tmp_path):
    work, _ = seed
    monkeypatch.setattr(stage, "LOCK", tmp_path / "slot.lock")

    def simulate(args, **kwargs):
        assert args[-3:] == ["open_science.ascendc.npu.stage", "precision", str(work)]
        with stage.LOCK.open("a+") as handle, pytest.raises(BlockingIOError):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stage.subprocess, "run", simulate)
    assert stage.run("precision", work, 1) != 0
    assert not (work / "precision/command_pass.json").exists()


def test_cpu_golden_and_profiler(seed, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    work, meta = seed
    monkeypatch.syspath_prepend(str(contract.BENCH / "src"))
    from kernel_eval.eval.perf_eval import PerfEvaluator
    from kernel_eval.utils.device_manager import DeviceManager

    device = SimpleNamespace(
        set_device=lambda d: None,
        device_count=lambda: 1,
        current_device=lambda: 0,
        synchronize=lambda: None,
        get_device_name=lambda d: "Ascend910B2",
        is_available=lambda: True,
    )
    calls = []

    def op(x, base, scale, shift):
        calls.append(x.shape)
        return (
            torch.exp(x.float() * scale + shift).to(x.dtype)
            if len(calls) == 1
            else x.clone()
        )

    def fake_profile(evaluator, invoke, directory, warmup, repeat, **kwargs):
        assert (warmup, repeat) == (0, 1)
        i = int(Path(directory).name.split("-")[-1])
        assert len(calls) == 5 + i
        invoke()
        a, b = [(8, 1), (1, 8), (1, 1), (20, 1), (1, 100)][i]
        (Path(directory) / "kernel_details.csv").write_text(
            f"Name,Duration(us)\nfirst,{a}\nsecond,{b}\nfirst,1\n"
        )
        (Path(directory) / "api_statistic.csv").write_text(
            "API Name,Count\naclrtLaunchKernel,3\n"
        )

    monkeypatch.setattr(
        precision,
        "build",
        lambda project, meta, log: (project / "precision/_C.abi3.so").write_bytes(
            b"test"
        ),
    )
    monkeypatch.setattr(precision, "BASE", tmp_path)
    monkeypatch.setattr(torch.ops, "load_library", lambda *_: None)
    monkeypatch.setattr(torch.ops, "cann_bench", SimpleNamespace(exp=op))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", device, raising=False)
    monkeypatch.setattr(torch.Tensor, "npu", lambda x: x, raising=False)
    monkeypatch.setattr(DeviceManager, "to_device", lambda _, x: x)
    monkeypatch.setattr(DeviceManager, "to_device_batch", lambda _, x: x)
    for name in [
        "_prepare_warmup_tensors",
        "_boost_freq_and_clear_cache",
        "_clear_cache",
    ]:
        monkeypatch.setattr(PerfEvaluator, name, lambda *a, **kw: None)
    monkeypatch.setattr(PerfEvaluator, "_profile", fake_profile)
    monkeypatch.setattr(timing, "prepare_utils", lambda *args: None)
    precision.validate("Exp", work)
    with pytest.raises(RuntimeError):
        timing.collect("Exp", work)
    contract.write(
        work / "precision/command_pass.json",
        dict(exit_code=0, source_fingerprint=contract.fingerprint(work)),
    )
    report = contract.read(timing.collect("Exp", work))
    assert report["step_kernel_us"] == [10, 10, 3, 22, 102]
    assert timing.latency(work) == 10 and len(calls) == 10
    assert calls[0] == (1000007,)
    (work / "performance/samples/0/kernel_details.csv").write_text("changed")
    assert timing.latency(work) is None


def test_planning_keeps_all_shapes_and_separates_child(seed, tmp_path):
    from open_science.ascendc.workspace import prepare_child
    from open_science.cannbot.stages import agent_contract

    parent, meta = seed
    inputs = agent_contract("Exp", parent)
    assert inputs["local_case"] == 12 and len(inputs["public_shapes"]) == 20
    assert inputs["editable"] == ["op_kernel/"]
    contract.write(parent / "precision/precision.json", {"input_metadata": []})
    contract.write(
        parent / "strategy/strategy.json",
        {
            "strategy": {
                "targets": ["op_kernel/exp_kernel.cpp::exp_kernel"],
                "kinds": ["vectorize"],
            }
        },
    )
    child = tmp_path / "Exp_1"
    prepare_child(parent, child, "Exp")
    assert contract.read(child / "cannbench.json") == meta
    assert contract.read(child / "workspace.json")["status"] == "PREPARED"
    assert not (child / "precision").exists()
    (child / "op_host/exp_plugin.cpp").write_text("// changed")
    with pytest.raises(ValueError):
        contract.check_plugin(child, meta)


def test_operator_device_pool(monkeypatch):
    import os

    from open_science.ascendc.npu import hardware

    key = "ASCEND_RT_VISIBLE_DEVICES"
    monkeypatch.delenv(key, raising=False)
    hardware.bind_operator("Exp")
    assert key not in os.environ and hardware.host_logical_device(0) == 0

    def pick(name):
        monkeypatch.setenv(key, "4,5,6,7")
        hardware.bind_operator(name)
        return os.environ[key]

    assert pick("Exp") == pick("Exp")
    assert {pick(f"Op{i}") for i in range(64)} == set("4567")
    for invalid in ("", "4,4", "4,", "-1"):
        monkeypatch.setenv(key, invalid)
        with pytest.raises(ValueError):
            hardware.bind_operator("Exp")


def test_device_mapping_must_match(monkeypatch):
    from open_science.ascendc.npu import hardware

    def logic(device, ptr):
        assert device == 0
        ptr._obj.value = 5
        return 0

    monkeypatch.setattr(
        hardware.ctypes,
        "CDLL",
        lambda _: SimpleNamespace(aclrtGetLogicDevIdByUserDevId=logic),
    )
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "5")
    assert hardware.host_logical_device(0) == 5
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "6")
    with pytest.raises(RuntimeError, match="mapping"):
        hardware.host_logical_device(0)


def test_version_reuse_across_cases(seed, tmp_path, monkeypatch):
    import io
    import shutil

    first, meta = seed
    second = tmp_path / "next" / first.name
    shutil.copytree(first, second)
    for p in [first, second]:
        (p / "precision").mkdir(exist_ok=True)
    builds = []

    def build(project, meta, log):
        builds.append(project)
        (project / "precision/_C.abi3.so").write_bytes(b"binary")

    monkeypatch.setattr(precision, "build", build)
    loads = []
    monkeypatch.setattr(
        precision, "load_operator", lambda p, *_: loads.append(p) or object()
    )
    cache = precision.LoadedOperator()

    def use(project, when, **kw):
        return cache.resolve(
            project, dict(meta, **kw), None, io.StringIO(), compile_first=when
        )

    entry = use(first, True)
    assert use(first, False) is entry
    assert use(second, True, case_id=1, case={}) is entry
    assert use(second, False, case_id=1, case={}) is entry
    assert builds == loads == [first]
    with pytest.raises(RuntimeError, match="new operator version"):
        use(second, True, runtime={})
    (second / "precision/_C.abi3.so").write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="binary"):
        use(second, False)
    (second / "op_kernel/exp_kernel.cpp").write_text("changed")
    with pytest.raises(RuntimeError, match="new operator version"):
        use(second, True)


def test_no_unofficial_cache_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(precision.importlib.util, "find_spec", lambda _: None)
    assert not precision.prepare_cache(None, None, tmp_path)
    assert not list(tmp_path.iterdir())
