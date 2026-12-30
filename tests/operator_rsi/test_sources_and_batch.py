"""Offline integration of locked operator sources with the OpenRSI workflow."""

import ast
import sys

import pytest

from open_science import PROJECT
from open_science.ascendc import contract
from open_science.ascendc.npu import precision, stage
from open_science.ascendc.patches import normalize
from open_science.cannbench import providers
from open_science.cannbench.catalog import inventory
from open_science.core.files import read
from open_science.operator_rsi import batch
from open_science.operator_rsi.study import design


def test_all_sources_and_disjoint_design():
    rows = list(inventory(PROJECT))
    assert len(rows) == 60 and sum(len(r["cases"]) for r in rows) == 1200
    assert sum(r["source"] is not None for r in inventory(PROJECT, "jiaqian")) == 39
    assert {row["operator"] for row in design(rows)} == {r["operator"] for r in rows}
    for row in design(rows):
        for targets in row["targets"].values():
            assert set(targets).isdisjoint(row["selection"] + row["holdout"])
    assert stage.LOCK == PROJECT / "kernel_workspace/device_validation.lock"
    for r in rows:
        assert len(r["revision"]) == 40
        assert (PROJECT / r["source"] / "CMakeLists.txt").is_file()
    info = providers.describe(PROJECT, "exp")
    assert info["selected"] == "jiaqian"
    assert info["references"]["full60"]["backend"] == "AscendC SIMT"


@pytest.mark.parametrize("provider,expected", [("aoa", 60), ("jiaqian", 39)])
def test_all_starters_match_worker(tmp_path, provider, expected):
    rows = [row for row in inventory(PROJECT, provider) if row["source"]]
    assert len(rows) == expected
    for row in rows:
        name = row["operator"]
        meta = contract.spec(
            contract.entry(name), row["pilot"] or 1, {"soc": "fixture"}, provider
        )
        root = tmp_path / name
        starter = root / "starter"
        normalize(PROJECT, row, starter)
        seed = root / "seed"
        contract.prepare(seed, meta)
        assert contract.fingerprint(seed) == contract.fingerprint(starter)
        assert meta["provider"] == provider and meta["source"] == row["source"]
        build = root / "build"
        contract.materialize(seed, build, meta)
        # Conv2D's directory is conv2d, but the dispatcher name is conv_2d.
        op = build / "csrc/ops" / (PROJECT / row["source"]).name
        assert (op / "CMakeLists.txt").is_file()
        assert (op / "op_plugin").is_dir() and (op / "op_kernel").is_dir()
        py = build / "cann_bench/__init__.py"
        if provider == "jiaqian":
            assert "torch.ops.cann_bench." + row["function"] in py.read_text()
            continue
        impl = next(
            n
            for n in ast.parse(py.read_bytes()).body
            if isinstance(n, ast.FunctionDef) and n.name == row["function"]
        )
        args = {a.arg for a in impl.args.args}
        assert args <= set(meta["arguments"])
        assert impl.args.kwarg or args == set(meta["arguments"])
        if row["function"] == "linear_cross_entropy":
            assert (build / "csrc/compat/ops_tensor/include/blaze").is_dir()
            assert (
                build / "csrc/compat/asc_devkit/include/tensor_api/tensor.h"
            ).is_file()
        if name == "Exp":
            other = contract.spec(contract.entry(name), 1, {"soc": "fixture"})
            assert contract.digest(meta) != contract.digest(other)
            with pytest.raises(ValueError, match="元数据"):
                contract.prepare(seed, other)


def test_aoa_dispatch_uses_parameter_names(tmp_path, monkeypatch):
    # Emulate only Python dispatch. Never execute a vendor build or device command.
    key = "fused_causal_conv1d"
    name = providers.describe(PROJECT, key)["operator"]
    meta = contract.spec(contract.entry(name), 1, {}, "aoa")
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(
        "from . import _C\ndef fused_causal_conv1d(run_mode, activation, **more):\n return activation,run_mode\n"
    )
    (tmp_path / "precision").mkdir()
    (tmp_path / "precision/_C.py").write_text("")
    monkeypatch.setattr(precision, "wrapper", lambda op: wrapper)
    call = precision.load_operator(tmp_path, meta, None)
    assert call(*meta["arguments"]) == ("activation", "run_mode")
    with pytest.raises(ValueError):
        call(1)
    for suffix in ("", "._C"):
        sys.modules.pop("_ascendc_" + contract.digest(meta) + suffix, None)


def test_source_digest_rejects_tampering(tmp_path):
    key = "exp"
    for path in providers.aoa_files(PROJECT, key):
        target = tmp_path / path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    (tmp_path / "repositories/aoa.json").write_bytes(
        (PROJECT / "repositories/aoa.json").read_bytes()
    )
    providers.verify_aoa(tmp_path, key)
    target.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        providers.verify_aoa(tmp_path, key)
    with pytest.raises(ValueError, match="invalid"):
        providers.select({"id": "../outside"}, "aoa")


def test_batch_progress_resume_and_failure(tmp_path):
    rows = list(inventory(PROJECT))[:3]
    plan = batch.queue(rows, None, False, 4)
    assert plan["tasks"][0]["case"] == 12
    assert len(batch.queue(list(inventory(PROJECT)), 1, True, 1)["tasks"]) == 60
    with pytest.raises(ValueError):
        batch.queue(rows, 500, False, 4)
    calls = []

    def launch(path, task, resume):
        calls.append((task["operator"], resume))
        if task is plan["tasks"][0]:
            raise RuntimeError("build_failed")
        (path / "rsi").mkdir(parents=True, exist_ok=True)
        (path / "rsi/state.sqlite").touch()
        reason = None if task is plan["tasks"][1] and not resume else "no_strategy"
        return dict(
            task,
            mode="real",
            reason=reason,
            cost={},
            baseline_us=2,
            best_us=2,
            version=0,
        )

    assert batch.conduct(tmp_path, plan, launch)["counts"] == dict(
        failed=1, paused=1, done=1
    )
    assert batch.conduct(tmp_path, plan, launch)["counts"] == dict(failed=1, done=2)
    assert len(calls) == 4 and calls[-1] == (rows[1]["operator"], True)
    assert read(tmp_path / "progress.json")["Exp"]["reason"] == "build_failed"
    with pytest.raises(ValueError):
        batch.conduct(tmp_path, dict(plan, eval_limit=5), launch)


def test_shell_preview_no_models_or_device(tmp_path):
    import json
    import os
    import subprocess

    shell = PROJECT / "cannbench.sh"
    cmd = [shell, "batch", "--all", "--dry-run", "--output", tmp_path / "not-created"]
    preview = json.loads(
        subprocess.check_output(
            cmd,
            cwd=tmp_path,
            env=dict(
                os.environ, ASCEND_RSI_PYTHON=sys.executable, ASCEND_HOST="not-used"
            ),
        )
    )
    assert len(preview["tasks"]) == 60
    assert all(len(set(t["cases"])) == 5 and t["case"] == t["cases"][0] for t in preview["tasks"])
    assert preview["device"][0] == "not-used"
    assert not (tmp_path / "not-created").exists()
    assert all((PROJECT / item["source"]).is_dir() for item in preview["tasks"])
