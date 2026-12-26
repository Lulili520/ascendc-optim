"""Check the embedded runtime offline. Never invoke SSH, Codex or a device."""

import subprocess
from collections import Counter
from pathlib import Path

import pytest

from open_science import PROJECT
from open_science.ascendc import runtime
from open_science.ascendc.device import Device
from open_science.cannbench.catalog import inventory


def test_embedded_snapshot():
    assert PROJECT == Path(__file__).resolve().parents[1]
    result = runtime.doctor(PROJECT)
    assert result["operators"] == 60
    assert result["cases"] == 1200
    assert result["direct_launch"] == 60
    assert result["defaults"] == {"jiaqian": 39, "aoa": 21}
    assert result["verified_files"] == 634
    assert len(result["skills"]) == 4


def test_golden_comparisons_use_verified_official_copies():
    data = PROJECT / runtime.DATA
    rows = {row["operator"]: row["golden"] for row in inventory(PROJECT)}
    assert Counter(rows.values()) == {"equal": 40, "text": 13, "review": 7}
    for record in runtime.read(data / "operators.json")["operators"]:
        name = record["operator"]
        same = record["git_golden_sha256"] == record["reference_golden_sha256"]
        assert (rows[name] == "equal") == same
        assert same or (data / record["git_task"] / "golden.py").is_file()


def test_device_bundle_is_self_contained(tmp_path):
    target = tmp_path / "device runtime"
    local = Device(None, target)
    with pytest.raises(ValueError, match="SSH"):
        runtime.deploy(PROJECT, local)
    packet = runtime.device_archive(PROJECT)
    runtime.shell(local, runtime.INSTALL, packet)
    installed = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
    expected = {Path(p) for p in runtime.manifest(PROJECT)}
    assert installed == expected | {Path("device.sha256")}
    assert all(
        p.parts[0] in ("skills", "kernel", "src", "repositories")
        or p == Path("knowledge/optimization/taxonomy.json")
        for p in expected
    )
    assert (target / runtime.DATA / "cann-bench/tasks/suite_manifest.json").is_file()
    for row in inventory(PROJECT):
        data = target / runtime.DATA
        for file in ("cases.yaml", "proto.yaml", "golden.py"):
            assert (data / row["reference"] / file).is_file()
        if row["source"]:
            for sub in ("op_kernel", "op_plugin"):
                assert (target / row["source"] / sub).is_dir()
    # Worker imports must work with no host framework, virtualenv or model CLI.
    import sys

    from open_science.ascendc.contract import device_version

    child = subprocess.check_output(
        [
            sys.executable,
            "-IBS",
            "-c",
            "import sys; sys.path.insert(0,'src'); from open_science.ascendc.npu import worker; print(worker.local.device_version())",
        ],
        cwd=target,
        text=True,
    )
    assert child.strip() == device_version()
    marker = target / "kernel_workspace"
    marker.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        runtime.shell(local, runtime.INSTALL, packet)
    assert marker.is_dir()
    assert not list(tmp_path.glob(".openrsi.*"))


def test_tampered_snapshot_and_links_fail_closed(tmp_path, monkeypatch):
    data = tmp_path / runtime.DATA
    data.mkdir(parents=True)
    monkeypatch.setattr(runtime, "DEVICE_SOURCES", ())
    (tmp_path / "repositories").mkdir()
    (tmp_path / "repositories/snapshot.sha256").write_text(
        "0" * 64 + "  ./operators.json\n"
    )
    (data / "operators.json").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        runtime.device_archive(tmp_path)
    (data / "operators.json").unlink()
    (data / "operators.json").symlink_to(data / "SHA256SUMS")
    with pytest.raises(ValueError, match="unsafe"):
        runtime.device_archive(tmp_path)
