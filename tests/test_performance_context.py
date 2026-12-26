"""CPU-only checks of panel provenance and Direct Launch argument binding."""

import base64
from types import SimpleNamespace

import pytest

from open_science.ascendc import contract as c
from open_science.ascendc import performance_context as pc
from open_science.ascendc.npu import hardware, precision
from open_science.ascendc.npu.failure import category


def test_nonfinite_input_identity(tmp_path):
    meta = c.spec(c.entry("SwiGlu"), 13, {"soc": "Ascend910B2C"})
    work = tmp_path / "SwiGlu_0"
    c.prepare(work, meta)
    c.prepare(work, meta)
    meta["case"]["value_range"] = [0, 1]
    with pytest.raises(ValueError):
        c.prepare(work, meta)


def test_named_binding_for_both_stages():
    def op(x, groups, bias=None, *, flag=False):
        return x, groups, bias, flag

    op.default = SimpleNamespace(
        _schema=SimpleNamespace(
            arguments=[
                SimpleNamespace(name=n, kwarg_only=n == "flag")
                for n in ("x", "groups", "bias", "flag")
            ]
        )
    )
    bound = precision.bind_dispatcher(op, ["x", "bias", "groups", "flag"])
    assert bound(3, 4, [1, 2], True) == (3, [1, 2], 4, True)


def test_failure_stages_and_device_pool(monkeypatch):
    def label(reason, kind=None):
        return category(
            dict(
                failure="precision_failed",
                detail=dict(reason=reason, failure_type=kind),
            )
        )

    assert label("Cache v1 requires contiguous dense CPU tensors") == "cache_failed"
    assert label("takes 3 positional argument(s)") == "argument_binding_failed"
    assert label("error", "compile_runtime_error") == "execution_failed"
    assert label("numerical", "precision_mismatch") == "precision_failed"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    with pytest.raises(ValueError):
        hardware.bind_device(3)
    hardware.bind_device(6)
    assert hardware.os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "6"


def test_kernel_facts():
    raw = b"Name,Duration(us),Block Num,Accelerator Core\nfirst,3,48,Vector\nsecond,1,24,Cube\n"
    facts = pc.kernel_summary(
        [{"kernel_details.csv": base64.b64encode(raw).decode()}] * 5
    )
    assert facts["kernel_counts"] == [2] * 5
    assert facts["top_kernels"][0]["duration_share"] == 0.75
    assert facts["block_counts"] == ["24", "48"]


def test_panel_rejects_wrong_card_and_source(tmp_path):
    ids = [1, 5, 8, 16, 20]
    runtime = dict(soc="Ascend910B2C", identity=dict(physical_npu=6, logical_device=4))
    meta = c.spec(c.entry("Exp"), 1, runtime)
    tasks = [
        dict(
            operator="Exp",
            case=i,
            source=meta["source"],
            provider=meta["provider"],
            revision=meta["revision"],
        )
        for i in ids
    ]
    lock = dict(tasks_digest=c.digest(tasks), cases={"Exp": ids})
    q = dict(
        tasks=tasks,
        selection=lock,
        devices={"6": 4},
        worker="abc",
        timing=c.TIMING,
        precision_protocol=c.PRECISION,
        metadata_sha256=c.sha((c.BENCH / "tasks/metadata/910b2.json").read_bytes()),
    )
    for name, val in [
        ("queue", q),
        ("assignments", {"Exp": 6}),
        ("selection.lock", lock),
    ]:
        c.write(tmp_path / (name + ".json"), val)
    packet = dict(
        worker="abc",
        task=dict(tasks[0], physical=6, logical=4),
        measurement_id=c.digest(meta),
        fingerprint="ok",
        receipt=dict(failure="build_failed"),
    )
    c.write(tmp_path / "results/Exp-01.json", packet)
    result = pc.panel(tmp_path, meta, "ok")
    assert result["status"] == "partial"
    assert [r["status"] for r in result["cases"]] == ["build_failed"] + ["pending"] * 4
    with pytest.raises(ValueError):
        pc.panel(tmp_path, meta, "wrong")
    packet["task"]["physical"] = 13
    c.write(tmp_path / "results/Exp-01.json", packet)
    with pytest.raises(ValueError):
        pc.panel(tmp_path, meta, "ok")
