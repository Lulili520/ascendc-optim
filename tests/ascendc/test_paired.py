import json

import pytest

from open_science.ascendc import panel
from open_science.ascendc.baseline_queue import paired
from open_science.ascendc.device import QWEN_ROOT, Device


def test_qwen_device_scope():
    device = Device("test", QWEN_ROOT)
    assert "export ASCEND_RT_VISIBLE_DEVICES=2,3;" in device.activation()
    assert "VISIBLE_DEVICES" not in Device("test", "/other").activation()
    for request in ({}, {"logical_device": 4}):
        with pytest.raises(ValueError, match="dedicated"):
            device.request(request)


def test_paired_rejects_other_pool():
    row = panel.resolve("Exp")
    data = row["cases"][0]
    with pytest.raises(ValueError, match="identity"):
        paired.validate(row, data["meta"]["case_id"], 2, data)


def test_registry_rejects_tampering(tmp_path):
    path = tmp_path / "bad.gz"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="registry changed"):
        panel.load_registry(path, panel.ORIGINAL)


def test_all_official_ranges_survive_strict_transport():
    for row in panel.registry().values():
        for item in row["cases"]:
            payload = dict(meta_json=json.dumps(item["meta"]), receipt=item["receipt"])
            transmitted = json.loads(json.dumps(payload, allow_nan=False))
            restored = paired.unpack(transmitted)
            assert paired.c.digest(restored) == paired.c.digest(item)
