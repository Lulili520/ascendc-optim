import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from open_science.ascendc import contract as c
from open_science.ascendc.baseline_queue.dispatch import assign, bind, claim
from open_science.ascendc.npu.hardware import bind_operator


def manifest(root):
    c.write(root / "assignments.json", {})
    return dict(
        devices={"6": 4, "13": 5, "14": 6, "15": 7},
        tasks=[
            dict(operator=f"Op{i}", case=k) for i in range(60) for k in range(1, 21)
        ],
    )


def test_dynamic_claims(tmp_path):
    queue = manifest(tmp_path)

    def take(card):
        seen = set()
        while name := claim(tmp_path, queue, card, seen):
            assert name not in seen
            seen.add(name)
        return seen

    with ThreadPoolExecutor(4) as pool:
        groups = list(pool.map(take, [6, 13, 14, 15]))
    assert len(set.union(*groups)) == sum(map(len, groups)) == 60
    owners = c.read(tmp_path / "assignments.json")
    for task in queue["tasks"]:
        t = assign(task, owners, queue["devices"])
        assert t["operator"] in groups[t["logical"] - 4]


def test_resume_and_reuse(tmp_path, monkeypatch):
    q = manifest(tmp_path)
    assert claim(tmp_path, q, 6, set()) == "Op0"
    assert claim(tmp_path, q, 15, set()) == "Op1"
    for k in range(1, 20):
        c.write(tmp_path / "results" / f"Op1-{k:02d}.json", {})
    assert claim(tmp_path, q, 15, set()) == "Op1"
    c.write(tmp_path / "results" / "Op1-20.json", {})
    assert claim(tmp_path, q, 15, set()) == "Op2"
    assert claim(tmp_path, q, 6, set()) == "Op0"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    bind(q["devices"], 6)
    bind_operator("Exp")
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "4"
    with pytest.raises(RuntimeError):
        bind(q["devices"], 15)
