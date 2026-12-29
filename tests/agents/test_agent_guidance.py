import json
import subprocess
import sys

import pytest

from open_science.agents import exposure
from open_science.core.files import read, save
from open_science.generations import guidance
from open_science.generations.state import freeze


def incident(operator, api="DataCopy", modules=(), signatures=()):
    return dict(
        operator=operator,
        id=operator,
        family="test",
        kinds=[],
        pattern="elementwise",
        outcome="build_failed",
        cases=[],
        regressions=[],
        repair=0,
        diagnostic=f"no matching function for call to '{api}'",
        agent_inputs=dict(
            implementation=dict(modules=list(modules), signatures=list(signatures))
        ),
    )


def test_diagnosis_and_routing(tmp_path):
    base = freeze(tmp_path / "base", "test")
    rows = [
        incident("A"),
        incident("B", modules=["transfer"], signatures=["api:DataCopy"]),
        dict(incident("C"), failure_type="agent_config"),
        dict(incident("D"), review=dict(unconfirmed=True)),
    ]
    state = freeze(tmp_path / "next", "test", base, rows)
    report = read(state.root / "memory/agent_update.json")
    (gap,) = report["diagnosis"]
    assert gap["signals"] == {"reference_not_supplied": 1, "repeated_after_hint": 1}
    assert gap["evidence"] == ["A", "B"]
    result = state.hints("X", "implementation", "test")
    (rule,) = result["review_steps"]
    assert rule["priority"] and rule["api"] == "DataCopy"
    assert rule["modules"] == ["transfer", "sdk-check"]
    assert not state.hints("X", "implementation", "other")["review_steps"]
    assert not state.hints("X", "planning", "test")["review_steps"]
    assert not state.hints(
        "X", "compile_fix", "test", diagnostic="no matching function for call to 'Cast'"
    )["review_steps"]
    assert not guidance.diagnose(base.root, [rows[0], dict(rows[0], id="retry")])
    (unknown,) = guidance.diagnose(
        base.root, [incident("A", "RareAPI"), incident("B", "RareAPI")]
    )
    assert unknown["signals"] == {"no_specific_reference": 2}
    assert "当前 SDK" in (state.root / "prompts/implementation.md").read_text()


def test_skill_and_stage_trace(tmp_path):
    base = freeze(tmp_path / "base", "test")
    state = freeze(tmp_path / "next", "test", base, [incident("A"), incident("B")])
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "api.h").write_text("// fixture\nvoid DataCopy(int);\n")
    parent, child = tmp_path / "parent", tmp_path / "child"
    for folder in (parent, child):
        (folder / "op_kernel").mkdir(parents=True)
        (folder / "op_kernel/code.cpp").write_text("DataCopy(0);\n")
    (child / "op_kernel/code.cpp").write_text(
        "DataCopy(0);\nDataCopy(1);\n// DataCopy(2);\n"
    )
    data = dict(
        stage="implementation",
        operator="X",
        generation=state.hints("X", "implementation", "test"),
        knowledge=[],
        sdk_include_roots=[str(sdk)],
        parent=str(parent),
        child=str(child),
    )
    exposure.attach(state.root, data)
    assert data["generation"]["sdk_locations"]["DataCopy"] == [
        dict(path=str(sdk / "api.h"), line=2)
    ]
    assert data["knowledge"][0].endswith("transfer.md")
    path = tmp_path / "optimization_runs/X.stages/v0.implementation.input.json"
    save(path, data)
    exposure.record(tmp_path, path, data)
    trace = exposure.load(tmp_path, "X")["implementation"]
    assert trace["sdk_matches"] == ["DataCopy"]
    assert trace["signatures"] == ["api:DataCopy"]
    script = state.root / "skills/kernel-implementation/scripts/review_experience.py"
    report = json.loads(
        subprocess.check_output([sys.executable, "-I", str(script), str(path)])
    )
    (finding,) = report["review"]
    assert finding["line"] == 2 and finding["symbol"] == "DataCopy"
    receipt = tmp_path / "optimization_runs/implementation.exposure.json"
    doc = read(receipt)
    doc["trace"]["modules"] = []
    save(receipt, doc)
    with pytest.raises(ValueError, match="changed agent input"):
        exposure.load(tmp_path, "X")


def test_repair_pair_requires_frozen_experiment_and_confirmation():
    before = dict(incident("A"), plan_id="p", attempt=2, experiment_digest="x")
    after = dict(
        before,
        id="b",
        plan_id="q",
        attempt=3,
        repair=1,
        outcome="no_improvement",
        repair_summary="核对参数顺序",
        cases=[dict(case=i) for i in range(5)],
    )
    assert guidance.repaired_examples([before, after])["A"]["id"] == "b"
    for changed in [
        dict(experiment_digest="y"),
        dict(repair=2),
        dict(attempt=4),
        dict(review=dict(unconfirmed=True)),
        dict(cases=[dict(case=0)] * 5),
    ]:
        assert not guidance.repaired_examples([before, dict(after, **changed)])


def test_route_selects_only_linked_visible_lessons(tmp_path):
    base = freeze(tmp_path / "base", "test")
    rows = [incident("A"), incident("B")]
    lesson = dict(
        stage="implementation",
        scope="family",
        families=["test"],
        condition="连续段",
        check="核对起点与长度单位",
        evidence=["A", "B"],
        replaces="",
        id="linked",
    )
    others = [
        dict(lesson, id=str(i), condition="DataCopy", evidence=["A"]) for i in range(7)
    ]
    next_state = freeze(tmp_path / "candidate", "test", base, rows, [*others, lesson])
    result = next_state.hints("X", "implementation", "test", query="DataCopy")
    assert result["review_steps"][0]["lessons"] == ["linked"]
    assert result["lessons"][0]["id"] == "linked"
    assert len(result["lessons"]) == 6
    assert (
        "关联的经验编号" in (next_state.root / "prompts/implementation.md").read_text()
    )
