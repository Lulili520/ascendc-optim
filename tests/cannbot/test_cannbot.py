import io
import json
from types import SimpleNamespace

import pytest

from open_science.agent_rsi.state import freeze
from open_science.ascendc import panel
from open_science.cannbot import workflow
from open_science.core.files import read, save
from open_science.harness import claude, provider, runner


@pytest.fixture
def flow(tmp_path):
    specs = panel.targets(panel.resolve("Exp"))
    best = dict(
        source_fingerprint="parent",
        panel=[
            dict(s, elapsed_us=t)
            for s, t in zip(specs, panel.initial_times("Exp"), strict=True)
        ],
    )
    attempt = workflow.Attempt(tmp_path)
    attempt.begin(workflow.baseline("Exp", "parent", best))
    return attempt


def test_measured_and_resume(flow):
    workflow.validate()
    request = flow.envelope("planning")
    assert "ops-perf-analysis" in request["prompt"]
    with pytest.raises(ValueError, match="frozen"):
        flow.envelope("implementation")
    flow.seal(dict(plan_id="p", repair=0))
    assert flow.envelope("implementation")["role"] == "implementation"
    cases = [
        dict(case=s["case"], parent_us=t, elapsed_us=t, initial_us=t, regression=False)
        for s, t in zip(
            request["baseline"]["cases"], panel.initial_times("Exp"), strict=True
        )
    ]
    row = dict(
        operator="Exp",
        attempt=0,
        repair=0,
        plan_id="p",
        operation="measure",
        source="child",
        outcome="no_improvement",
        cases=cases,
    )
    with pytest.raises(ValueError, match="latency"):
        flow.finish(dict(row, cases=list(reversed(cases))))
    flow.finish(row)
    workflow.Attempt(flow.root.parent).finish(row)
    assert read(flow.status)["seq"] == 4
    result = read(flow.root / "integration.json")
    assert not result["accepted"]
    assert [item["parent"]["classification"] for item in result["effects"]] == [
        "unchanged"
    ] * 5


@pytest.mark.parametrize(
    "plan,repair,outcome",
    [(None, 0, "no_strategy"), (None, 0, "planning_invalid"), ("p", 1, "build_failed")],
)
def test_unmeasured(flow, plan, repair, outcome):
    flow.seal(dict(plan_id=plan, repair=repair, invalid=outcome == "planning_invalid"))
    with pytest.raises(ValueError):
        flow.envelope("implementation")
    if repair:
        assert flow.envelope("compile_fix")["role"] == "implementation"
    flow.finish(
        dict(
            operator="Exp",
            attempt=1,
            repair=repair,
            plan_id=plan,
            outcome=outcome,
            cases=[],
        )
    )
    assert read(flow.root / "integration.json")["effects"] == []


def test_seed_inheritance(tmp_path):
    initial = freeze(tmp_path / "initial", provider.GLM_MODEL, profile=runner.CLAUDE)
    child = freeze(tmp_path / "next", initial.model, previous=initial)
    child.check()
    assert runner.profile_for(child) == runner.CLAUDE
    assert read(child.root / "knowledge/cannbot.json") == workflow.identity()
    for skill in ("kernel-strategy", "kernel-implementation"):
        assert (child.root / "skills" / skill / "SKILL.md").read_text().count(
            "## CANNBot"
        ) == 1


def test_claude_accounting(tmp_path):
    log = io.StringIO()
    output = tmp_path / "answer"
    proc = SimpleNamespace(returncode=0)
    result = dict(
        type="result",
        subtype="success",
        usage=dict(
            input_tokens=4,
            cache_read_input_tokens=3,
            cache_creation_input_tokens=2,
            output_tokens=1,
        ),
        result="ok",
    )
    claude.finish(proc, log, output, None, "secret", json.dumps(result))
    assert json.loads(log.getvalue())["usage"]["input_tokens"] == 9
    assert output.read_text() == "ok"
    claude.finish(
        proc,
        log,
        output,
        None,
        "secret",
        json.dumps(dict(result, is_error=True, result="secret")),
    )
    assert (
        proc.returncode
        and "secret" not in log.getvalue()
        and output.read_text() == "ok"
    )


def test_audit_refuses_overwritten_verdict(flow):
    action = dict(plan_id=None, repair=0)
    flow.seal(action)
    row = dict(
        operator="Exp",
        attempt=0,
        repair=0,
        plan_id=None,
        outcome="no_strategy",
        cases=[],
    )
    flow.finish(row)
    specs = panel.targets(panel.resolve("Exp"))
    parent = dict(
        source_fingerprint="parent",
        panel=[
            dict(spec, elapsed_us=t)
            for spec, t in zip(specs, panel.initial_times("Exp"), strict=True)
        ],
    )
    flow.verify(action, row, parent)
    path = flow.root / "integration.json"
    save(path, dict(read(path), accepted=True))
    with pytest.raises(ValueError, match="integration receipt"):
        flow.verify(action, row, parent)


def test_operator_workflow_independent_of_harness(tmp_path):
    from open_science.agent_rsi.state import with_profile

    codex = freeze(tmp_path / "codex", "test")
    claude_state = with_profile(codex, tmp_path / "claude", runner.CLAUDE)
    for state in (codex, claude_state):
        assert workflow.enabled(state)
        assert read(state.root / "knowledge/cannbot.json") == workflow.identity()
    assert runner.profile_for(codex) is None
    assert runner.profile_for(claude_state) == runner.CLAUDE
    assert codex.id != claude_state.id
