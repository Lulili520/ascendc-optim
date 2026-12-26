import json
import shutil
from types import SimpleNamespace

import pytest

from open_science import PROJECT
from open_science.agents import exploration as ex
from open_science.agents.bottleneck import hypotheses
from open_science.ascendc import contract as c
from open_science.core.files import save
from open_science.generations.state import rank_lessons


def trial(i):
    return dict(
        attempt=i,
        source_fingerprint=str(i),
        outcome="regression_limit",
        changes=["copy"],
        speedup=0.99,
        kinds=["data_layout"],
        cases=[
            dict(
                case=j,
                elapsed_us=t,
                parent_us=100,
                delta_pct=t - 100,
                regression=t > 105,
                speedup=100 / t,
            )
            for j, t in enumerate([90, 115, 100, 100, 100])
        ],
    )


def test_branch_requires_mixed_measured_signal():
    row = dict(attempt=0, source="0", outcome="no_improvement")
    facts = dict(current_best=dict(source_fingerprint="parent"), history=[trial(0)])
    assert ex.opportunities(facts, [row])[2]["attempt"] == 0
    for extra in (
        dict(source="changed"),
        dict(continued_from=0),
        dict(review=dict(unconfirmed=True)),
    ):
        assert not ex.opportunities(facts, [dict(row, **extra)])[2]
    facts["history"].append(dict(outcome="faster"))
    assert not ex.opportunities(facts, [row])[2]


def test_branch_replays_kernel_only(tmp_path):
    parent = tmp_path / "base"
    for name in ("op_host", "op_kernel"):
        (parent / name).mkdir(parents=True)
        (parent / name / "k.cpp").write_text("void f(){}")
    prev = tmp_path / "0" / "X_1"
    target = tmp_path / "2" / "X_1"
    shutil.copytree(parent, prev)
    shutil.copytree(parent, target)
    save(prev.parent / "action.json", dict(plan_id="old"))
    kernel = prev / "op_kernel/k.cpp"
    kernel.write_text("void f(){run();}")
    save(prev / "precision/pass.json", dict(status="PASS"))
    old = dict(
        version=0,
        source=c.fingerprint(parent),
        strategy=dict(strategy=dict(targets=["op_kernel/k.cpp::f"])),
    )
    session = SimpleNamespace(
        name="X", folder=lambda i: tmp_path / str(i), read_plan=lambda k: old
    )
    t = dict(trial(0), source_fingerprint=c.fingerprint(prev))
    offer = ex.branch_offer(session, parent, 0, t)
    ex.seed_child(session, dict(branch=offer), parent, target)
    assert c.fingerprint(target) == c.fingerprint(prev) != c.fingerprint(parent)
    assert not (target / "precision").exists()
    kernel.write_text("tampered")
    with pytest.raises(ValueError, match="changed exploration"):
        ex.seed_child(session, dict(branch=offer), parent, target)


def test_critic_once_on_current_parent(monkeypatch, tmp_path):
    def mock(cmd, **kw):
        assert "read-only" in cmd and '"0": -10' in kw["input"]
        kw["stdout"].write(
            json.dumps(
                dict(
                    type="turn.completed", usage=dict(input_tokens=10, output_tokens=3)
                )
            )
            + "\n"
        )
        from pathlib import Path

        Path(cmd[cmd.index("--output-last-message") + 1]).write_text("复核分块")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ex.subprocess, "run", mock)
    state = SimpleNamespace(model="mock", root=PROJECT)
    session = SimpleNamespace(agent_state=state, fixed=True)
    facts = dict(
        current_best=dict(source_fingerprint="parent"), history=[trial(0), trial(1)]
    )
    rows = [
        dict(attempt=i, regressions=[1], outcome="no_improvement", source=str(i))
        for i in range(2)
    ]
    report = dict(operator="X", priorities=dict(deferred=[]), hypotheses=[])
    monkeypatch.setattr(ex, "branch_offer", lambda *args: None)
    ex.enrich(session, tmp_path, None, 0, report, facts, rows)
    assert report["priorities"].pop("critic")["tokens"] == 13
    rows[0]["critic_parent"] = "parent"
    ex.enrich(session, tmp_path, None, 0, report, facts, rows)
    assert "critic" not in report["priorities"]


def test_rejected_trace_has_provenance():
    t = trial(3)
    t["cases"][0]["pipeline"] = dict(
        status="observed",
        sha256="old",
        kernels=[dict(name="past", counters={"aiv_vec_time(us)": 2})],
    )
    point = dict(
        case=0,
        pipeline={"status": "not_collected"},
        current=dict(elapsed_us=10),
        kernels=dict(kernel_counts=[1], block_counts=[], engines=[], top_kernels=[]),
    )
    hs = hypotheses([point], dict(history=[t]), {})
    h = next(h for h in hs if h["topic"] == "核内流水依赖")
    assert h["evidence"]["attempt"] == 3 and h["evidence"]["source"] == "3"
    report = dict(
        hypotheses=hs,
        priorities=dict(
            rounds_since_accept=2,
            measured_combinations=[1],
            priority_cases=[dict(case=3)],
        ),
    )
    plan = dict(
        optimization=dict(bottleneck=dict(category="dependency", confidence="low"))
    )
    assert ex.probe_case(report, plan) is None
    report["hypotheses"] = []
    assert ex.probe_case(report, plan) == 3


def test_sparse_retrieval():
    rows = [
        dict(condition="分核", check="核间负载"),
        dict(condition="Gather", check="索引对齐"),
    ]
    assert rank_lessons("Gather 子地址对齐", rows)[0] == rows[1]


def test_one_copy_of_statistics():
    from open_science.agents.search import compact

    point = dict(
        case=1, elapsed_us=2, step_kernel_us=[2] * 5, kernels={"kernel_counts": [1]}
    )
    context = dict(
        current_best=dict(panel=[point]),
        history=[],
        representative_baseline={"cases": [point]},
    )
    data = dict(
        reflections=[], performance_context=context, bottleneck={"statistics": [point]}
    )
    compact(data)
    lean = data["performance_context"]
    assert "representative_baseline" not in lean
    assert lean["current_best"]["panel"][0]["kernels"] == point["kernels"]
    assert "step_kernel_us" not in lean["current_best"]["panel"][0]
    assert context["representative_baseline"]["cases"][0]["step_kernel_us"] == [2] * 5
