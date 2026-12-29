"""No credentials, model service, external benchmark or hardware required."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from open_science.agent_rsi import benchmark, scorecard
from open_science.agent_rsi.state import freeze, with_profile
from open_science.ascendc.contract import digest
from open_science.core.files import read, save
from open_science.harness import planning_packet, runner
from open_science.model_rsi import evaluation as model_eval


@pytest.mark.parametrize(
    "profile,model", [(runner.PLANNER, runner.MODEL), (runner.GLM, "glm-5.4")]
)
def test_only_planning_changes(tmp_path, monkeypatch, profile, model):
    base = freeze(tmp_path / "base", "cloud")
    mixed = with_profile(base, tmp_path / "mixed", profile)
    next_state = freeze(tmp_path / "next", "cloud", mixed)
    assert runner.profile_for(next_state) == profile
    assert runner.profile_for(base) is None
    calls = []

    def invoke(state, model, backend, *args):
        with backend as (config, env):
            calls.append((model, config == "planner"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "_invoke", invoke)
    monkeypatch.setattr(
        runner.provider,
        "relay",
        lambda model, local_planner=None, glm=False: nullcontext(
            ("planner" if local_planner or glm else "cloud", {})
        ),
    )
    monkeypatch.setattr(planning_packet, "prompt", lambda *a: "packet")
    monkeypatch.setattr(
        planning_packet, "response_schema", lambda data: {"type": "object"}
    )
    for role in ["planning", "implementation", "compile_fix", "critic", "evolution"]:
        stage = (
            ({"stage": role}, {}, None) if role not in ("critic", "evolution") else None
        )
        runner.run(
            next_state,
            cwd=tmp_path,
            message="test",
            log=SimpleNamespace(name=str(tmp_path / "log")),
            stage=stage,
            schema="test" if role == "evolution" else None,
        )
    assert calls == [(model, True)] + [("cloud", False)] * 4
    with pytest.raises(ValueError):
        runner.stage_models(profile, runner.MODEL)


def test_repairs_and_config_not_double_counted():
    def row(outcome, **kwargs):
        return dict(
            dict(
                operator="O", attempt=1, repair=0, id="test", cases=[], outcome=outcome
            ),
            **kwargs,
        )

    cases = [
        dict(
            case=i,
            actual="slower",
            predicted="tie",
            parent_us=1,
            elapsed_us=1.06 if i else 1.05,
        )
        for i in range(5)
    ]
    rows = [
        row("build_failed"),
        row(
            "accept",
            repair=1,
            cases=[
                dict(x, elapsed_us=0.9, actual="faster", predicted="faster")
                for x in cases
            ],
        ),
        row("no_improvement", cases=cases),
        row("no_improvement", review={"unconfirmed": True}, cases=cases),
        row("planning_invalid", failure_type="agent_config"),
    ]
    r = scorecard.report(
        {"O": {"rows": rows}},
        dict(tokens=20, speedup=1.1, operators_improved=1),
        dict(planning="test"),
    )
    assert r["excluded_config_rounds"] == 1
    assert r["agent_rsi"] == r["model_rsi"]
    assert set(r["agent_rsi"]) == {
        "compile_success_rate",
        "precision_success_rate",
        "token_efficiency",
        "optimization_success_rate",
    }
    assert r["agent_rsi"]["optimization_success_rate"] == scorecard.fraction(1, 3)
    assert r["agent_rsi"]["compile_success_rate"] == scorecard.fraction(2, 3)
    assert r["agent_rsi"]["precision_success_rate"] == scorecard.fraction(3, 3)
    assert r["agent_rsi"]["token_efficiency"]["value"] == 50000
    assert r["review_queue"][0]["missed_cases"] == 4
    with pytest.raises(ValueError):
        list(scorecard.rounds(rows[1:]))


def test_missing_labels_and_zero_support():
    assert scorecard.binary([])["recall"]["value"] is None
    assert scorecard.directions([])["macro_f1"] is None
    assert scorecard.binary([(True, False), (False, True)])["f1"] == 0
    assert scorecard.binary([(True, True), (True, False)])["f1"] == pytest.approx(2 / 3)


def item(op, child, ratio=1.0):
    return dict(
        id=child,
        source=child,
        family=op,
        context=dict(operator=op, parent=op),
        identity=op,
        edits=[child],
        ratio=ratio,
        answer=dict(
            regression=ratio > 1.05,
            directions={"1": "slower" if ratio > 1 else "faster"},
        ),
    )


def test_family_lineage_split_and_pair_filters():
    data = [item(x, x + "1") for x in "ABCDE"] + [item("A", "B")]
    split = benchmark.partitions(data)
    assert split["A"] == split["B"]
    assert split == benchmark.partitions(list(reversed(data)))
    assert set(split.values()) == {"train", "test", "validation"}
    data = [
        item("A", "a"),
        item("A", "b", 0.995),
        dict(item("A", "c", 1.3), identity="other-device"),
    ]
    inputs, _ = benchmark.build_split(data)
    assert not any(q["task"] == "pair" for q in inputs["questions"].values())


def test_blind_answers_and_integrity(tmp_path, monkeypatch):
    subset = tmp_path / "validation"
    data, labels = benchmark.build_split([item("A", "a", 0.8), item("A", "b", 1.2)])
    save(subset / "inputs.json", data)
    save(subset / "labels.json", labels)
    parts = dict(validation=dict(inputs=digest(data), labels=digest(labels)))
    save(tmp_path / "manifest.json", dict(subsets=parts, benchmark=digest(parts)))
    _, identity = model_eval.inputs(tmp_path, "validation")
    assert "evidence" not in str(data) and "regression" not in str(data)
    answers = {k: x["answer"] for k, x in labels.items()}
    path = tmp_path / "output.json"

    def grade():
        save(path, dict(identity, answers=answers, model="test", checkpoint="123"))
        return model_eval.score(tmp_path, "validation", path)

    r = grade()
    assert r["selection_accuracy"]["value"] == r["regression"]["f1"] == 1
    assert r["planning"]["invalid"]["value"] == 1
    assert model_eval.compare(r, r)["delta"]["macro_f1"] == 0
    with pytest.raises(ValueError):
        model_eval.compare(r, dict(r, subset="test"))
    uid = next(k for k, v in data["questions"].items() if v["task"] == "forecast")
    answers[uid] = None
    bad = grade()
    assert bad["invalid_answers"] == [uid]
    with pytest.raises(ValueError):
        model_eval.compare(bad, r)
    del answers[uid]
    with pytest.raises(ValueError, match="missing"):
        grade()
    save(subset / "inputs.json", {})
    with pytest.raises(ValueError, match="changed"):
        model_eval.inputs(tmp_path, "validation")


def test_local_prediction_resumes_without_answer_key(tmp_path, monkeypatch):
    data = dict(
        questions={k: dict(context="ctx", task="pair") for k in "ab"},
        contexts=dict(ctx={}),
    )
    monkeypatch.setattr(
        model_eval, "inputs", lambda *args: (data, dict(benchmark="id"))
    )
    monkeypatch.setattr(runner, "preflight", lambda profile: None)

    monkeypatch.setattr(model_eval, "ask", lambda item, text: "A")
    dest = tmp_path / "answer.json"
    assert model_eval.predict(tmp_path, "validation", dest, "v1", 1)["completed"] == 1
    with pytest.raises(ValueError):
        model_eval.predict(tmp_path, "validation", dest, "v2")
    model_eval.predict(tmp_path, "validation", dest, "v1")
    assert read(dest)["answers"] == {"a": "A", "b": "A"}


def test_shared_generation_metrics():
    def row(outcome, repair=0, **kwargs):
        return dict(outcome=outcome, repair=repair, **kwargs)

    rows = [
        row("planning_invalid"),
        row("no_strategy"),
        row("build_failed", error_signature="tensor_index"),
        row("precision_failed", repair=1),
        row("accept"),
    ]
    for r in (rows[2], rows[4]):
        r["agent_inputs"] = {"implementation": {"signatures": ["tensor_index"]}}
    shared = scorecard.rates(list(scorecard.rounds(rows)), 2_000_000)
    assert shared["optimization_success_rate"] == scorecard.fraction(1, 4)
    assert shared["compile_success_rate"] == scorecard.fraction(1, 2)
    assert shared["precision_success_rate"] == scorecard.fraction(1, 2)
    assert shared["token_efficiency"]["value"] == 0.5
    assert scorecard.rates([], 0)["token_efficiency"]["value"] is None
