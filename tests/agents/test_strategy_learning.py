import pytest

from open_science.core.files import read
from open_science.generations.evolution import validate
from open_science.generations.learning import calibration, measured_fact
from open_science.generations.relearn import rebuild
from open_science.generations.state import freeze


def trial(name, accepted, uid):
    return dict(
        id=uid,
        operator=name,
        family="test",
        pattern="elementwise",
        kinds=["data_transfer"],
        optimization=dict(
            primary="data_transfer",
            supporting=[],
            bottleneck=dict(category="dma_fragmentation"),
            resources=["UB"],
            mechanism="合并连续段",
            tradeoff="尾部代价",
        ),
        outcome="accept" if accepted else "no_improvement",
        regressions=[] if accepted else [5],
        cases=[
            dict(
                case=i,
                parent_us=100,
                elapsed_us=110 if i == 5 and not accepted else 90,
                predicted="tie",
                actual="slower" if i == 5 and not accepted else "faster",
                regression=i == 5 and not accepted,
                delta_pct=10 if i == 5 and not accepted else -10,
            )
            for i in range(1, 6)
        ],
    )


def test_contrasts_are_evidence_only_and_rollback_retains_facts(tmp_path):
    base = freeze(tmp_path / "init", "test")
    good = trial("Exp", True, "a")
    bad = trial("SwiGlu", False, "b")
    a = freeze(tmp_path / "a", "test", base, [good, dict(good, id="other")])
    assert not a.hints("Exp", "planning", "test")["strategy_evidence"]
    b = freeze(tmp_path / "b", "test", base, [bad, good], evidence=a)
    b.check()
    plan = b.hints("Exp", "planning", "test")
    assert plan["observations"] == []
    (profile,) = plan["strategy_evidence"]
    assert profile["support"] == 2 and profile["measured"] == 3
    assert profile["outcomes"] == {"accept": 2, "regression_limit": 1}
    assert profile["faster_but_over_limit"] == 1
    assert profile["examples"][1]["boundary"]["case"] == 5
    assert profile["examples"][1]["boundary"]["dtype"]
    assert plan["calibration"]["missed_slowdowns"] == 1
    assert "strategy_evidence" not in b.hints("Exp", "implementation", "test")
    assert not b.hints("Exp", "planning", "test", [dict(category="imbalance")])[
        "strategy_evidence"
    ]
    assert b.hints("Exp", "planning", "other", [dict(category="dma_fragmentation")])[
        "strategy_evidence"
    ]
    assert (
        "generation.strategy_evidence" in (b.root / "prompts/planning.md").read_text()
    )
    assert len(read(b.root / "memory/strategy.json")["profiles"]) == 1
    (b.root / "memory/strategy.json").write_text("{}")
    with pytest.raises(ValueError, match="state changed"):
        b.check()


def test_incomplete_and_unconfirmed_do_not_train():
    r = trial("Exp", False, "a")
    assert measured_fact(dict(r, review={"unconfirmed": True})) is None
    assert measured_fact(dict(r, cases=r["cases"][:4])) is None
    assert measured_fact(dict(r, cases=r["cases"][:1] * 5)) is None
    assert calibration(r["cases"])["matrix"]["tie"] == {"slower": 1, "faster": 4}
    lesson = dict(
        stage="planning",
        scope="family",
        evidence=["a", "b"],
        condition="条件",
        check="复核",
        replaces="",
    )
    examples = [dict(r, delta=[1] * 5), dict(r, id="b", operator="SwiGlu", delta=[])]
    with pytest.raises(ValueError, match="five-case"):
        validate(dict(lessons=[lesson]), examples, [])
    examples[1]["delta"] = [1] * 5
    assert validate(dict(lessons=[lesson]), examples, [])[0]["support"] == 2


def test_relearn_is_read_only(tmp_path):
    with pytest.raises(ValueError, match="new output"):
        rebuild(tmp_path, tmp_path / "nested")
    with pytest.raises(ValueError, match="new output"):
        rebuild(tmp_path / "source", tmp_path)


def test_generation_reports_slowdown_misses_and_regression_rates():
    from open_science.generations.evaluation import metrics

    rows = [
        dict(trial("Exp", accepted, uid), repair=0, prediction_hits=0)
        for accepted, uid in [(True, "a"), (False, "b")]
    ]
    stats = metrics({"Exp": dict(rows=rows, speedup=1.1, tokens=100, seconds=1)})
    assert stats["slowdown_miss_rate"] == 1
    assert stats["regression_rate"] == 0.5
    assert stats["prediction_calibration"]["limit_cases"] == 1


def test_planning_method_grounding_and_feedback(tmp_path):
    from open_science.generations import methods
    from open_science.generations.evolution import screen, stratum

    rows = [
        trial("Exp", True, "a"),
        trial("SwiGlu", True, "b"),
        trial("Exp", False, "c"),
    ]
    sample = [
        dict(r, stratum=stratum(r), delta=[x["delta_pct"] for x in r["cases"]])
        for r in rows
    ]
    lesson = dict(
        stage="planning",
        condition="连续行",
        check="比较搬运次数",
        scope="family",
        replaces="",
        method={k: "合并连续段" for k in methods.FIELDS},
        evidence=["a", "b", "c"],
    )
    assert methods.method_groups(sample) == [lesson["evidence"]]
    selected, rejected = screen(
        dict(lessons=[dict(lesson, evidence=["a", "b"]), lesson]), sample, []
    )
    assert len(rejected) == 1 and selected["lessons"] == [lesson]
    for change in [
        dict(stratum="unconfirmed"),
        dict(optimization=dict(rows[2]["optimization"], supporting=["tiling"])),
    ]:
        with pytest.raises(ValueError):
            validate(selected, [*sample[:2], dict(sample[2], **change)], [])
    with pytest.raises(ValueError, match="independent"):
        validate(selected, [sample[0], dict(sample[1], operator="Exp"), sample[2]], [])
    result = validate(selected, sample, [])
    state = freeze(
        tmp_path / "candidate", "test", freeze(tmp_path / "init", "test"), rows, result
    )
    (method,) = state.hints("Exp", "planning", "test")["lessons"]
    assert method["trials"][-1]["outcome"] == "regression_limit"
    assert (
        state.hints("Exp", "planning", "test", routes=[dict(category="other")])[
            "lessons"
        ]
        == []
    )
    assert not state.hints("Exp", "implementation", "test")["lessons"]
    uid = method["id"]
    shown = dict(rows[0], retrieved=[uid])
    cited = dict(shown, selection=method["citation"])
    failed = dict(rows[2], retrieved=[uid], selection=method["citation"])
    report = methods.review(
        result, [shown, cited, failed, dict(failed, review=dict(unconfirmed=True))]
    )
    assert report[uid] == dict(
        shown=4,
        cited=3,
        accepted=[dict(operator="Exp", id="a")],
        rejected=[dict(operator="Exp", id="c")],
    )
    with pytest.raises(ValueError, match="unrelated"):
        validate(
            dict(lessons=[dict(lesson, method=None, replaces=uid)]), sample, result
        )
    replacement = validate(
        dict(lessons=[dict(lesson, check="比较尾块", replaces=uid)]), sample, result
    )
    assert len(replacement) == 1 and replacement[0]["id"] != uid
    # A display, an unconfirmed result and repeat failures on one operator
    # do not suspend a method. Confirmed citations persist across generations.
    first = freeze(
        tmp_path / "first",
        "test",
        state,
        [
            dict(failed, id="d"),
            dict(failed, id="e"),
            dict(failed, id="f", operator="SwiGlu", review=dict(unconfirmed=True)),
            dict(failed, id="g", operator="SwiGlu", selection=""),
        ],
    )
    assert first.hints("Exp", "planning", "test")["lessons"]
    second = freeze(
        tmp_path / "second", "test", first, [dict(failed, id="h", operator="SwiGlu")]
    )
    assert second.hints("Exp", "planning", "test")["lessons"] == []
    ledger = read(second.root / "memory/agent_update.json")
    assert ledger["methods"][uid]["status"] == "disputed"
    assert {x["id"] for x in ledger["methods"][uid]["rejected"]} == {"d", "e", "h"}
    revised = freeze(tmp_path / "revised", "test", second, [], replacement)
    assert (
        revised.hints("Exp", "planning", "test")["lessons"][0]["id"]
        == replacement[0]["id"]
    )
    assert read(revised.root / "memory/agent_update.json")["superseded"] == {
        uid: replacement[0]["id"]
    }


def test_recurring_compiler_diagnostics(tmp_path):
    from open_science.agents.codex import generation_hints
    from open_science.generations.adaptation import recurring

    initial = freeze(tmp_path / "initial", "test")
    error = "no matching function for call to 'AscendC::DataCopy' unrelated raw text"

    def failure(name, uid, **fields):
        return dict(
            trial(name, True, uid),
            outcome="build_failed",
            cases=[],
            diagnostic=error + uid,
            **fields,
        )

    rows = [
        failure("Exp", "1"),
        failure("Exp", "2"),
        failure("SwiGlu", "3", failure_type="agent_config"),
    ]
    a = freeze(tmp_path / "a", "test", initial, rows)
    assert not recurring(rows)
    assert not a.hints("Exp", "implementation", "test")["checks"]
    b = freeze(tmp_path / "b", "test", a, [failure("SwiGlu", "4")])
    action = dict(
        stage="compile_fix", agent_state=b, family="other", compiler_diagnostic=error
    )
    (hit,) = generation_hints("x", action)["observations"]
    assert hit["failure"] == "api:DataCopy" and hit["support"] == 2
    assert not generation_hints(
        "x", dict(action, compiler_diagnostic=error.replace("DataCopy", "Cast"))
    )["observations"]
    assert not b.hints("Exp", "planning", "test")["observations"]
    assert b.hints("Exp", "implementation", "test")["observations"]
    skill = (b.root / "skills/kernel-implementation/SKILL.md").read_text()
    assert "unrelated raw text" not in skill
    assert skill.count("<!-- generation compile_fix -->") == 1
    assert "首条编译错误" in (b.root / "prompts/compile_fix.md").read_text()
    (b.root / "memory/agent_update.json").write_text("{}")
    with pytest.raises(ValueError, match="agent state changed"):
        b.check()


def test_repeated_api_incidents_keep_paired_evidence_within_budget():
    from open_science.generations.adaptation import recurring
    from open_science.generations.evolution import examples

    rows = []
    for n in range(60):
        name = f"op{n}"
        rows.append(trial(name, True, name))
        rows.append(dict(trial(name, False, f"loss{n}"), regressions=[]))
        if n >= 58:
            rows.append(
                dict(
                    trial(name, True, f"api{n}"),
                    outcome="build_failed",
                    cases=[],
                    diagnostic="no matching function for call to 'DataCopy'",
                )
            )
    incidents = recurring(rows)
    assert incidents[0]["signature"] == "api:DataCopy"
    sample = examples(rows, incidents)
    assert len(sample) == 100
    assert len({x["operator"] for x in sample}) == 60
    assert {"api58", "api59"} <= {x["id"] for x in sample}
