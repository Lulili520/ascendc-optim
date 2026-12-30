"""Offline lifecycle tests, including contradictions and immutable run context."""

import pytest

from open_science.core.files import read, save
from open_science.knowledge.memory import checks, freeze, snapshot, update
from open_science.knowledge.selection import sections


def item(run, outcome="faster", task="a", source="p"):
    return dict(
        run=run,
        operation="op",
        outcome=outcome,
        kinds=["pipeline", "vectorize"],
        scope=dict(task=task, source=source),
    )


def test_publish_dispute_rollback_and_frozen_context(tmp_path):
    store = tmp_path / "memory"
    a, b = item("1"), item("2")
    assert update(store, [a, a])["states"] == {"pending": 1}
    assert snapshot(store) == (None, {})
    pending = update(store, [a], publish=True)
    assert not freeze(store, "a")["entries"]
    published = update(store, [a, b], publish=True)
    assert published["previous"] == pending["version"]
    assert published["states"] == {"active": 1}
    assert update(store, [b, a], publish=True)["added"] == 0
    frozen = freeze(store, "a")
    assert not freeze(store, "b")["entries"]
    assert not checks(frozen, "another-parent")
    hints = checks(frozen, "p")
    assert len(hints) == 1 and len(hints[0]["checks"]) == 2
    assert "outcome" not in hints[0] and "run" not in hints[0]
    conflict = update(store, [item("3", "slower")], publish=True)
    assert conflict["states"] == {"disputed": 1}
    assert not freeze(store, "a")["entries"]
    assert checks(frozen, "p") == hints
    update(store, [], activate=published["version"])
    assert freeze(store, "a") == frozen
    path = store / "versions" / (published["version"] + ".json")
    save(path, {**read(path), "facts": {}})
    with pytest.raises(ValueError, match="changed"):
        freeze(store, "a")


def test_memory_rejects_conflicting_duplicate(tmp_path):
    with pytest.raises(ValueError, match="inconsistent"):
        update(tmp_path, [item("1"), item("1", "slower")], publish=True)
    assert snapshot(tmp_path) == (None, {})


def test_static_section_selection():
    src = """
    // running scan, ReduceSum, cache, Mmad(
    const char* text = "PrefixScan";
    for (int i=0; i<n; ++i) { Exp(x, x, 32); }
    int bytes = 2 * elemSize + 2 * elemSize + 2 * 4;
    """
    assert set(sections(src)) == {
        "compatibility",
        "numerics",
        "bottleneck",
        "taxonomy",
        "contention",
        "elementwise",
        "transfer",
        "vector",
        "lifetime",
        "tiling",
        "abi",
    }
    assert "prefix-scan" in sections("CumSum(data);")
    assert "cube" in sections("for(int i=0;i<n;i++){ acc += a[i]*b[i]; }")
    assert "cube" in sections("Matmul<A,B> mm;")
    assert {"reduction", "residency"} <= set(sections("Softmax(x);"))


def test_retest_retains_history_and_can_reverse_hint(tmp_path):
    original = [item("1"), item("2"), item("3", "slower")]
    dispute = update(tmp_path, original, publish=True)
    (group,) = dispute["disputed"]
    fresh = update(tmp_path, (), retest=group, publish=True)
    assert fresh["states"] == {"pending": 1}
    assert not freeze(tmp_path, "a")["entries"]
    more = original + [item("4", "slower"), item("5", "slower")]
    result = update(tmp_path, more, publish=True)
    assert result["observations"] == 5 and result["added"] == 2
    assert freeze(tmp_path, "a")["entries"][0]["direction"] == "slower"
    assert len(snapshot(tmp_path)[1]["retired"]) == 3
    with pytest.raises(ValueError, match="disputed"):
        update(tmp_path, (), retest=group, publish=True)


def test_learn_cli_excludes_mock(monkeypatch, tmp_path, capsys):
    from open_science.cli import commands, entrypoint

    monkeypatch.setattr(commands, "PROJECT", tmp_path)
    save(tmp_path / "best.json", {})
    save(tmp_path / "summary.json", {"mode": "mock", "backend": "direct-launch-v1"})
    entrypoint(["learn", str(tmp_path), "--publish"])
    assert '"observations": 0' in capsys.readouterr().out
    assert not (tmp_path / "memory/active.json").exists()
    for args in ([], ["--publish"], [str(tmp_path), "--activate", "x"]):
        with pytest.raises(SystemExit):
            entrypoint(["learn", *args])


def test_initial_library_routes_modules_and_separates_diagnosis(tmp_path):
    import shutil
    from pathlib import Path

    from open_science import PROJECT
    from open_science.knowledge.catalog import Catalog

    root = tmp_path / "knowledge"
    shutil.copytree(PROJECT / "knowledge", root)
    catalog = Catalog(root)
    assert catalog.validate()["version"] == "3.0.0"
    plan = catalog.planning("Softmax(x);", "dav-2201")
    assert {"norm-softmax", "reduction", "residency", "cost-model"} <= plan[
        "core"
    ].keys()
    assert "window-pooling" not in plan["core"]
    assert "cube" not in plan["references"]
    assert "sdk-check" not in plan["core"]
    assert plan["references"]["transfer"]["topic"] == "DataCopyPad(ISASI)"
    assert "window-pooling" in catalog.planning("MaxPool(x);", "dav-2201")["core"]
    assert "prefix-scan" in sections("for(int i=0;i<n;++i){carry*=x(i); y(i)=carry;}")
    with pytest.raises(ValueError, match="unknown knowledge profile"):
        catalog.planning("Exp(x);", "missing")
    normal = catalog.implementation("dav-2201")
    repair = catalog.implementation("dav-2201", repair=True)
    assert all(Path(p).is_file() for p in repair)
    assert set(repair) - set(normal) == {str(root / catalog.diagnosis)}
    (root / "algorithm/cube.md").unlink()
    with pytest.raises(ValueError, match="missing"):
        catalog.validate()


def test_memory_questions_are_frozen_and_validated(tmp_path, monkeypatch):
    from open_science.knowledge import memory

    rules = memory.checklist()
    monkeypatch.setattr(memory, "checklist", lambda: rules)
    update(tmp_path, [item("1", "slower"), item("2", "slower")], publish=True)
    frozen = freeze(tmp_path, "a")
    question = rules["pipeline"]["slower"]
    assert question != rules["pipeline"]["faster"]
    rules["pipeline"]["slower"] = "新问题"
    assert checks(frozen, "p")[0]["checks"][0] == question
    assert checks(freeze(tmp_path, "a"), "p")[0]["checks"][0] == "新问题"
    monkeypatch.undo()
    del rules["pipeline"]["faster"]
    save(tmp_path / "memory/checks.json", rules)
    with pytest.raises(ValueError, match="pipeline"):
        memory.checklist(tmp_path)


def test_queue_selection_and_references():
    from open_science import PROJECT
    from open_science.knowledge.catalog import Catalog

    assert "queue" not in sections('// InitBuffer\n"TPipe";')
    plan = Catalog(PROJECT / "knowledge").planning(
        "TQue<QuePosition::VECIN, 1> q;", "dav-2201"
    )
    assert "depth" in plan["core"]["queue"]
    assert plan["references"]["queue"]["url"].endswith("_0137.html")
    assert plan["references"]["lifetime"]["url"].endswith("_0110.html")


@pytest.mark.parametrize("stage", ["planning", "implementation", "compile_fix"])
def test_agent_prompt_composition(stage):
    from open_science import PROJECT
    from open_science.cannbot.stages import prompt

    rendered = prompt("input.json", {"stage": stage})
    for name in ["common", stage]:
        assert (PROJECT / f"prompts/{name}.md").read_text().strip() in rendered
    assert ("memory_context" in rendered) == (stage == "planning")


def test_pinned_operator_topics_on_default_sources(tmp_path):
    from open_science import PROJECT
    from open_science.ascendc.contract import DATA
    from open_science.ascendc.patches import normalize
    from open_science.cannbench.providers import select
    from open_science.cannbot.stages import planning_contract, project_source
    from open_science.knowledge.catalog import Catalog

    catalog = Catalog(PROJECT / "knowledge")
    report = catalog.validate(DATA)
    assert report["operators"] == 60 and report["topics"] == 21
    for row in read(DATA / "operators.json")["operators"]:
        name = row["operator"]
        project = tmp_path / name
        normalize(PROJECT, {"source": select(row)[1]}, project)
        plan = planning_contract(project, "dav-2201", name)
        route = plan["route"]
        assert route["mode"] == "reviewed" and route["check"]
        assert set(route["topics"]) <= plan["core"].keys() == plan["rules"].keys()
        assert plan["rules"]["bottleneck"] == "diagnostic"
        if name in ("Gather", "Gcd", "Transpose"):
            assert not {"cube", "window-pooling"} & plan["core"].keys()
        if name == "Cummin":
            assert "最近" in route["check"] and "prefix-scan" in plan["core"]
        if name in ("Conv2D", "DepthwiseConv2D", "AggregateHidden"):
            assert "convolution" in plan["core"]
        if name == "Dilation2D":
            assert "window-pooling" in plan["core"]
        paths = catalog.implementation(
            "dav-2201", operator=name, source=project_source(project)
        )
        for key, file in catalog.modules.items():
            assert (str(catalog.root / file) in paths) == (
                key == "sdk-check" or key in plan["core"]
            )


def test_operator_knowledge_rejects_drift_and_falls_back():
    from open_science import PROJECT
    from open_science.ascendc.contract import DATA
    from open_science.knowledge.catalog import Catalog

    cat = Catalog(PROJECT / "knowledge")
    plan = cat.planning(
        "for(int i=0;i<n;++i){base+=coord*xs[i];} // Matmul(a);", "dav-2201", "NewTask"
    )
    assert plan["route"]["mode"] == "source"
    assert "cube" not in plan["core"]
    assert "4095" in plan["core"]["transfer"] and "2097151" in plan["core"]["transfer"]
    cat.operators["Exp"]["topics"] = ["sdk-check"]
    with pytest.raises(ValueError, match="route"):
        cat.validate(DATA)
    del cat.operators["Exp"]
    with pytest.raises(ValueError, match="snapshot"):
        cat.validate(DATA)


def test_stage_inputs_route_without_agent_or_device(tmp_path):
    from open_science.ascendc import contract as c
    from open_science.cannbot.stages import stage_input

    project = tmp_path / "Cummin_0"
    c.prepare(project, c.spec(c.entry("Cummin"), 4, {"soc": "Ascend910B2C"}))
    save(tmp_path / "hardware/device_0.json", {"identity": {"soc": "Ascend910B2C"}})
    save(
        project / "precision/precision.json",
        dict(input_metadata=[], output_shape=[], output_dtype=[]),
    )
    action = dict(project=project, version=0)
    _, plan = stage_input("Cummin", dict(action, stage="planning"), tmp_path)
    route = plan["knowledge_contract"]["route"]
    assert route["operator"] == "Cummin" and route["topics"] == ["prefix-scan"]
    for stage in ["implementation", "compile_fix"]:
        _, current = stage_input(
            "Cummin", dict(action, stage=stage, parent=project, child=project), tmp_path
        )
        assert current["knowledge_route"] == route
        assert any(p.endswith("prefix-scan.md") for p in current["knowledge"])
        assert not any(p.endswith("window-pooling.md") for p in current["knowledge"])
        assert any(
            p.endswith("implementation-diagnosis.md") for p in current["knowledge"]
        ) == (stage == "compile_fix")
