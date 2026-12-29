"""CPU-only lifecycle tests. No models or device commands."""

import base64
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from open_science import openrsi as gen
from open_science.agent_rsi import controller as learning
from open_science.agent_rsi.evaluation import retrospective
from open_science.agent_rsi.state import freeze
from open_science.ascendc import panel, workspace
from open_science.cannbot import stages
from open_science.core.files import read, save
from open_science.operator_rsi import pool


def test_generation_layout():
    layout = gen.design()
    assert layout["planning_rounds"] == 300 and layout["comparison_rounds"] == 0
    assert layout["physical_cards"] == [6, 13, 14, 15]
    assert layout["rounds"] == 5


def test_state_conflict(tmp_path):
    base = freeze(tmp_path / "base", "test")

    def fact(i, outcome):
        return dict(
            operator=str(i),
            id=str(i),
            family="a",
            pattern="elementwise",
            kinds=["pipeline"],
            outcome=outcome,
            regressions=[],
        )

    a = freeze(tmp_path / "A", "test", base, [fact(1, "accept"), fact(2, "accept")])
    assert a.hints("1", "planning", "a")["observations"]
    b = freeze(tmp_path / "B", "test", a, [fact(3, "no_improvement")])
    assert not b.hints("3", "planning", "a")["observations"]
    assert read(b.root / "memory/observations.json")[0]["status"] == "disputed"
    rolled = freeze(
        tmp_path / "rolled", "test", base, [fact(4, "no_improvement")], evidence=b
    )
    facts = read(rolled.root / "memory/observations.json")[0]
    assert facts["support"] == 4 and facts["status"] == "disputed"
    (a.root / "prompts/planning.md").write_text("tampered")
    with pytest.raises(ValueError):
        a.check()
    base.check()


def test_retrospective():
    def result(start, value):
        return dict(
            best=value,
            baseline=start,
            speedup=start / value,
            rows=[
                dict(
                    operator="a",
                    repair=0,
                    outcome="accept" if value < start else "no_improvement",
                    cases=[dict(delta_pct=0)],
                    regressions=[],
                    prediction_hits=0,
                )
            ],
            tokens=1,
            seconds=1,
        )

    first = retrospective({"a": result(10, 8)}, None)
    assert first["accept"] is None
    second = retrospective({"a": result(8, 5)}, first)
    assert second["accept"] and second["cumulative_speedup"] == 2
    assert second["metrics"]["speedup"] == 1.6
    expensive = dict(result(8, 5), tokens=2)
    assert retrospective({"a": expensive}, first)["failed_checks"] == [
        "token_efficiency"
    ]
    reference = dict(first, metrics=dict(first["metrics"], repeated_failure_rate=0))
    trial = result(8, 8)
    trial["rows"][0].update(
        outcome="build_failed",
        cases=[],
        error_signature="tensor_index",
        agent_inputs={"implementation": {"signatures": ["tensor_index"]}},
    )
    # An older reference may include retired metrics.
    decision = retrospective({"a": trial}, reference)
    assert set(decision["checks"]) == {
        "compile_success_rate",
        "precision_success_rate",
        "optimization_success_rate",
        "token_efficiency",
    }
    assert "compile_success_rate" in decision["failed_checks"]
    assert not retrospective({"a": result(8, 8)}, first)["accept"]
    with pytest.raises(ValueError):
        retrospective({"a": result(10, 5)}, first)


def test_examples_cover_every_operator():
    from open_science.agent_rsi.evolution import examples

    rows = [
        dict(
            operator=str(i),
            id=f"{i}-{j}",
            family="a",
            pattern=None,
            kinds=[],
            outcome=str(j % 3),
            regressions=[],
            cases=[],
        )
        for i in range(60)
        for j in range(10)
    ]
    sample = examples(rows)
    assert len(sample) == 100
    assert {r["operator"] for r in sample} == {str(i) for i in range(60)}


def test_agent_rollback_and_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(gen, "preflight", lambda profile: None)
    calls = []

    def simulate(root, names, device, state, prior=None):
        assert state.rounds == 5
        calls.append((root, state.id, prior))
        for name in names:
            save(root / name / "complete.json", dict(winner="winner"))
        assert root.name == "operators" and len(names) == 60
        start, best = [(10, 9), (9, 9), (9, 8), (8, 7)][len(calls) - 1]
        return {
            name: dict(
                run=name,
                seconds=1,
                winner="winner",
                baseline=start,
                best=best,
                speedup=start / best,
                tokens=1,
                rows=[
                    dict(
                        operator=name,
                        id=f"{name}-{i}",
                        family="example",
                        pattern=None,
                        kinds=[],
                        outcome="accept"
                        if i == 0 and best < start
                        else "no_improvement",
                        repair=0,
                        cases=[dict(delta_pct=0)],
                        regressions=[],
                        prediction_hits=0,
                    )
                    for i in range(state.rounds)
                ],
            )
            for name in names
        }

    monkeypatch.setattr(pool, "batch", simulate)
    model_calls = []

    def run_cycle(cmd, **kwargs):
        model_calls.append(cmd)
        assert len(calls) in (2, 4)
        assert [Path(x).name for x in cmd[4:6]] == [
            f"generation_{i:03d}" for i in range(len(calls) - 2, len(calls))
        ]
        assert "--train" in cmd and "--execute" in cmd
        save(
            Path(cmd[cmd.index("--work") + 1]) / "progress.json",
            dict(training=dict(mode="waiting_for_data")),
        )

    monkeypatch.setattr(gen.schedule, "subprocess", SimpleNamespace(run=run_cycle))

    def proposal(root, state, rows):
        assert len(rows) == 300 and len({r["operator"] for r in rows}) == 60
        assert (root / "assessment.json").exists()
        return []

    monkeypatch.setattr(learning, "propose", proposal)
    device = SimpleNamespace(host="offline", checkout="fixture")
    root = tmp_path / "run"
    s = gen.conduct(root, device, "test", 1)
    assert len(calls) == 1 and calls[0][1] == s["state"] != s["next_candidate"]
    assert read(root / "generation_000/assessment.json")["accept"] is None
    assert gen.conduct(root, device, "test", 1) == s and len(calls) == 1
    with pytest.raises(ValueError):
        gen.conduct(root, device, "changed", 1)
    assert not model_calls
    second = gen.conduct(root, device, "test", 2)
    assert second["model_cycles"][0]["status"] == "waiting_for_data"
    assert len(calls) == 2 and calls[1][2] == root / "generation_000/operators"
    assert second["evaluated"] == s["next_candidate"] and second["state"] == s["state"]
    assert not read(root / "generation_001/assessment.json")["accept"]
    third = gen.conduct(root, device, "test", 3)
    assert third["state"] == second["next_candidate"] == calls[2][1]
    assert read(root / "generation_002/assessment.json")["accept"]
    assert gen.conduct(root, device, "test", 3) == third and len(calls) == 3
    assert len(model_calls) == 1
    fourth = gen.conduct(root, device, "test", 4)
    assert len(model_calls) == 2 and len(fourth["model_cycles"]) == 2
    assert len(calls) == 4
    monkeypatch.setattr(
        gen, "preflight", lambda profile: pytest.fail("unnecessary inference preflight")
    )
    assert gen.conduct(root, device, "test", 4) == fourth and len(model_calls) == 2


def write_proposal(dest, skip):
    cases = [r["case"] for r in panel.targets(panel.resolve("Exp"))]
    target = "op_kernel/exp_kernel.cpp::exp_kernel"
    decision = dict(
        version=3,
        observations=[dict(case=str(cases[0]), signal="test")],
        alternatives=[dict(mechanism="fuse", tradeoff="space")],
        choice=None,
        reason="fixture",
        next_check="test",
        design=None,
        experiment=None,
    )
    if not skip:
        save(
            dest / "planning.json",
            dict(
                pattern="elementwise",
                work=dict(current={"gm_bytes": 20}, target={"gm_bytes": 10}),
            ),
        )
        decision.update(
            choice=0,
            design=dict(
                optimization=dict(
                    primary="fusion",
                    supporting=["data_reuse"],
                    bottleneck=dict(
                        category="intermediate_io",
                        confidence="low",
                        evidence=["temporary"],
                    ),
                    resources=["GM"],
                    mechanism="fuse",
                    expected_effects=[dict(metric="gm_bytes", direction="decrease")],
                    tradeoff="storage",
                ),
                task="fixture",
                current="now",
                problem="slow",
                solution="fuse",
                derivation="test",
                boundaries="test",
                evidence=[dict(symbol=target, fact="test", cost="1")],
                edits=[dict(target=target, before="a", after="b")],
                invariants=[dict(object="test", constraint="test")],
            ),
            experiment=dict(
                hypothesis="test",
                bottleneck="test",
                risk="test",
                validation="test",
                falsifier="slower",
                effects={str(c): "faster" for c in cases},
            ),
        )
    save(dest / "proposal.json", decision)


class Offline:
    def __init__(self, root):
        self.root = root
        self.record = panel.resolve("Exp")
        self.calls = 0

    def sdk(self, *args):
        for folder in ("include", "impl"):
            (self.root / folder).mkdir(exist_ok=True)
        return self.root

    def request(self, req):
        if req["action"] == "probe":
            meta = self.record["cases"][0]["meta"]
            return dict(
                meta_json=json.dumps(meta),
                measurement_id=panel.c.digest(meta),
                hardware=dict(identity=meta["runtime"]["identity"]),
                sdk="fixture",
            )
        self.calls += 1
        fp = req["fingerprint"]
        results = []
        for row in self.record["cases"]:
            r = deepcopy(row["receipt"])
            files = {
                "kernel_details.csv": b"Duration(us)\n1\n",
                "api_statistic.csv": b"test",
            }
            checksum = hashlib.sha256(
                b"".join(k.encode() + b"/.\0" + v for k, v in files.items()) * 5
            ).hexdigest()
            r["samples"] = [
                {k: base64.b64encode(v).decode() for k, v in files.items()}
            ] * 5
            for k in ("command_pass", "precision", "latency"):
                r[k]["source_fingerprint"] = fp
            r["latency"].update(
                evidence_sha256=checksum, step_kernel_us=[1.0] * 5, elapsed_us=1.0
            )
            results.append(r)
        return dict(results=results)


def test_inherit_patch_and_all_receipts(tmp_path, monkeypatch):
    device = Offline(tmp_path)
    state = freeze(tmp_path / "state", "test")
    monkeypatch.setattr(workspace, "strategy_ok", lambda p: True)
    monkeypatch.setattr(workspace, "implementation_ok", lambda a, b: True)

    def simulated(agent_state, *, cwd, log, **kwargs):
        assert agent_state.model == "test"
        dest = cwd
        log.write('{"type":"turn.completed","usage":{"input_tokens":1}}\n')
        if dest.name == "strategy":
            payload = read(next(dest.parent.parent.rglob("*.planning.input.json")))
            assert payload["generation"]["state"] == state.id
            assert payload["cannbot"]["role"] == "analysis"
            assert "ops-perf-analysis" in kwargs["message"]
            assert len(payload["bottleneck"]["statistics"]) == 5
            assert (
                read(Path(payload["bottleneck_report"]))["priorities"]
                == payload["search"]
            )
            assert payload["output"] == str(dest / "proposal.json")
            write_proposal(dest, bool(device.calls))
        else:
            file = dest / "op_kernel/exp_kernel.cpp"
            file.write_bytes(file.read_bytes() + b"\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stages.runner, "run", simulated)
    first = pool.execute_one(tmp_path / "A", "Exp", device, state, None)
    assert first["best"] == 1 and first["rows"][0]["prediction_hits"] == 5
    assert first["rows"][0]["optimization"]["primary"] == "fusion"
    carry = read(tmp_path / "A/winner.json")
    assert carry["memory"][0]["confirmed"]
    from open_science.operator_rsi.verification import verify_all

    save(tmp_path / "operators/Exp/winner.json", carry)
    save(
        tmp_path / "decision.json",
        dict(mode="inherited_kernels", winners={"Exp": first["winner"]}),
    )
    assert verify_all(tmp_path, tmp_path / "out") == dict(
        operators=1, reuse=5, remaining=15
    )
    second = pool.execute_one(tmp_path / "B", "Exp", device, state, carry)
    assert second["baseline"] == 1 and second["best"] == 1 and device.calls == 1
    assert first["winner"] == second["winner"]
    check_final_cases(tmp_path, carry)
    carry["fingerprint"] = "x"
    with pytest.raises(ValueError):
        pool.execute_one(tmp_path / "C", "Exp", device, state, carry)


def test_evolution_evidence_and_recovery(tmp_path, monkeypatch):
    from open_science.agent_rsi import evolution

    state = freeze(tmp_path / "base", "test")
    rows = [
        dict(
            operator=str(i),
            id=str(i),
            family="red",
            pattern="reduction",
            kinds=["pipeline"],
            outcome="accept",
            regressions=[],
            cases=[],
        )
        for i in range(2)
    ]
    lesson = dict(
        stage="implementation",
        scope="family",
        condition="reduction",
        check="check alignment",
        evidence=["0", "1"],
        replaces="",
    )

    def fake(agent_state, *, cwd, output, **kw):
        assert cwd and "stage" not in kw
        save(output, dict(lessons=[lesson]))

    monkeypatch.setattr(evolution.runner, "run", fake)
    result = evolution.propose(tmp_path, state, rows)
    monkeypatch.setattr(
        evolution.runner, "run", lambda *a, **kw: pytest.fail("duplicate proposal")
    )
    assert result[0]["support"] == 2
    with pytest.raises(ValueError):
        evolution.validate(
            dict(lessons=[lesson]), [dict(r, stratum="unconfirmed") for r in rows], []
        )
    assert evolution.propose(tmp_path, state, rows) == result
    proposed = freeze(tmp_path / "candidate", "test", state, rows, result)
    assert proposed.hints("x", "implementation", "red")["lessons"] == result
    assert not proposed.hints("x", "planning", "red")["lessons"]
    for bad in [["0"], ["0", "missing"]]:
        with pytest.raises(ValueError):
            evolution.validate(dict(lessons=[dict(lesson, evidence=bad)]), rows, [])


def test_worker_uses_card_lock_and_restores_global(tmp_path, monkeypatch):
    from open_science.ascendc.npu import worker

    original = tmp_path / "device_validation.lock"
    monkeypatch.setattr(worker.stage, "LOCK", original)
    monkeypatch.setattr(
        worker.hardware, "device_identity", lambda i: dict(physical_npu=13)
    )
    monkeypatch.setattr(worker, "handle", lambda request: worker.stage.LOCK.name)
    req = dict(action="evaluate", logical_device=5, group=[dict(physical_npu=13)])
    assert worker.main(req) == "device_validation.npu13.lock"
    assert worker.stage.LOCK == original
    with pytest.raises(ValueError):
        worker.main(dict(req, group=[dict(physical_npu=14)]))
    assert worker.stage.LOCK == original


def test_batch_card_parallelism_and_incomplete_gate(tmp_path, monkeypatch):
    from threading import Barrier

    rendezvous = Barrier(4, timeout=5)
    names = {}
    for name, specs in gen.design()["tasks"].items():
        names.setdefault(specs[0]["physical_npu"], name)

    def job(root, name, *_):
        rendezvous.wait()
        if name == names[13]:
            raise RuntimeError("simulated device problem")
        return dict(speedup=1, run=name)

    monkeypatch.setattr(pool, "execute_one", job)
    with pytest.raises(RuntimeError, match="incomplete batch"):
        pool.batch(tmp_path, list(names.values()), None, None)
    progress = read(tmp_path / "progress.json")
    assert progress[names[13]]["status"] == "blocked"
    assert sum(p["status"] == "done" for p in progress.values()) == 3


def test_sdk_hard_links_and_cache(tmp_path):
    from open_science.ascendc.device import Device

    device = Device("fixture", "fixture")
    device.prefix = ["bash", "-c"]
    for name in ("include", "impl"):
        (tmp_path / name).mkdir()
    header = tmp_path / "include/common.h"
    header.write_text("test")
    (tmp_path / "impl/common.h").hardlink_to(header)
    cache = device.sdk(str(tmp_path), tmp_path / "cache")
    assert (cache / "impl/common.h").read_text() == "test"
    assert not (cache / "impl/common.h").samefile(cache / "include/common.h")
    assert device.sdk("missing", cache) == cache


def test_sdk_unsafe_entry(tmp_path, monkeypatch):
    import tarfile

    from open_science.ascendc.device import Device

    def invalid(*args, stdout, **kwargs):
        with tarfile.open(fileobj=stdout, mode="w:gz") as archive:
            archive.addfile(tarfile.TarInfo("include/../../bad"))

    monkeypatch.setattr("subprocess.run", invalid)
    with pytest.raises(ValueError, match="unexpected SDK entry"):
        Device("fixture", "fixture").sdk("sdk", tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_invalid_planning_retry_and_audit(tmp_path, monkeypatch):
    device = Offline(tmp_path)
    state = freeze(tmp_path / "state", "test")
    calls = []

    def planner(folder, name, action):
        from open_science.core.cost import ResourceUsage

        calls.append(action.get("validation_feedback"))
        write_proposal(action["project"] / "strategy", True)
        return ResourceUsage(tokens=5, llm_calls=1)

    monkeypatch.setattr("open_science.cannbot.idea.agent", planner)
    monkeypatch.setattr(workspace, "strategy_ok", lambda p: len(calls) > 2)
    monkeypatch.setattr(
        "open_science.cannbot.drafts.diagnostics", lambda p: ["missing proof"]
    )
    run = pool.execute_one(tmp_path / "A", "Exp", device, state, None)
    assert calls[:2] == [None, ["missing proof"]]
    assert len(calls) == 11 and run["tokens"] == 55
    assert run["rows"][0]["outcome"] == "planning_invalid"
    assert run["rows"][1]["outcome"] == "no_strategy"
    assert gen.metrics({"Exp": run})["first_compile_rate"] is None


def test_resume_null_plans_checks_pins(tmp_path, monkeypatch):
    from dataclasses import replace

    from open_science.core.cost import ResourceUsage

    device = Offline(tmp_path)
    state = freeze(tmp_path / "state", "test")
    calls = []

    def planner(folder, name, action):
        calls.append(name)
        write_proposal(action["project"] / "strategy", True)
        return ResourceUsage(tokens=7, llm_calls=1)

    monkeypatch.setattr("open_science.cannbot.idea.agent", planner)
    old = tmp_path / "old" / "Exp"
    pool.execute_one(old, "Exp", device, state, None)
    resumed = replace(state, recovery=old.parent)
    output = pool.execute_one(tmp_path / "new", "Exp", device, resumed, None)
    assert len(calls) == 10 and output["tokens"] == 70
    assert read(tmp_path / "new/attempts/9/recovery.json")["plan_id"] is None
    pin = old / "pinned.json"
    save(pin, dict(read(pin), hardware={"identity": "changed"}))
    pool.execute_one(tmp_path / "different", "Exp", device, resumed, None)
    assert len(calls) == 20


def test_static_rejection_replans(tmp_path, monkeypatch):
    from open_science.core.cost import ResourceUsage

    device = Offline(tmp_path)
    state = freeze(tmp_path / "state", "test")

    def planner(folder, name, action):
        dest = action["project"] / "strategy"
        if action["reflections"]:
            assert action["reflections"][0]["outcome"] == "implementation_invalid"
        write_proposal(dest, bool(action["reflections"]))
        return ResourceUsage(tokens=1, llm_calls=1)

    monkeypatch.setattr("open_science.cannbot.idea.agent", planner)
    monkeypatch.setattr(
        "open_science.cannbot.execute.agent",
        lambda *a, **kw: ResourceUsage(tokens=1, llm_calls=1),
    )
    monkeypatch.setattr(workspace, "strategy_ok", lambda p: True)
    run = pool.execute_one(tmp_path / "test", "Exp", device, state, None)
    assert len(run["rows"]) == 10 and device.calls == 0
    assert run["rows"][0]["outcome"] == "implementation_invalid"
    assert run["rows"][0]["diagnostic"]
    assert gen.metrics({"Exp": run})["precision_rate"] is None


def test_sparse_candidate_and_stratification():
    from open_science.agent_rsi.evolution import examples

    def batch(start, sparse):
        out = {}
        for i in range(60):
            name = f"op{i}"
            best = start - 1 if not sparse or i == 0 else start
            rows = []
            for j in range(10):
                result = (
                    "accept"
                    if j == 0 and best < start
                    else "no_strategy"
                    if sparse or j > 3
                    else "no_improvement"
                )
                rows.append(
                    dict(
                        id=f"{i}-{j}",
                        operator=name,
                        family="test",
                        kinds=[],
                        pattern=None,
                        repair=0,
                        outcome=result,
                        cases=[]
                        if result == "no_strategy"
                        else [dict(delta_pct=-1)] * 5,
                        regressions=[],
                        prediction_hits=0,
                    )
                )
            out[name] = dict(
                best=best,
                baseline=start,
                speedup=start / best,
                rows=rows,
                tokens=1,
                seconds=1,
            )
        return out

    good = batch(91, False)
    sample = examples([r for v in good.values() for r in v["rows"]])
    assert len(sample) == 100 and sum(x["outcome"] == "accept" for x in sample) == 60
    assert {x["outcome"] for x in sample} == {"accept", "no_strategy", "no_improvement"}
    verdict = retrospective(batch(90, True), retrospective(good, None))
    assert not verdict["accept"]
    assert verdict["failed_checks"] == ["optimization_success_rate", "token_efficiency"]
    assert set(verdict["checks"]) == {
        "optimization_success_rate",
        "compile_success_rate",
        "precision_success_rate",
        "token_efficiency",
    }


def check_final_cases(root, carry):
    from open_science.core.contracts import Patch
    from open_science.operator_rsi.session import Session
    from open_science.operator_rsi.verification import verified_case

    class Single(Offline):
        host = "offline"

        def request(self, req):
            m = self.record["cases"][0]["meta"]
            mid = panel.c.digest(
                meta := panel.c.spec(
                    panel.c.entry("Exp"),
                    req["case"],
                    m["runtime"],
                    self.record["provider"],
                )
            )
            if req["action"] == "probe":
                return dict(
                    meta_json=json.dumps(meta),
                    measurement_id=mid,
                    hardware=dict(identity=m["runtime"]["identity"]),
                    sdk="fixture",
                )
            r = (
                deepcopy(self.record["cases"][0]["receipt"])
                if req["version"]
                else super().request(req)["results"][0]
            )
            for k in ("command_pass", "precision", "latency"):
                r[k]["source_fingerprint"] = req["fingerprint"]
            for k in ("precision", "latency"):
                r[k].update(case_id=req["case"], measurement_id=mid)
            r["latency"]["accepted"] = not req["version"]
            return r

    device = Single(root)
    record = device.record
    session = Session(device, 2)
    case = next(
        x["case_id"]
        for x in panel.c.cases(panel.c.entry("Exp"))
        if x["case_id"] not in {t["case"] for t in panel.targets(record)}
    )
    for baseline in (True, False):
        folder = root / ("seed" if baseline else "candidate")
        patch = Patch.model_validate(carry["patch"])
        if baseline:
            patch = patch.model_copy(update=dict(diff=""))
        session.launch(
            folder,
            "Exp",
            case,
            frozen=patch,
            baseline=baseline,
            use_memory=False,
            provider=record["provider"],
        )
        a, b = verified_case(
            folder,
            "Exp",
            case,
            record,
            patch,
            record["source_fingerprint"] if baseline else carry["fingerprint"],
        )
        assert a == 1 and (b == 1 if baseline else b > 1)


def test_short_iteration_budget_and_resume(tmp_path, monkeypatch):
    from dataclasses import replace

    from open_science.core.cost import ResourceUsage

    state = replace(freeze(tmp_path / "state", "test"), rounds=3)
    device = Offline(tmp_path)
    path = tmp_path / "batch" / "Exp"

    def planner(folder, name, action):
        write_proposal(action["project"] / "strategy", True)
        return ResourceUsage(tokens=7, llm_calls=1)

    monkeypatch.setattr("open_science.cannbot.idea.agent", planner)
    result = pool.execute_one(path, "Exp", device, state, None)
    assert len(result["rows"]) == 3 and result["tokens"] == 21
    assert read(path / "summary.json")["reason"] == "fixed_rounds"
    assert pool.execute_one(path, "Exp", device, state, None) == result
    with pytest.raises(ValueError, match="incomplete"):
        pool.execute_one(path, "Exp", device, replace(state, rounds=10), None)
