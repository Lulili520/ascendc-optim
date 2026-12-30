import json
from types import SimpleNamespace

import pytest

from open_science import PROJECT
from open_science.ascendc import panel
from open_science.ascendc.live import Live
from open_science.ascendc.performance_context import planning_context
from open_science.core.protocols.errors import EvaluationError
from open_science.operator_rsi.controller import run


class ProbeOnly:
    def request(self, req):
        assert req["action"] == "probe"
        cases = panel.resolve(req["operator"])["cases"]
        meta = next(x["meta"] for x in cases if x["meta"]["case_id"] == req["case"])
        identity = meta["runtime"]["identity"]
        assert identity["logical_device"] == req["logical_device"]
        return dict(
            meta_json=json.dumps(meta),
            measurement_id=panel.c.digest(meta),
            hardware=dict(identity=identity),
            sdk="/sdk",
        )


@pytest.mark.parametrize("name", ["NMS", "LactTttChunk", "SwiGlu", "Conv2D"])
def test_import_resume_without_device_evaluation(tmp_path, name):
    root = tmp_path / "run"
    for resume in (False, True):
        backend = Live(root, PROJECT, name, None, ProbeOnly(), resume=resume)
        summary = run(backend, baseline=True, resume=resume)
        assert summary["cases"] == backend.panel_cases
        assert len(summary["history"]) == 1
        assert summary["version"] == summary["planning_rounds"] == 0
        fp = summary["history"][0]["source_fingerprint"]
        context = planning_context(backend, fp, 0)
        assert len(context["current_best"]["panel"]) == 5
        assert context["history"] == []


def test_paired_limits_and_ties():
    assert panel.decision([100] * 5, [105, 90, 100, 100, 100])
    assert not panel.decision([100] * 5, [105.01, 50, 50, 50, 50])
    assert not panel.decision([100] * 5, [125, 80, 100, 100, 100])
    with pytest.raises(EvaluationError):
        panel.decision([100] * 5, [1] * 4)


def test_300_pinned_receipts():
    assert len(panel.registry()) == 60
    for name, record in panel.registry().items():
        specs = panel.targets(record)
        req = dict(
            operator=name,
            case=specs[0]["case"],
            targets=specs,
            version=0,
            measurement_id=specs[0]["measurement_id"],
            fingerprint=record["source_fingerprint"],
        )
        results = [r["receipt"] for r in record["cases"]]
        assert panel.aggregate(req, dict(results=results))["accepted"]
        with pytest.raises(EvaluationError):
            panel.aggregate(req, dict(results=results[::-1]))


def test_second_card_failure_blocks_timing():
    calls = []

    def request(part):
        calls.append(part["phase"])
        return {"failure": "precision_failed"} if len(calls) == 2 else {"results": []}

    backend = SimpleNamespace(fixed=True, device=SimpleNamespace(request=request))
    req = dict(
        operation="token",
        version=1,
        request="digest",
        targets=panel.targets(panel.resolve("LactTttChunk")),
    )
    assert Live.dispatch(backend, req, False)["failure"] == "precision_failed"
    assert calls == ["precision", "precision"]


def test_worker_validates_all_cases_before_timing(tmp_path, monkeypatch):
    from open_science.ascendc import contract as c
    from open_science.ascendc.npu import worker

    record = panel.resolve("Exp")
    specs = panel.targets(record)
    meta = record["cases"][0]["meta"]
    fp = record["source_fingerprint"]
    phases = []
    monkeypatch.setattr(worker.workspace, "strategy_ok", lambda p: True)
    monkeypatch.setattr(worker.workspace, "implementation_ok", lambda p, q: True)
    monkeypatch.setattr(worker.stage, "precision_ok", lambda p: True)

    def stage(req, project, session, steps):
        phases.append((steps[0], c.read(project / "cannbench.json")["case_id"]))
        return dict(passed=True)

    monkeypatch.setattr(worker, "run_stages", stage)
    req = dict(
        operator="Exp",
        version=2,
        phase="both",
        targets=specs,
        group=specs,
        provider=record["provider"],
        panel_operation="a" * 64,
        logical_device=specs[0]["logical_device"],
        parent=fp,
        fingerprint=fp,
        parent_changes={},
        changes={},
        implementation={},
        planning={},
        strategy=dict(strategy=dict(targets=[], kinds=[])),
    )
    worker.evaluate_group(req, tmp_path, meta, None)
    assert phases == [
        (phase, s["case"]) for phase in ("precision", "performance") for s in specs
    ]
