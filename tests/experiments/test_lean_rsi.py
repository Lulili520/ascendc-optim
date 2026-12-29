from copy import deepcopy
from types import SimpleNamespace

import pytest

from open_science.agents.search import direction
from open_science.ascendc import panel
from open_science.ascendc.live import Live
from open_science.core.protocols.errors import EvaluationError
from open_science.generations.evaluation import retrospective


def test_fixed_origin_and_small_gain():
    old = [100] * 5
    assert panel.confirmed(old, [98] * 5, old, None)
    assert panel.confirmed(old, [99] * 5, old, [99.5] * 5)
    assert not panel.confirmed(old, [99.9] * 5, old, old)
    assert not panel.confirmed(old, [99.9] * 5, old, [106, 70, 80, 80, 80])
    assert not panel.confirmed(
        [104, 100, 100, 100, 100], [108, 80, 80, 80, 80], old, None
    )
    with pytest.raises(EvaluationError):
        panel.confirmed(old, [99.99] * 5, old, None)


@pytest.mark.parametrize("name", ["Exp", "LactTttChunk"])
def test_confirmation_is_independent_and_recoverable(name):
    record = panel.resolve(name)
    specs = panel.targets(record)
    rows = {r["meta"]["case_id"]: r["receipt"] for r in record["cases"]}
    requests = []

    def request(part):
        requests.append(part)
        result = deepcopy([rows[s["case"]] for s in part["group"]])
        for r in result:
            r["latency"]["completed_at"] = part["operation"]
        return dict(results=result)

    times = panel.initial_times(name)
    req = dict(
        operator=name,
        operation="a" * 64,
        version=1,
        request="digest",
        targets=specs,
        fingerprint=record["source_fingerprint"],
        case=specs[0]["case"],
        measurement_id=specs[0]["measurement_id"],
        parent_us=[round(x * 1.005, 2) for x in times],
        initial_us=times,
    )
    backend = SimpleNamespace(fixed=True, device=SimpleNamespace(request=request))
    receipt = Live.dispatch(backend, req, False)
    assert panel.aggregate(req, receipt)["accepted"]
    assert Live.dispatch(backend, req, True) == receipt
    if name == "Exp":
        assert [r["phase"] for r in requests[:2]] == ["both", "performance"]
        assert requests[0]["panel_operation"] == requests[1]["panel_operation"]
        assert requests[0]["operation"] != requests[1]["operation"]
    receipt["confirmation"] = receipt["results"]
    with pytest.raises(EvaluationError, match="reused"):
        panel.aggregate(req, receipt)


def test_rates_compare_different_candidate_counts():
    def generation(start, best, builds, errors):
        rows = [
            dict(
                operator="X",
                repair=0,
                outcome="build_failed" if i < errors else "accept",
                cases=[] if i < errors else [dict(speedup=1)],
                regressions=[],
                prediction_hits=0,
            )
            for i in range(builds)
        ]
        return dict(
            X=dict(
                baseline=start,
                best=best,
                speedup=start / best,
                rows=rows,
                tokens=100,
                seconds=10,
            )
        )

    old = retrospective(generation(10, 9, 4, 1), None)
    assert retrospective(generation(9, 8, 10, 2), old)["accept"]
    assert not retrospective(generation(9, 8, 2, 1), old)["accept"]


def test_search_uses_previous_evidence():
    assert "阻塞" in direction([dict(outcome="no_strategy")] * 2, 2)
    assert "反例" in direction(
        [dict(outcome="no_improvement", mismatches=[1, 2, 3])], 1
    )
    assert "复现" in direction(
        [dict(outcome="no_improvement", review=dict(unconfirmed=True))], 1
    )


def test_manual_review_includes_real_panels_only(tmp_path, monkeypatch):
    from open_science.core.files import save
    from open_science.knowledge import collect

    monkeypatch.setattr(collect, "extract", lambda root, report: [report["mode"]])
    for mode in ("mock", "real"):
        save(tmp_path / mode / "best.json", {})
        save(
            tmp_path / mode / "summary.json",
            dict(mode=mode, backend="direct-launch-910b2c-panel-v1"),
        )
    assert list(collect.observations(tmp_path)) == ["real"]
