import json
from pathlib import Path
from runpy import run_path

dashboard = run_path(str(Path(__file__).parents[2] / "dashboard/latency_report.py"))
snapshot = dashboard["snapshot"]


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_live_history(tmp_path):
    op = tmp_path / "generation_000/operators/Exp"
    put(
        op.parent / "progress.json",
        dict(Exp=dict(status="running"), Other=dict(status="queued")),
    )
    (tmp_path / "generation.lock").touch()
    assert len(snapshot(tmp_path)["ops"]) == 2
    put(
        op / "baseline-panel.json",
        dict(
            cases=[
                dict(case_id=i, elapsed_us=10, measurement_id=str(i)) for i in range(5)
            ]
        ),
    )

    def latest():
        return snapshot(tmp_path)["ops"][0]

    assert latest()["rounds"] == 0
    put(
        op / "attempts/0/reflection.json",
        dict(
            operator="Exp",
            attempt=0,
            repair=0,
            outcome="build_failed",
            cases=[],
            regressions=[],
        ),
    )
    assert latest()["rounds"] == 1
    token = "a" * 64
    results = []
    for i in range(5):
        meta = dict(
            operator="Exp",
            case_id=i,
            measurement_id=str(i),
            source_fingerprint="source",
        )
        results.append(
            dict(precision=dict(meta, status="PASS"), latency=dict(meta, elapsed_us=8))
        )
    receipt = op / "evidence" / (token + ".json")
    put(receipt, dict(results=results))
    put(
        op / "attempts/1/reflection.json",
        dict(
            operator="Exp",
            attempt=1,
            repair=1,
            outcome="accept",
            source="source",
            operation=token,
            cases=[dict(case=i, speedup=1.25) for i in range(5)],
            regressions=[],
            hypothesis="</script>",
        ),
    )
    assert latest()["rounds"] == 1 and latest()["rows"][-1]["best"][0] == 8
    assert dashboard["render"](snapshot(tmp_path)).count("</script>") == 1
    results[0]["precision"]["status"] = "FAIL"
    put(receipt, dict(results=results))
    assert latest()["status"] == "invalid" and latest()["rows"][-1]["best"][0] == 10
    put(
        tmp_path / "generation_001/operators/progress.json",
        dict(Exp=dict(status="queued")),
    )
    assert snapshot(tmp_path)["generation"] == "generation_001"
    assert not latest()["rows"]


def test_public_view_allowlist():
    raw = dict(
        run="private-run",
        generation="generation_000",
        limit=10,
        running=True,
        complete=False,
        host="private-host",
        ops=[
            dict(
                name="Exp",
                status="running",
                rounds=1,
                card=6,
                stage="private-stage",
                rows=[
                    dict(
                        round=1,
                        outcome="accept",
                        measured={1: 3.5},
                        best={1: 3.5},
                        note="private-hypothesis",
                        source="private-fingerprint",
                    )
                ],
            )
        ],
    )
    view = dashboard["public_view"](raw)
    assert "private" not in json.dumps(view)
    assert view["ops"][0]["rows"][0]["measured"] == {1: 3.5}
    assert "private-hypothesis" in json.dumps(raw)


def test_incremental_feed_resume_and_reset(tmp_path):
    root = tmp_path / "generation_000/operators"
    op = root / "Exp"
    put(
        root / "progress.json",
        {"Exp": {"status": "running"}, "Other": {"status": "queued"}},
    )
    put(
        op / "baseline-panel.json",
        {
            "cases": [
                dict(case_id=i, elapsed_us=10, measurement_id=str(i)) for i in range(5)
            ]
        },
    )
    feed = dashboard["Updates"](tmp_path, True)
    first = feed.current[0]
    feed.publish()
    assert feed.next_event(first, 0) is None
    for i in range(2):
        put(
            op / f"attempts/{i}/reflection.json",
            dict(
                operator="Exp",
                attempt=i,
                repair=0,
                outcome="no_strategy",
                cases=[],
                regressions=[],
                hypothesis="private-note",
            ),
        )
        feed.publish()
    for i in range(2):
        first, kind, body = feed.next_event(first, 0)
        assert kind == "delta" and b"private" not in body
        changed = json.loads(body)["ops"]
        assert len(changed) == 1 and changed[0]["offset"] == i + 1
        assert [r["round"] for r in changed[0]["rows"]] == [i + 1]
    assert feed.next_event(first, 0) is None
    assert feed.next_event("expired", 0)[1] == "snapshot"
    put(
        tmp_path / "generation_001/operators/progress.json",
        {"Exp": {"status": "queued"}},
    )
    feed.publish()
    assert feed.next_event(first, 0)[1] == "snapshot"


def test_external_binding_requires_public_view(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="public-view"):
        dashboard["serve"](tmp_path, 0, expose=True)


def test_completed_generation_rates(tmp_path):
    root = tmp_path / "generation_000"
    put(root / "operators/progress.json", {})
    put(
        root / "analysis.json",
        {
            "reflections": [
                dict(
                    operator="Exp",
                    repair=0,
                    outcome="build_failed",
                    diagnostic="private",
                ),
                dict(operator="Exp", repair=1, outcome="accept"),
            ]
        },
    )
    assert snapshot(root)["rates"] is None
    put(root / "decision.json", {})
    data = snapshot(root)
    data["rates"]["optimization_success_rate"]["note"] = "private"
    public = dashboard["public_view"](data)
    assert "private" not in json.dumps(public)
    assert public["rates"]["optimization_success_rate"]["value"] == 1
    assert public["rates"]["compile_success_rate"]["value"] == 0
    assert public["rates"]["precision_success_rate"]["value"] == 1
    assert public["rates"]["token_efficiency"]["value"] is None
