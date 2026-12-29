"""Offline review and profiling isolation. No NPU, model calls or old run required."""

import base64
from copy import deepcopy
from types import SimpleNamespace

import pytest

from open_science.agents import drafts, search
from open_science.ascendc import performance_context as pc
from open_science.ascendc.npu import worker
from open_science.core.files import save, sha
from open_science.generations.state import derive


def example():
    return dict(
        version=2,
        observations=[dict(case="1", signal="evidence")],
        alternatives=[dict(mechanism="reuse", tradeoff="space")],
        choice=0,
        reason="prioritize regression",
        next_check="tail",
        design=dict(
            kinds=["reuse_onchip"],
            task="a",
            current="b",
            problem="c",
            solution="d",
            derivation="e",
            boundaries="f",
            evidence=[dict(symbol="a::b", fact="one", cost="n")],
            edits=[dict(target="a::b", before="old", after="new")],
            invariants=[dict(object="out", constraint="same")],
        ),
        experiment=dict(
            hypothesis="test",
            bottleneck="dma",
            risk="UB",
            validation="paired",
            falsifier="slower",
            effects={"1": "faster"},
        ),
    )


@pytest.mark.parametrize(
    "bad", ["case", "choice", "falsifier", "effects", "edit", "absent"]
)
def test_reject_bad_proposal(tmp_path, bad):
    doc = example()
    if bad == "case":
        doc["observations"][0]["case"] = "2"
    if bad == "choice":
        doc["choice"] = True
    if bad == "falsifier":
        doc["experiment"]["falsifier"] = ""
    if bad == "effects":
        doc["experiment"]["effects"]["2"] = "slower"
    if bad == "edit":
        doc["design"]["edits"][0]["after"] = "old"
    if bad != "absent":
        save(tmp_path / "strategy/proposal.json", doc)
    with pytest.raises(ValueError):
        drafts.project(tmp_path, [1], True)
    assert not (tmp_path / "strategy/strategy.json").exists()


def test_search_and_compaction():
    ctx = dict(
        current_best=dict(
            panel=[dict(case=1, elapsed_us=8), dict(case=2, elapsed_us=4)]
        ),
        history=[dict(cases=[dict(case=1, step_kernel_us=[9] * 5, elapsed_us=9)])],
    )
    rows = [
        dict(
            outcome="no_improvement",
            regressions=[2],
            mismatches=[2],
            kinds=["pipeline"],
            cases=[dict(speedup=0.8)],
        ),
        dict(outcome="no_strategy"),
    ]
    result = search.focus(ctx, rows)
    assert result["priority_cases"][0]["case"] == 2 and result["compare_alternatives"]
    assert result["measured_combinations"][0]["paired_speedup"] == 0.8
    payload = dict(performance_context=ctx, reflections=rows)
    search.compact(payload)
    assert (
        "step_kernel_us" not in payload["performance_context"]["history"][0]["cases"][0]
    )
    assert "step_kernel_us" in ctx["history"][0]["cases"][0]


def test_cross_operator_check():
    rows = [
        dict(
            diagnostic="no viable overloaded operator[] for type LocalTensor<int>",
            family="scan",
            operator=name,
            pattern="prefix_scan",
            kinds=[kind],
            id=name,
            regressions=[],
            outcome="build_failed",
        )
        for name, kind in [("A", "vectorize"), ("B", "parallelize")]
    ]
    for row in rows:
        row["error_signature"] = search.signature(row["diagnostic"])
    assert search.prevention(rows)[0]["count"] == 2
    assert derive(rows[:1], [])[0][0]["status"] == "pending"
    hints = derive(rows, [])[0]
    assert len(hints) == 1 and hints[0]["check"] == search.RULES["tensor_index"]


def test_separate_pipeline_trace():
    raw = b"Name,Block Num,Accelerator Core,Duration(us),aiv_vec_time(us),aiv_mte2_time(us)\nx,48,AIV,99,7,nan\n"

    def encoded(data):
        return base64.b64encode(data).decode()

    samples = [{"kernel_details.csv": encoded(raw.replace(b"99", b"12"))}] * 5
    info = dict(
        status="captured",
        case=2,
        measurement_id="id",
        source="fp",
        csv=encoded(raw),
        sha256=sha(raw),
    )
    receipt = dict(samples=samples, diagnostic=info)
    case = dict(case=2, measurement_id="id")
    result = pc.pipeline(receipt, case, "fp")
    assert result["kernels"][0]["counters"] == {"aiv_vec_time(us)": 7}
    for bad in [
        dict(case=3),
        dict(measurement_id="x"),
        dict(sha256="x"),
        dict(source="x"),
    ]:
        assert (
            pc.pipeline(dict(receipt, diagnostic=dict(info, **bad)), case, "fp")[
                "status"
            ]
            == "mismatch"
        )
    assert pc.pipeline({}, case, "fp")["status"] == "not_collected"
    before = deepcopy(receipt)
    out = pc.panel_facts(
        dict(fingerprint="fp"),
        dict(results=[receipt]),
        dict(panel=[dict(case, elapsed_us=12, step_kernel_us=[12] * 5)]),
    )
    assert out["panel"][0]["elapsed_us"] == 12 and receipt == before
    receipt["samples"] = [{"kernel_details.csv": encoded(raw.replace(b"48", b"24"))}]
    assert pc.pipeline(receipt, case, "fp")["status"] == "mismatch"


def test_diagnostic_failure_does_not_invalidate_results(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.stage, "run", lambda *args: 1)
    assert worker.diagnose(tmp_path, SimpleNamespace(), {}, 1) == dict(status="failed")


def modern():
    doc = example()
    doc["version"] = 3
    design = doc["design"]
    del design["kinds"]
    design["optimization"] = dict(
        primary="data_layout",
        supporting=["tiling"],
        bottleneck=dict(
            category="bank_conflict", confidence="low", evidence=["stride"]
        ),
        resources=["UB"],
        mechanism="shift",
        tradeoff="padding",
        expected_effects=[dict(metric="bank_contention", direction="decrease")],
    )
    return doc


@pytest.mark.parametrize(
    "bad",
    [
        "primary",
        "duplicate",
        "confidence",
        "category",
        "effect",
        "resource",
        "contradiction",
    ],
)
def test_v3_rejects_inconsistent_mechanisms(tmp_path, bad):
    doc = modern()
    opt = doc["design"]["optimization"]
    if bad == "primary":
        opt["primary"] = "experimental:BAD"
    if bad == "duplicate":
        opt["supporting"] = ["data_layout"]
    if bad == "confidence":
        opt["bottleneck"]["confidence"] = "certain"
    if bad == "category":
        opt["bottleneck"]["category"] = "wrong"
    if bad == "effect":
        opt["expected_effects"] *= 2
    if bad == "resource":
        opt["resources"] = []
    if bad == "contradiction":
        opt["expected_effects"][0]["metric"] = "gm_bytes"
    save(tmp_path / "strategy/proposal.json", doc)
    save(
        tmp_path / "strategy/planning.json",
        dict(work=dict(current=dict(gm_bytes=10), target=dict(gm_bytes=12))),
    )
    with pytest.raises(ValueError):
        drafts.project(tmp_path, [1], True)


def test_experimental_mechanism_disputed(tmp_path):
    doc = modern()
    opt = doc["design"]["optimization"]
    opt["primary"] = "experimental:stride_shift"
    save(tmp_path / "strategy/proposal.json", doc)
    save(tmp_path / "strategy/planning.json", dict(work=dict(current={}, target={})))
    drafts.project(tmp_path, [1], True)
    from open_science.core.files import read

    kinds = read(tmp_path / "strategy/strategy.json")["strategy"]["kinds"]
    assert kinds == ["experimental:stride_shift", "tiling"]
    rows = [
        dict(
            id=name,
            operator=name,
            outcome="accept",
            family="layout",
            pattern="layout",
            regressions=[],
            kinds=kinds,
            optimization=opt,
        )
        for name in "AB"
    ]
    hints = derive(rows, [])[0]
    assert hints[0]["status"] == "active"
    assert hints[0]["primary"] == kinds[0]
    dispute = dict(rows[0], id="C", outcome="no_improvement")
    assert derive([dispute], hints)[0][0]["status"] == "disputed"
    swapped = deepcopy(rows[0])
    swapped["optimization"].update(primary="tiling", supporting=["data_layout"])
    swapped["kinds"] = ["tiling", "data_layout"]
    swapped["id"] = "D"
    assert len(derive([swapped], hints)[0]) == 2
