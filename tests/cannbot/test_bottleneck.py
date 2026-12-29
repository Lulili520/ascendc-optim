"""No model calls, profiler or hardware required."""

import math
import statistics

import pytest

from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc import performance_context as pc
from open_science.cannbot import bottleneck as bn
from open_science.cannbot.reflection import summarize
from open_science.core.files import save


def point(i=1, us=4):
    return dict(
        case=i,
        case_id=i,
        measurement_id=f"m{i}",
        physical_npu=6,
        elapsed_us=us,
        step_kernel_us=[us] * 5,
        logical_io_bytes=4096,
        dtype=["float16"],
        shape=[[2048]],
        kernels=dict(
            kernel_counts=[1] * 5,
            block_counts=["8"],
            engines=["AI_VECTOR_CORE"],
            top_kernels=[],
        ),
    )


def test_stats_and_validation():
    p = point()
    p["step_kernel_us"] = [1.0, 3.0, 4.002, 6.0, 9.0]
    t = bn.latency(p)
    assert t["median_us"] == 4.002 and t["elapsed_us"] == 4
    assert t["sample_std_us"] == round(statistics.stdev(p["step_kernel_us"]), 6)
    assert t["cv_pct"] == round(
        100
        * statistics.stdev(p["step_kernel_us"])
        / statistics.mean(p["step_kernel_us"]),
        4,
    )
    for invalid in ([4] * 4, [4] * 4 + [math.nan], [6] * 5):
        with pytest.raises(ValueError):
            bn.latency(dict(p, step_kernel_us=invalid))


def test_origin_and_reference():
    origin = dict(point(), baseline_perf_us=5, t_hw_us=1, estimated_reference=True)
    cur = point(us=2)
    case = bn.case_report("Exp", origin, cur)
    assert (
        case["logical_gb_s"],
        case["reference_speedup"],
        case["elapsed_over_hw"],
    ) == (2.048, 2.5, 2)
    assert (
        case["effective_gflops"] is None
        and case["pipeline"]["status"] == "not_collected"
    )
    for k in ("case", "measurement_id", "physical_npu"):
        with pytest.raises(ValueError):
            bn.case_report("Exp", origin, dict(cur, **{k: 42}))


def test_single_case_and_evidence():
    cur = point(us=2)
    ctx = dict(
        current_best=dict(cur, source_fingerprint="b"),
        initial_case=point(),
        initial_source="a",
        initial_us=4,
        local_case=1,
        speedup_over_initial=2,
        history=[],
    )
    hw = dict(identity=dict(physical_npu=6), compute=dict(aiv_core_count=48))
    report = bn.analyze("Exp", ctx, [], hw)
    assert report["overview"]["improved"] == 1
    assert report["history"]["prediction_accuracy"] is None
    assert report["static_cost"]["work"] is None
    assert report["hypotheses"][0]["evidence"]["blocks"] == 8
    assert all(h["counter_evidence"] and h["missing"] for h in report["hypotheses"])


def test_observed_pipeline():
    p = dict(
        point(),
        pipeline=dict(
            status="observed",
            sha256="sample",
            kernels=[
                dict(
                    name="kernel",
                    counters={
                        "aiv_time(us)": 99,
                        "aiv_vec_time(us)": 5,
                        "aiv_mte2_time(us)": 11,
                    },
                )
            ],
        ),
    )
    h = bn.hypotheses([bn.case_report("Exp", point(), p)], dict(history=[]), {})[0]
    assert h["evidence"]["largest_observed_time"] == "aiv_mte2_time(us)"
    assert h["confidence"] == "low"


def test_baseline_panels():
    available = 0
    for name, record in panel.registry().items():
        fp = record["source_fingerprint"]
        specs = panel.targets(record)
        req = dict(
            operator=name,
            version=0,
            fingerprint=fp,
            targets=specs,
            case=specs[0]["case"],
            measurement_id=specs[0]["measurement_id"],
        )
        packet = dict(results=[x["receipt"] for x in record["cases"]])
        best = pc.panel_facts(req, packet, panel.aggregate(req, packet))
        initial = dict(
            cases=[
                dict(pc.measured(x["meta"], fp, x["receipt"]), **s)
                for x, s in zip(record["cases"], specs, strict=True)
            ],
            source_fingerprint=fp,
        )
        ctx = dict(
            current_best=best,
            initial_source=fp,
            local_case=req["case"],
            initial_us=best["elapsed_us"],
            speedup_over_initial=1,
            history=[],
            representative_baseline=initial,
        )
        report = bn.analyze(name, ctx, [])
        assert report["overview"]["unchanged"] == 5
        available += sum(x["main_flops"] is not None for x in report["cases"])
        with pytest.raises(ValueError):
            bn.analyze(name, dict(ctx, initial_source="wrong"), [])
    assert available > 0


def test_digest(tmp_path):
    doc = dict(operator="Exp", hypotheses=[dict(topic="sample")])
    save(tmp_path / "bottleneck.json", doc)
    a = dict(repair=0, plan_id=None, kinds=[], diagnosis_id=c.digest(doc))
    assert summarize("Exp", 1, a, None, "no_strategy", None, tmp_path)[
        "diagnosis_topics"
    ] == ["sample"]
    save(tmp_path / "bottleneck.json", dict(doc, hypotheses=[]))
    with pytest.raises(ValueError, match="changed bottleneck"):
        summarize("Exp", 1, a, None, "no_strategy", None, tmp_path)
