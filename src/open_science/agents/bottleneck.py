"""Pre-planning diagnostics. Only paired, verified observations affect the numeric report."""

import math
import statistics as stats
from collections import Counter, defaultdict

from open_science.ascendc.contract import valid_samples

from .search import focus


def latency(row):
    samples = row["step_kernel_us"]
    us = row["elapsed_us"]
    if not valid_samples(samples, us):
        raise ValueError("invalid official latency samples")
    avg = stats.mean(samples)
    sd = stats.stdev(samples)
    return dict(
        elapsed_us=us,
        median_us=stats.median(samples),
        mean_us=round(avg, 6),
        min_us=min(samples),
        max_us=max(samples),
        sample_std_us=round(sd, 6),
        cv_pct=round(100 * sd / avg, 4),
        range_pct=round(100 * (max(samples) - min(samples)) / stats.median(samples), 4),
    )


def main_flops(name, spec):
    """Dense main arithmetic only. A multiply-add counts as two operations."""
    x = spec.get("shape")
    y = spec.get("output_shape")
    if (
        name not in {"Conv2D", "WeightQuantBatchMatmul", "Q4_0DequantMatmul"}
        or not x
        or not y
    ):
        return None
    if not isinstance(x, list) or not all(
        isinstance(a, list) and a and all(type(i) is int and i > 0 for i in a)
        for a in [*x[:2], y]
    ):
        return None
    if name == "Conv2D" and len(x) >= 2 and len(x[0]) == len(x[1]) == len(y) == 4:
        if x[0][1] == x[1][1] and y[:2] == [x[0][0], x[1][0]]:
            return 2 * math.prod(y) * math.prod(x[1][1:])
    if x[0][:-1] != y[:-1] or not x[0]:
        return None
    if name == "WeightQuantBatchMatmul" and len(x) >= 2 and x[1] == [x[0][-1], y[-1]]:
        return 2 * math.prod(y) * x[0][-1]
    attrs = spec.get("attrs") or {}
    if name == "Q4_0DequantMatmul" and (
        attrs.get("in_features"),
        attrs.get("out_features"),
    ) == (x[0][-1], y[-1]):
        return 2 * math.prod(y) * x[0][-1]
    return None


def case_report(name, base, current):
    if (
        base["measurement_id"] != current["measurement_id"]
        or base["case_id"] != current["case"]
        or base.get("physical_npu") != current.get("physical_npu")
    ):
        raise ValueError("diagnosis requires same case and measurement")
    initial, now = latency(base), latency(current)
    us = now["elapsed_us"]
    size = base.get("logical_io_bytes")
    work = main_flops(name, base)
    ref, hw = base.get("baseline_perf_us"), base.get("t_hw_us")
    return dict(
        case=current["case"],
        measurement_id=current["measurement_id"],
        physical_npu=current.get("physical_npu"),
        shape=base.get("shape"),
        dtype=base.get("dtype"),
        attrs=base.get("attrs"),
        initial=initial,
        current=now,
        delta_pct=round((us / initial["elapsed_us"] - 1) * 100, 5),
        speedup=round(initial["elapsed_us"] / us, 6),
        logical_io_bytes=size,
        logical_gb_s=round(size / us / 1000, 3) if size else None,
        main_flops=work,
        effective_gflops=round(work / us / 1000, 3) if work else None,
        reference_speedup=round(ref / us, 5) if ref else None,
        estimated_reference=base.get("estimated_reference"),
        elapsed_over_hw=round(us / hw, 5) if hw else None,
        kernels=current["kernels"],
        pipeline=current.get("pipeline", {"status": "not_collected"}),
    )


def sensitivity(cases):
    groups = defaultdict(list)
    for r in cases:
        groups[(r["physical_npu"], str(r["dtype"]))].append(r)
    result = []
    for rows in groups.values():
        rows.sort(key=lambda r: r["logical_io_bytes"] or 0)
        small, large = rows[0], rows[-1]
        group = dict(
            dtype=small["dtype"],
            physical_npu=small["physical_npu"],
            cases_by_bytes=[r["case"] for r in rows],
            speedup=round(
                stats.geometric_mean(
                    r["initial"]["elapsed_us"] / r["current"]["elapsed_us"]
                    for r in rows
                ),
                5,
            ),
        )
        if (
            small["logical_io_bytes"]
            and large["logical_io_bytes"] > small["logical_io_bytes"]
        ):
            group.update(
                size_ratio=round(
                    large["logical_io_bytes"] / small["logical_io_bytes"], 5
                ),
                latency_ratio=round(
                    large["current"]["elapsed_us"] / small["current"]["elapsed_us"], 5
                ),
                same_attrs=all(r["attrs"] == small["attrs"] for r in rows),
            )
        result.append(group)
    return result


def history_report(context, rows):
    measured = [x for x in context["history"] if "elapsed_us" in x]
    best = context["initial_us"]
    curve = [best]
    for trial in measured:
        if trial["outcome"] == "faster":
            best = trial["elapsed_us"]
        curve.append(best)
    predicted = [
        c
        for r in rows
        for c in r.get("cases", [])
        if c.get("predicted") in ("faster", "slower", "tie")
    ]
    errors = Counter(
        r.get("error_signature") or r["diagnostic"] for r in rows if r.get("diagnostic")
    )
    return dict(
        planning_rounds=sum(not r.get("repair") for r in rows),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        measured=len(measured),
        best_us_after_measurements=[round(t, 6) for t in curve],
        predicted_cases=len(predicted),
        prediction_accuracy=round(
            sum(c["predicted"] == c["actual"] for c in predicted) / len(predicted), 4
        )
        if predicted
        else None,
        repeated_errors=sum(n - 1 for n in errors.values()),
    )


def hypotheses(cases, context, hardware):
    """Confidence concerns the observable pattern, never proof of a hardware cause."""
    result = []

    def add(topic, level, ids, evidence, counter, missing, check):
        result.append(
            dict(
                topic=topic,
                confidence=level,
                cases=ids,
                evidence=evidence,
                counter_evidence=counter,
                missing=missing,
                next_check=check,
            )
        )

    trials = [r for r in context["history"] if r.get("cases")]
    mixed = [
        t
        for t in trials
        if any(c["regression"] for c in t["cases"])
        and any(c["speedup"] > 1 for c in t["cases"])
    ]
    if mixed:
        t = mixed[-1]
        slow = [x["case"] for x in t["cases"] if x["regression"]]
        fast = [x["case"] for x in t["cases"] if x["speedup"] > 1]
        add(
            "历史方案存在输入敏感性",
            "medium",
            slow,
            dict(attempt=t["attempt"], regressed=slow, kinds=t["kinds"]),
            dict(faster=fast),
            "未隔离规模、类型、属性与执行路径的影响",
            "对照受益与退化路径的分核、尾块和固定开销",
        )
    multi = [r for r in cases if min(r["kernels"]["kernel_counts"]) > 1]
    if multi:
        hot = max(multi, key=lambda r: r["current"]["elapsed_us"])
        add(
            "多 Kernel 之间的中间结果搬运",
            "low",
            [r["case"] for r in multi],
            dict(
                case=hot["case"],
                counts=hot["kernels"]["kernel_counts"],
                hot=hot["kernels"]["top_kernels"][:2],
            ),
            "多阶段执行可能是保证跨核归并正确性的必要条件",
            "尚未核实中间 GM 字节和全局同步依赖",
            "定位各阶段读写的 workspace 和输出所有权，核算消除中间搬运的条件",
        )
    for c in cases:
        k = c["kernels"]
        blocks = k["block_counts"]
        cores = hardware.get("compute", {}).get("aiv_core_count")
        if (
            cores
            and c["physical_npu"] == hardware.get("identity", {}).get("physical_npu")
            and k["engines"] == ["AI_VECTOR_CORE"]
            and len(blocks) == 1
            and blocks[0].isdigit()
            and 0 < int(blocks[0]) < cores
            and max(k["kernel_counts"]) == 1
        ):
            add(
                "Vector 任务并行度待核实",
                "low",
                [c["case"]],
                dict(blocks=int(blocks[0]), available_aiv=cores),
                "小输入或跨块依赖可能使增加任务更慢",
                "缺少逐核负载和可拆分输出的证据",
                "检查独立输出数量、最大串行工作量及重新分核后的重读和尾差",
            )
            break
    # Rejected candidates can carry the only diagnostic. Keep the source attribution.
    traces = [
        (c, context.get("current_best", {}).get("source_fingerprint"), None)
        for c in cases
    ]
    traces.extend(
        (c, t["source_fingerprint"], t["attempt"])
        for t in reversed(trials)
        for c in t["cases"]
        if c.get("pipeline", {}).get("status") == "observed"
    )
    seen = set()
    for c, source, attempt in traces:
        p = c["pipeline"]
        if p.get("sha256") in seen:
            continue
        if p["status"] == "observed":
            times = [
                (v, key, r["name"])
                for r in p["kernels"]
                for key, v in r["counters"].items()
                if key.endswith("_time(us)") and key.count("_") == 2 and v > 0
            ]
            if not times:
                continue
            seen.add(p["sha256"])
            value, key, kernel = max(times)
            unit = key.split("_")[1]
            check = {
                "vec": "检查有效 lane、转换及重复向量计算",
                "cube": "核算矩阵补齐与 A/B 重载",
                "scalar": "核查逐元素标量循环和地址计算",
                "mte2": "核算重复读取和搬入事务",
                "mte3": "核算分散写回和中间张量",
                "mte1": "检查 L1 到 L0 的分块和重载",
            }.get(unit, "对照依赖图核验流水等待")
            add(
                "核内流水依赖",
                "low",
                [c["case"]],
                dict(
                    trace=p["sha256"],
                    source=source,
                    attempt=attempt,
                    largest_observed_time=key,
                    us=value,
                    kernel=kernel,
                ),
                "多个单元可并行，单次计数器无法说明等待因果",
                "缺少配对流水对照",
                check,
            )
    if trials:
        last = trials[-1]
        overlap = [r["case"] for r in last["cases"] if r.get("overlapping_samples")]
        if overlap:
            add(
                "最近候选的变化与采样波动交叠",
                "medium",
                overlap,
                dict(attempt=last["attempt"], overlap=overlap),
                dict(
                    disjoint=[
                        r["case"]
                        for r in last["cases"]
                        if not r.get("overlapping_samples")
                    ]
                ),
                "仅五次观测，区间相交不表示无收益",
                "先找完整工作量变化，避免将微小差值归因于某条指令",
            )
    longest = max(cases, key=lambda c: c["current"]["elapsed_us"])
    kernels = longest["kernels"]
    add(
        "长耗时用例的主要执行路径",
        "low",
        [longest["case"]],
        dict(
            elapsed_us=longest["current"]["elapsed_us"], top=kernels["top_kernels"][:1]
        ),
        "各例在几何平均中权重相等，长耗时不代表优化空间更大",
        "热点占比不能区分访存、计算或同步",
        "从热点符号回到源码，比较必需字节、实际重读、计算量与最忙核任务数",
    )
    return result


def analyze(name, context, rows, hardware=None):
    best = context["current_best"]
    if "panel" in best:
        base = context["representative_baseline"]
        if base["source_fingerprint"] != context["initial_source"]:
            raise ValueError("wrong generation baseline")
        initial = {r["case_id"]: r for r in base["cases"]}
        current = best["panel"]
        if (
            len(initial) != len(base["cases"])
            or len(current) != 5
            or set(initial) != {r["case"] for r in current}
        ):
            raise ValueError("incomplete case coverage")
    else:
        initial = {context["local_case"]: context["initial_case"]}
        current = [dict(best, case=context["local_case"])]
    cases = [case_report(name, initial[r["case"]], r) for r in current]
    for label, expected in (
        ("initial", context["initial_us"]),
        ("current", best["elapsed_us"]),
    ):
        if not math.isclose(
            stats.geometric_mean(r[label]["elapsed_us"] for r in cases), expected
        ):
            raise ValueError("inconsistent aggregate")
    gains = [
        100 * (r["current"]["elapsed_us"] / r["initial"]["elapsed_us"] - 1)
        for r in cases
    ]
    static = [
        h
        for h in context["history"]
        if h.get("work")
        and h["source_fingerprint"] == best["source_fingerprint"]
        and h["outcome"] == "faster"
    ]
    priorities = focus(context, rows)
    # Equal-weight geometric scoring makes relative gaps more useful than raw us.
    priorities["reference_gaps"] = sorted(
        [
            dict(
                case=x["case"],
                elapsed_over_hw=x["elapsed_over_hw"],
                estimated_reference=x["estimated_reference"],
            )
            for x in cases
            if x["elapsed_over_hw"] is not None and x["elapsed_over_hw"] > 1
        ],
        key=lambda x: -x["elapsed_over_hw"],
    )
    return dict(
        version=1,
        operator=name,
        source_fingerprint=best["source_fingerprint"],
        initial_source=context["initial_source"],
        overview=dict(
            initial_us=round(context["initial_us"], 6),
            current_us=round(best["elapsed_us"], 6),
            speedup=context["speedup_over_initial"],
            improved=sum(x < 0 for x in gains),
            slower=sum(x > 0 for x in gains),
            unchanged=gains.count(0),
            improved_fraction=sum(x < 0 for x in gains) / len(cases),
            slower_fraction=sum(x > 0 for x in gains) / len(cases),
            best_delta_pct=round(min(gains), 5),
            worst_delta_pct=round(max(gains), 5),
        ),
        cases=cases,
        shape_sensitivity=sensitivity(cases),
        static_cost=dict(
            main_case=context["local_case"],
            origin="accepted_plan_estimate" if static else "not_available",
            work=static[-1]["work"] if static else None,
        ),
        history=history_report(context, rows),
        priorities=priorities,
        hypotheses=hypotheses(cases, context, hardware or {}),
    )
