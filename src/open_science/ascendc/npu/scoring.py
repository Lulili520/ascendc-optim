"""Map a complete public operator batch to pinned CANNBench scoring objects."""


def score_operator(rows, calculator):
    from kernel_eval.base.result import PerfResult
    from kernel_eval.eval.results import EvalCaseResult, EvalOperatorResult

    name, rel = rows[0]["operator"], rows[0]["rel"]
    results = []
    for row in rows:
        if row["operator"] != name or row["rel"] != rel:
            raise ValueError("mixed operator batch")
        success = row["state"] in {"measured", "missing_anchor"}
        if not success and row["state"] not in {"build_failed", "precision_failed"}:
            raise ValueError("incomplete assessment")
        results.append(
            EvalCaseResult(
                case_id=f"{rel}_{row['case']}",
                rel_path=rel,
                operator=name,
                case_num=row["case"],
                success=success,
                perf_result=PerfResult(elapsed_us=row["elapsed_us"])
                if success
                else None,
                baseline_perf_us=row["baseline_perf_us"] or 0,
                t_hw_us=row["t_hw_us"] or 0,
                failure_type="compile_runtime_error"
                if row["state"] == "build_failed"
                else row.get("failure_type"),
            )
        )
    passed = sum(r.success for r in results)
    total = len(results)
    if len({r.case_num for r in results}) != total:
        raise ValueError("duplicate case")
    return calculator.calculate_operator_score(
        EvalOperatorResult(
            operator=name,
            rel_path=rel,
            total_cases=total,
            passed_cases=passed,
            failed_cases=total - passed,
            skipped_cases=0,
            results=results,
            pass_rate=passed / total,
            avg_speedup=0.0,
            compilation_error="build_failed"
            if all(x["state"] == "build_failed" for x in rows)
            else None,
        )
    )
