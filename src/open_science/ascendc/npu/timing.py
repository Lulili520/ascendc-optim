"""Profile one validated Direct Launch operator with the bundled CANNBench evaluator."""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .. import contract as local
from ..contract import fingerprint as source_fingerprint
from ..contract import load_json, precision_valid, same_measurement


def prepare_utils(runtime, log):
    """Build CANNBench's cache, warmup and I/O helpers once per local toolchain."""
    if runtime["utils_sha256"] != local.tree_hash(local.UTILS):
        raise RuntimeError("cann_bench_utils 源码已变化，请重新启动本地控制器")
    root = local.BASE / "native"
    root.mkdir(parents=True, exist_ok=True)
    target = root / local.digest(runtime)
    if not target.exists():
        # The controller holds device_validation.lock through the entire stage.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp) / "build_utils"
            shutil.copytree(
                local.UTILS,
                work,
                ignore=shutil.ignore_patterns(
                    "build", "dist", "__pycache__", "*.so", "*.egg-info"
                ),
            )
            subprocess.run(
                [sys.executable, "setup.py", "cmake_build"],
                cwd=work,
                env=dict(os.environ, NPU_ARCH=runtime["arch"]),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
            package = Path(tmp) / "staged/cann_bench_utils"
            package.mkdir(parents=True)
            for filename in ("__init__.py", "_C.so"):
                shutil.copy2(work / "cann_bench_utils" / filename, package)
            package.parent.rename(target)
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    import cann_bench_utils

    origin = getattr(cann_bench_utils, "__file__", None)
    if (
        not origin
        or Path(origin).resolve().parent != target.resolve() / "cann_bench_utils"
    ):
        raise RuntimeError("cann_bench_utils 未加载当前硬件对应的构建产物")


def run_official(project, item, device, directory, log):
    timing = local.TIMING
    runtime = item["runtime"]
    if runtime.get("timing") != timing or device != runtime["device"]:
        raise RuntimeError("计时协议或设备与工作区不一致")
    os.environ["ASCEND_LAUNCH_MODE"] = "ACL"
    import torch
    import torch_npu  # noqa: F401

    # input_pool imports cann_bench_clone at module load. Resolve the built
    # package before the sibling src/cann_bench_utils namespace is visible.
    prepare_utils(runtime, log)
    if str(local.BENCH / "src") not in sys.path:
        sys.path.insert(0, str(local.BENCH / "src"))
    from kernel_eval.config import Config
    from kernel_eval.eval.op_runner import OpRunner
    from kernel_eval.eval.perf_eval import PerfEvaluator
    from kernel_eval.utils.device_manager import DeviceConfig, DeviceManager

    manager = DeviceManager(DeviceConfig(type="npu", device_id=device))
    if manager.get_device_name().replace(" ", "") != runtime["soc"]:
        raise RuntimeError("性能采集设备与精度验证设备不匹配")
    from .precision import operator_for

    custom = operator_for(project, item, torch, log, compile_first=False)
    args = torch.load(
        project / "precision/inputs.pt", map_location="cpu", weights_only=True
    )
    config = Config(
        device_type="npu",
        device_id=device,
        reports_dir=str(directory),
        warmup=timing["warmup"],
        repeat=timing["repeat"],
        perf_restore_inputs=True,
        perf_batch_cases=False,
        enable_profiler=True,
        profiler_level=timing["level"],
        perf_freq_boost=timing["freq_boost"],
        perf_metric_strategy_override="kernel_details",
    )
    evaluator = PerfEvaluator(
        config,
        manager,
        warmup=config.warmup,
        repeat=config.repeat,
        archive_prof=True,
        freq_boost=config.perf_freq_boost,
    )
    try:
        # OpRunner owns H2D migration, guards, conditioning and input restoration.
        # Bundle the positional arguments without re-binding them via Golden.
        runner = OpRunner(manager, evaluator)
        case_id = f"{item['function']}_{item['case_id']}"
        result = runner.run_ai_op(
            lambda packed: custom(*packed),
            {"packed": args},
            case_id,
            [],
            enable_perf=True,
        )
        if not result.success:
            raise RuntimeError(f"{result.error}\n{result.traceback or ''}")
        perf = result.perf_result
        if perf is None or not perf.is_success():
            raise RuntimeError(perf.error_msg if perf else "未取得 CANNBench 性能结果")
        return perf
    finally:
        evaluator.shutdown()


def save_evidence(root, target):
    """Preserve only the two authoritative CSVs per invocation, even on failure."""
    for i in range(local.TIMING["repeat"]):
        for filename in ("kernel_details.csv", "api_statistic.csv"):
            matches = list(root.glob(f"**/measured-{i}/**/{filename}"))
            if len(matches) > 1:
                raise RuntimeError(f"第 {i + 1} 次采集的 {filename} 不唯一")
            if matches:
                dest = target / str(i) / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(matches[0], dest)


def verify_evidence(folder, steps):
    # Check the preserved rows against the evaluator's per-invocation totals.
    for i, expected in enumerate(steps):
        sample = folder / str(i)
        if not (sample / "api_statistic.csv").is_file():
            raise RuntimeError(f"第 {i + 1} 次采集缺少 api_statistic.csv")
        with (sample / "kernel_details.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            durations = [float(row["Duration(us)"]) for row in csv.DictReader(stream)]
        if (
            not durations
            or any(not math.isfinite(d) or d < 0 for d in durations)
            or not math.isclose(math.fsum(durations), expected, rel_tol=1e-9)
        ):
            raise RuntimeError(f"第 {i + 1} 次 kernel_details.csv 与官方计时结果不一致")


def measure(project, item, device, directory, log_path):
    samples = project / "performance/samples"
    if samples.exists():
        shutil.rmtree(samples)
    with (
        log_path.open("a", buffering=1) as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        print(f"CANNBench torch_npu.profiler {local.TIMING}")
        try:
            result = run_official(project, item, device, directory, log)
        finally:
            save_evidence(directory, samples)
        metadata = result.metadata
        steps = metadata.get("step_kernel_us")
        if (
            metadata.get("perf_protocol") != local.TIMING["protocol"]
            or metadata.get("elapsed_us_aggregation") != local.TIMING["aggregation"]
            or metadata.get("data_source") != "kernel_details_csv"
            or metadata.get("measured_calls") != local.TIMING["repeat"]
            or metadata.get("perf_integrity_failed")
            or metadata.get("cpu_fallback_detected")
            or not local.valid_samples(steps, result.elapsed_us)
        ):
            raise RuntimeError(
                "CANNBench 未返回完整的 5 次采样和有效的调用总耗时中位数"
            )
        verify_evidence(samples, steps)
        print(f"step_kernel_us={steps} elapsed_us={result.elapsed_us}")
        return {
            "timing": local.TIMING,
            "step_kernel_us": steps,
            "elapsed_us": result.elapsed_us,
            "op_times": result.op_times,
            "measurement_id": local.digest(item),
            "case_id": item["case_id"],
            "soc": item["runtime"]["soc"],
            "device": device,
            "evidence_sha256": local.evidence_hash(project),
        }


def require_precision(project: Path) -> str:
    result = load_json(project / "precision/precision.json")
    current = source_fingerprint(project)
    if not result or result.get("status") != "PASS" or result.get("exit_code") != 0:
        raise RuntimeError("当前版本没有有效精度 PASS")
    if result.get("source_fingerprint") != current:
        raise RuntimeError("源码已变化，请重新验证精度")
    if not precision_valid(project, current):
        raise RuntimeError("本地用例或编译产物与精度报告不一致")
    return current


def update_workspace(
    project: Path, status: str, fingerprint: str, performance: dict
) -> None:
    path = project / "workspace.json"
    value = load_json(path) or {}
    value.update(
        {
            "status": status,
            "source_fingerprint": fingerprint,
            "performance": performance,
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def latency(project: Path) -> float | None:
    report = load_json(project / "performance/latency.json") or {}
    value = report.get("elapsed_us")
    try:
        current = source_fingerprint(project)
    except RuntimeError:
        return None
    if not precision_valid(project, current) or not same_measurement(project, report):
        return None
    return (
        float(value)
        if report.get("source_fingerprint") == current
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
        else None
    )


def best_prior(project: Path) -> tuple[int, float] | None:
    match = re.fullmatch(r"(.+)_(\d+)", project.name)
    if not match:
        return None
    operator, version = match.group(1), int(match.group(2))
    values = [
        (index, latency(project.parent / f"{operator}_{index}"))
        for index in range(version)
    ]
    current = load_json(project / "cannbench.json")
    for index, value in values:
        other = project.parent / f"{operator}_{index}"
        if value is None or local.digest(
            load_json(other / "cannbench.json")
        ) != local.digest(current):
            raise RuntimeError(f"_{index} 缺少同一设备及用例的有效时延，不能判定收益")
    valid = [(index, value) for index, value in values if value is not None]
    if version > 0 and not valid:
        raise RuntimeError("缺少有效的历史时延，不能判定子版本收益")
    return min(valid, key=lambda item: item[1]) if valid else None


def collect(name, project):
    item = local.read(project / "cannbench.json")
    if item["operator"] != name:
        raise ValueError("工程与算子不匹配")
    device = 0
    fingerprint = require_precision(project)
    report_dir = project / "performance"
    report_dir.mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f"kernel_latency_{name}_"))
    log = report_dir / "msprof.log"
    log.write_text("", encoding="utf-8")
    try:
        (report_dir / "latency.json").unlink(missing_ok=True)

        metric, evidence = "elapsed_us", "performance/samples"
        timing = measure(project, item, device, temporary, log)
        duration = timing[metric]
        if require_precision(project) != fingerprint:
            raise RuntimeError("采集期间源码或精度证据发生变化")
        # Grouped cases are measured independently and selected together on the controller.
        grouped = (project / "panel.json").is_file()
        prior = None if grouped else best_prior(project)
        improvement = (
            None if prior is None else (prior[1] - duration) / prior[1] * 100.0
        )
        # Compare the measured values directly. The percentage is for reporting only.
        accepted = local.improves(duration, prior[1] if prior else None)
        report = {
            "operator": name,
            **timing,
            "source_fingerprint": fingerprint,
            "accepted": accepted,
            "selection": "panel_pending" if grouped else "single",
            "best_version": prior[0] if prior else None,
            f"best_{metric}": prior[1] if prior else None,
            "improvement_percent": improvement,
            "threshold_percent": 0.0,
            "completed_at": datetime.now(UTC).isoformat(),
        }
        path = report_dir / "latency.json"
        status = "DONE" if accepted else "SCREENED_NO_IMPROVEMENT"
        performance = {
            "status": status,
            metric: duration,
            "result": "performance/latency.json",
            "evidence": evidence,
        }
        if not accepted:
            performance.update(best_version=prior[0], improvement_percent=improvement)
        update_workspace(project, "PERFORMANCE_" + status, fingerprint, performance)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"{metric}={duration:.6f} accepted={str(accepted).lower()} improvement_percent={improvement}",
            flush=True,
        )
        return path
    except Exception as error:
        with log.open("a", encoding="utf-8") as output:
            print(f"\n{error}", file=output)
        update_workspace(
            project,
            "PERFORMANCE_FAILED",
            fingerprint,
            {"status": "FAILED", "reason": str(error)},
        )
        raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def diagnose(project):
    """One unscored call after the official samples, under the same card lock."""
    import torch
    import torch_npu
    from torch.utils._pytree import tree_map

    from .precision import operator_for

    fp = require_precision(project)
    if latency(project) is None:
        raise RuntimeError("diagnostics require completed timing")
    item = local.read(project / "cannbench.json")
    if str(local.BENCH / "src") not in sys.path:
        sys.path.insert(0, str(local.BENCH / "src"))
    from kernel_eval.eval.op_runner import OpRunner
    from kernel_eval.utils.device_manager import DeviceConfig, DeviceManager

    manager = DeviceManager(DeviceConfig(type="npu", device_id=0))
    custom = operator_for(project, item, torch, sys.stderr, compile_first=False)
    args = torch.load(
        project / "precision/inputs.pt", map_location="cpu", weights_only=True
    )
    packed = tree_map(
        lambda x: manager.to_device(x) if isinstance(x, torch.Tensor) else x, args
    )
    prof = torch_npu.profiler
    config = prof._ExperimentalConfig(
        export_type=[prof.ExportType.Text],
        profiler_level=prof.ProfilerLevel.Level1,
        aic_metrics=prof.AiCMetrics.PipeUtilization,
    )
    root = project / "diagnostic"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        manager.synchronize()
        with prof.profile(
            activities=[prof.ProfilerActivity.NPU],
            on_trace_ready=prof.tensorboard_trace_handler(temp),
            experimental_config=config,
        ):
            result = OpRunner(manager).run_ai_op(
                lambda: custom(*packed), {}, str(item["case_id"]), [], enable_perf=False
            )
            manager.synchronize()
        if not result.success or require_precision(project) != fp:
            raise RuntimeError("invalid diagnostic call")
        (csv_path,) = Path(temp).rglob("kernel_details.csv")
        shutil.copyfile(csv_path, root / "kernel_details.csv")
