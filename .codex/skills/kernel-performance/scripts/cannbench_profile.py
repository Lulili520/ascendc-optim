"""Profile one validated Direct Launch operator with the bundled CANNBench evaluator."""
from __future__ import annotations

import contextlib
import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cannbench_local as local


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
            shutil.copytree(local.UTILS, work, ignore=shutil.ignore_patterns(
                "build", "dist", "__pycache__", "*.so", "*.egg-info"))
            subprocess.run([sys.executable, "setup.py", "cmake_build"], cwd=work,
                           env=dict(os.environ, NPU_ARCH=runtime["arch"]),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            package = Path(tmp) / "staged/cann_bench_utils"
            package.mkdir(parents=True)
            for filename in ("__init__.py", "_C.so"):
                shutil.copy2(work / "cann_bench_utils" / filename, package)
            package.parent.rename(target)
    sys.path.insert(0, str(target))
    import cann_bench_utils
    origin = getattr(cann_bench_utils, "__file__", None)
    if not origin or Path(origin).resolve().parent != target.resolve() / "cann_bench_utils":
        raise RuntimeError("cann_bench_utils 未加载当前硬件对应的构建产物")


def run_official(project, item, device, directory, log):
    timing = local.TIMING
    runtime = item["runtime"]
    if runtime.get("timing") != timing or device != runtime["device"]:
        raise RuntimeError("计时协议或设备与工作区不一致，请通过 cannbench.sh 启动")
    os.environ["ASCEND_LAUNCH_MODE"] = "ACL"
    import torch
    import torch_npu  # noqa: F401
    # input_pool imports cann_bench_clone at module load. Resolve the built
    # package before the sibling src/cann_bench_utils namespace is visible.
    prepare_utils(runtime, log)
    sys.path.insert(0, str(local.BENCH / "src"))
    from kernel_eval.config import Config
    from kernel_eval.eval.op_runner import OpRunner
    from kernel_eval.eval.perf_eval import PerfEvaluator
    from kernel_eval.utils.device_manager import DeviceConfig, DeviceManager

    manager = DeviceManager(DeviceConfig(type="npu", device_id=device))
    if manager.get_device_name().replace(" ", "") != runtime["soc"]:
        raise RuntimeError("性能采集设备与精度验证设备不匹配")
    torch.ops.load_library(str(project / "precision/_C.abi3.so"))
    custom = getattr(torch.ops.cann_bench, item["function"])
    args = torch.load(project / "precision/inputs.pt", map_location="cpu", weights_only=True)
    config = Config(device_type="npu", device_id=device, reports_dir=str(directory),
                    warmup=timing["warmup"], repeat=timing["repeat"], perf_restore_inputs=True,
                    perf_batch_cases=False, enable_profiler=True, profiler_level=timing["level"],
                    perf_freq_boost=timing["freq_boost"], perf_metric_strategy_override="kernel_details")
    evaluator = PerfEvaluator(config, manager, warmup=config.warmup, repeat=config.repeat,
                              archive_prof=True, freq_boost=config.perf_freq_boost)
    try:
        # OpRunner owns H2D migration, guards, conditioning and input restoration.
        # Bundle the positional arguments without re-binding them via Golden.
        runner = OpRunner(manager, evaluator)
        case_id = f"{item['function']}_{item['case_id']}"
        result = runner.run_ai_op(lambda packed: custom(*packed), {"packed": args},
                                  case_id, [], enable_perf=True)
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
        with (sample / "kernel_details.csv").open(encoding="utf-8", newline="") as stream:
            durations = [float(row["Duration(us)"]) for row in csv.DictReader(stream)]
        if (not durations or any(not math.isfinite(d) or d < 0 for d in durations)
                or not math.isclose(math.fsum(durations), expected, rel_tol=1e-9)):
            raise RuntimeError(f"第 {i + 1} 次 kernel_details.csv 与官方计时结果不一致")


def measure(project, item, device, directory, log_path):
    samples = project / "performance/samples"
    if samples.exists():
        shutil.rmtree(samples)
    with log_path.open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        print(f"CANNBench torch_npu.profiler {local.TIMING}")
        try:
            result = run_official(project, item, device, directory, log)
        finally:
            save_evidence(directory, samples)
        metadata = result.metadata
        steps = metadata.get("step_kernel_us")
        if (metadata.get("perf_protocol") != local.TIMING["protocol"]
                or metadata.get("elapsed_us_aggregation") != local.TIMING["aggregation"]
                or metadata.get("data_source") != "kernel_details_csv"
                or metadata.get("measured_calls") != local.TIMING["repeat"]
                or metadata.get("perf_integrity_failed")
                or not local.valid_samples(steps, result.elapsed_us)):
            raise RuntimeError("CANNBench 未返回完整的 5 次采样和有效的调用总耗时中位数")
        verify_evidence(samples, steps)
        print(f"step_kernel_us={steps} elapsed_us={result.elapsed_us}")
        return {"timing": local.TIMING, "step_kernel_us": steps, "elapsed_us": result.elapsed_us,
                "op_times": result.op_times, "measurement_id": local.digest(item),
                "case_id": item["case_id"], "soc": item["runtime"]["soc"], "device": device,
                "evidence_sha256": local.evidence_hash(project)}
