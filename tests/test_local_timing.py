"""Offline tests. No compiler, NPU, Codex session or CANNBench account needed."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from open_science.ascendc import contract as local
from open_science.ascendc.npu import stage, timing, worker


class LocalGateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = {"function": "exp", "operator": "Exp", "case_id": 12,
                     "runtime": {"soc": "Ascend910B2C", "device": 0}}

    def project(self, index=0):
        project = self.root / f"Exp_{index}"
        local.write(project / "cannbench.json", self.meta)
        (project / "op_host").mkdir()
        (project / "op_kernel").mkdir()
        (project / "op_kernel/k.cpp").write_text("__global__ __aicore__ void exp_kernel() {}")
        (project / "precision").mkdir()
        for name in ("inputs.pt", "_C.abi3.so"):
            (project / "precision" / name).write_bytes(b"offline test")
        fp = local.fingerprint(project)
        local.write(project / "workspace.json", {"precision": {"status": "PASS"}, "source_fingerprint": fp})
        local.write(project / "precision/precision.json", {
            "status": "PASS", "source_fingerprint": fp, "exit_code": 0,
            "precision_protocol": local.PRECISION, "checker_passed": True,
            "measurement_id": local.digest(self.meta), "artifacts": local.artifact_stats(project)})
        local.write(project / "precision/command_pass.json", {"exit_code": 0, "source_fingerprint": fp})
        return project

    def measure(self, project, duration, skip=None):
        def fake_run(project, meta, device, directory, log):
            print("fake profiler output", file=log)
            if duration is None:
                raise RuntimeError("未生成 kernel_details.csv")
            for i in range(5):
                folder = directory / f"measured-{i}"
                folder.mkdir()
                if i != skip:
                    (folder / "kernel_details.csv").write_text(f"Name,Duration(us)\nExp,{duration}\n")
                (folder / "api_statistic.csv").write_text("API Name,Count\naclrtLaunchKernel,1\n")
            return SimpleNamespace(elapsed_us=duration, op_times={}, metadata={
                "perf_protocol": "restored_io_v2", "elapsed_us_aggregation": "median_of_invocation_totals",
                "step_kernel_us": [duration] * 5, "data_source": "kernel_details_csv", "measured_calls": 5})

        with patch.object(timing, "run_official", fake_run):
            timing.collect("Exp", project)
        return local.read(project / "performance/latency.json")

    def test_source_precision_marker_and_artifact_are_required(self):
        project = self.project()
        self.assertTrue(stage.precision_ok(project))
        (project / "precision/command_pass.json").unlink()
        self.assertFalse(stage.precision_ok(project))
        local.write(project / "precision/command_pass.json", {"exit_code": 0, "source_fingerprint": local.fingerprint(project)})
        (project / "precision/_C.abi3.so").write_bytes(b"replaced")
        self.assertFalse(stage.precision_ok(project))

    def test_timing_strict_gate_and_invalidation(self):
        base, child = self.project(), self.project(1)
        self.assertTrue(self.measure(base, 10)["accepted"])
        self.assertTrue(self.measure(child, 9.50)["accepted"])
        report = self.measure(child, 9.99)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["threshold_percent"], 0.0)
        self.assertAlmostEqual(report["improvement_percent"], 0.1)
        self.assertEqual(timing.latency(child), 9.99)
        self.assertEqual(len(list((child / "performance/samples").glob("*/kernel_details.csv"))), 5)
        (child / "op_kernel/k.cpp").write_text("changed")
        self.assertIsNone(timing.latency(child))
        with self.assertRaisesRegex(RuntimeError, "源码已变化"):
            timing.require_precision(child)

    def test_continue_from_each_faster_version_and_stop_on_tie_or_regression(self):
        self.measure(self.project(), 10)
        self.measure(self.project(1), 9.90)
        child = self.project(2)
        for duration in (9.90, 9.91):
            with self.subTest(duration=duration):
                report = self.measure(child, duration)
                self.assertFalse(report["accepted"])
                self.assertEqual(report["best_version"], 1)
                self.assertEqual(report["best_elapsed_us"], 9.90)
                self.assertTrue(worker.accepted(self.root / "Exp_1"))
        self.assertTrue(self.measure(child, 9.89)["accepted"])

    def test_case_or_device_change_cannot_be_accepted_as_a_new_baseline(self):
        base = self.project()
        self.measure(base, 10)
        self.meta["case_id"] = 1
        child = self.project(1)
        with self.assertRaisesRegex(RuntimeError, "同一设备及用例"):
            self.measure(child, 8)
        self.assertIsNone(timing.latency(child))
        local.write(base / "cannbench.json", self.meta)
        self.assertFalse(stage.precision_ok(base))

    def test_profiler_error_keeps_log_without_stale_latency(self):
        project = self.project()
        self.measure(project, 10)
        with self.assertRaisesRegex(RuntimeError, "未生成"):
            self.measure(project, None)
        log = (project / "performance/msprof.log").read_text()
        self.assertIn("fake profiler output", log)
        self.assertIn("未生成", log)
        self.assertIsNone(timing.latency(project))

    def test_legacy_and_corrupt_evidence_are_invalid(self):
        project = self.project()
        report = self.measure(project, 10)
        old = {"source_fingerprint": local.fingerprint(project), "task_duration_us": 1,
               "measurement_id": local.digest(self.meta), "accepted": True}
        local.write(project / "performance/latency.json", old)
        self.assertIsNone(timing.latency(project))
        local.write(project / "performance/latency.json", report)
        (project / "performance/samples/2/kernel_details.csv").write_text("tampered")
        self.assertIsNone(timing.latency(project))
        with self.assertRaisesRegex(FileNotFoundError, "kernel_details.csv"):
            self.measure(project, 9, skip=2)
        self.assertIsNone(timing.latency(project))

    def test_median_and_count_are_checked(self):
        self.assertTrue(local.valid_samples([6.233, 1, 100, 5, 12], 6.23))
        self.assertFalse(local.valid_samples([6.233, 1, 100, 5, 12], 5))
        self.assertFalse(local.valid_samples([1, 1, 1, 1], 1))
        for t in [0, float("inf"), float("nan"), -1]:
            self.assertFalse(local.valid_samples([1, 1, t, 1, 1], 1))

    def test_original_csv_must_match_reported_sample(self):
        folder = self.root / "0"
        folder.mkdir()
        (folder / "kernel_details.csv").write_text("Name,Duration(us)\nExp,2\nExp,3\n")
        with self.assertRaisesRegex(RuntimeError, "api_statistic.csv"):
            timing.verify_evidence(self.root, [5])
        (folder / "api_statistic.csv").write_text("API Name,Count\n")
        with self.assertRaisesRegex(RuntimeError, "不一致"):
            timing.verify_evidence(self.root, [3])
        timing.verify_evidence(self.root, [5])

    def test_same_toolchain_reuses_isolated_helper_build(self):
        utils = self.root / "utils"
        (utils / "cann_bench_utils").mkdir(parents=True)
        (utils / "cann_bench_utils/__init__.py").write_text("# offline stub")
        runtime = {"arch": "ascend910_93", "utils_sha256": local.tree_hash(utils)}

        def fake_build(cmd, **kwargs):
            self.assertEqual(cmd[-2:], ["setup.py", "cmake_build"])
            self.assertEqual(kwargs["env"]["NPU_ARCH"], runtime["arch"])
            (kwargs["cwd"] / "cann_bench_utils/_C.so").write_bytes(b"test")

        with (patch.object(local, "BASE", self.root), patch.object(local, "UTILS", utils),
              patch.object(sys, "path", sys.path.copy()), patch.dict(sys.modules),
              patch.object(timing.subprocess, "run", side_effect=fake_build) as build):
            sys.modules.pop("cann_bench_utils", None)
            timing.prepare_utils(runtime, None)
            timing.prepare_utils(runtime, None)
            self.assertEqual(build.call_count, 1)
            self.assertFalse((utils / "cann_bench_utils/_C.so").exists())

    def test_evaluator_import_sees_native_helper_before_source_namespace(self):
        src = self.root / "src"
        utils = src / "cann_bench_utils"
        utils.mkdir(parents=True)
        runtime = {"device": 0, "timing": local.TIMING, "utils_sha256": local.tree_hash(utils)}
        package = self.root / "native" / local.digest(runtime) / "cann_bench_utils"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("cann_bench_clone = object()")
        (src / "kernel_eval").mkdir()
        (src / "kernel_eval/__init__.py").write_text("")
        # Like kernel_eval.input_pool, the evaluator binds this name on first import.
        (src / "kernel_eval/config.py").write_text(
            "from cann_bench_utils import cann_bench_clone\nraise RuntimeError('helper loaded')\n")
        with (patch.multiple(local, BASE=self.root, BENCH=self.root, UTILS=utils),
              patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ),
              patch.dict(sys.modules, {"torch": SimpleNamespace(), "torch_npu": SimpleNamespace()})):
            for key in ("kernel_eval", "kernel_eval.config", "cann_bench_utils"):
                sys.modules.pop(key, None)
            with self.assertRaisesRegex(RuntimeError, "helper loaded"):
                timing.run_official(self.root, {"runtime": runtime}, 0, self.root, None)
