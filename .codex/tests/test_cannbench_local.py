"""Offline tests. No compiler, NPU, Codex session or CANNBench account needed."""
import importlib.util
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

CODEX = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODEX), str(CODEX / "skills/kernel-performance/scripts"),
                str(CODEX / "skills/kernel-precision/scripts")]
import cannbench_local as local
import cannbench_profile as profile
import collect_performance as perf
import direct_launch


def controller():
    spec = importlib.util.spec_from_file_location("local_controller", CODEX / "run_kernelbench_optimization.py")
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "argv", ["controller", "--suite", local.LOCAL_SUITE]):
        spec.loader.exec_module(module)
    return module


class LocalGateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q = controller()
        self.q.configure_workspace(self.root)
        self.q.DEVICE_VALIDATION_LOCK = self.root / "device_validation.lock"
        self.q.RUNS.mkdir()
        self.meta = {"function": "exp", "operator": "Exp", "case_id": 12,
                     "runtime": {"soc": "Ascend910B2C", "device": 0}}
        p = patch.object(perf, "SUITE", local.LOCAL_SUITE)
        p.start()
        self.addCleanup(p.stop)

    def project(self, index=0):
        project = self.root / f"Exp_{index}"
        local.write(project / "cannbench.json", self.meta)
        (project / "op_kernel").mkdir()
        (project / "op_kernel/k.cpp").write_text("__global__ __aicore__ void exp_kernel() {}")
        (project / "precision").mkdir()
        for name in ("inputs.pt", "_C.abi3.so"):
            (project / "precision" / name).write_bytes(b"offline test")
        fp = self.q.fingerprint(project)
        local.write(project / "workspace.json", {"precision": {"status": "PASS"}, "source_fingerprint": fp})
        local.write(project / "precision/precision.json", {
            "status": "PASS", "source_fingerprint": fp, "exit_code": 0,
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

        with (patch.object(profile, "run_official", fake_run),
              patch.object(perf, "run", side_effect=AssertionError("unexpected msprof fallback")),
              patch.object(perf, "load_suite_manifest", return_value={"Exp": {}})):
            perf.collect("Exp", 0, False, str(project))
        return self.q.latency_report(project)

    def test_source_precision_marker_and_artifact_are_required(self):
        project = self.project()
        self.assertTrue(self.q.precision_ok(project))
        (project / "precision/command_pass.json").unlink()
        self.assertFalse(self.q.precision_ok(project))
        for code, stdout, accepted in [(0, "no result", False), (2, "precision=PASS", False),
                                       (0, "precision=PASS case=12", True)]:
            def run(args, cwd, stdout=None, **kwargs):
                stdout.write(message + "\n")
                stdout.flush()
                return code

            message = stdout
            action = {"kind": "command", "version": 0, "project": project, "stage": "precision"}
            with patch.object(self.q, "managed_run", run):
                self.q.run_command({"operator": "Exp", "position": 1}, action)
            self.assertEqual(self.q.precision_ok(project), accepted)
        (project / "precision/_C.abi3.so").write_bytes(b"replaced")
        self.assertFalse(self.q.precision_ok(project))

    def test_timing_strict_gate_and_invalidation(self):
        base, child = self.project(), self.project(1)
        self.assertTrue(self.measure(base, 10)["accepted"])
        self.assertTrue(self.measure(child, 9.50)["accepted"])
        report = self.measure(child, 9.99)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["threshold_percent"], 0.0)
        self.assertAlmostEqual(report["improvement_percent"], 0.1)
        self.assertEqual(self.q.latency(child), 9.99)
        self.assertEqual(self.q.next_action("Exp"), {
            "kind": "agent", "stage": "planning", "version": 1, "project": child})
        self.assertEqual(len(list((child / "performance/samples").glob("*/kernel_details.csv"))), 5)
        (child / "op_kernel/k.cpp").write_text("changed")
        self.assertIsNone(self.q.latency(child))
        with self.assertRaisesRegex(RuntimeError, "源码已变化"):
            perf.require_precision(child)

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
                with (patch.object(self.q, "strategy_ok", return_value=True),
                      patch.object(self.q, "implementation_ok", return_value=True)):
                    self.assertEqual(self.q.next_action("Exp")["state"], "stopped_no_improvement")
                self.assertTrue(self.q.accepted(self.root / "Exp_1"))
        self.assertTrue(self.measure(child, 9.89)["accepted"])
        self.assertEqual(self.q.next_action("Exp"), {
            "kind": "agent", "stage": "planning", "version": 2, "project": child})

    def test_case_or_device_change_cannot_be_accepted_as_a_new_baseline(self):
        base = self.project()
        self.measure(base, 10)
        self.meta["case_id"] = 1
        child = self.project(1)
        with self.assertRaisesRegex(RuntimeError, "同一设备及用例"):
            self.measure(child, 8)
        self.assertIsNone(self.q.latency(child))
        local.write(base / "cannbench.json", self.meta)
        self.assertFalse(self.q.precision_ok(base))

    def test_profiler_error_keeps_log_without_stale_latency(self):
        project = self.project()
        self.measure(project, 10)
        with self.assertRaisesRegex(RuntimeError, "未生成"):
            self.measure(project, None)
        log = (project / "performance/msprof.log").read_text()
        self.assertIn("fake profiler output", log)
        self.assertIn("未生成", log)
        self.assertIsNone(self.q.latency(project))

    def test_legacy_and_corrupt_evidence_are_invalid(self):
        project = self.project()
        report = self.measure(project, 10)
        old = {"source_fingerprint": self.q.fingerprint(project), "task_duration_us": 1,
               "measurement_id": local.digest(self.meta), "accepted": True}
        (project / "performance/op_summary_PipeUtilization.csv").write_text("old")
        local.write(project / "performance/latency.json", old)
        self.assertIsNone(self.q.latency(project))
        self.assertIsNone(perf.latency(project))
        local.write(project / "performance/latency.json", report)
        (project / "performance/samples/2/kernel_details.csv").write_text("tampered")
        self.assertIsNone(self.q.latency(project))
        with self.assertRaisesRegex(FileNotFoundError, "kernel_details.csv"):
            self.measure(project, 9, skip=2)
        self.assertIsNone(self.q.latency(project))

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
            profile.verify_evidence(self.root, [5])
        (folder / "api_statistic.csv").write_text("API Name,Count\n")
        with self.assertRaisesRegex(RuntimeError, "不一致"):
            profile.verify_evidence(self.root, [3])
        profile.verify_evidence(self.root, [5])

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
              patch.object(profile.subprocess, "run", side_effect=fake_build) as build):
            sys.modules.pop("cann_bench_utils", None)
            profile.prepare_utils(runtime, None)
            profile.prepare_utils(runtime, None)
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
                profile.run_official(self.root, {"runtime": runtime}, 0, self.root, None)

    def test_other_operator_history_survives_switching_queues(self):
        first = local.local_queue(self.q, ["Exp"])
        first["items"][0]["replan_history"] = ["failure"]
        self.q.save(first)
        self.assertEqual(local.read(self.q.QUEUE)["min_improvement_percent"], 0.0)
        self.q.save(local.local_queue(self.q, ["SwiGlu"]))
        self.assertEqual(local.local_queue(self.q, ["Exp"])["items"][0]["replan_history"], ["failure"])


@unittest.skipUnless((local.DATA / "operators.json").exists(), "CANNBench assets unavailable")
class LocalAssetsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q = controller()
        self.q.configure_workspace(self.root)
        self.manifest = local.load_suite_manifest(local.ROOT, local.LOCAL_SUITE)

    def test_materialize_legacy_sources_without_example_ops_or_private_files(self):
        count = 0
        for name, row in self.manifest.items():
            if not row.get("community_legacy"):
                continue
            meta = local.spec(row, 1, {})
            project = self.root / f"{name}_0"
            local.prepare(project, meta, self.q)
            build = project / "build"
            local.materialize(project, build, meta)
            ops = [p for p in (build / "csrc/ops").iterdir() if p.is_dir()]
            self.assertEqual(len(ops), 1)
            self.assertTrue((ops[0] / "op_plugin").is_dir())
            self.assertTrue((ops[0] / "op_kernel").is_dir())
            self.assertNotIn("dav-2201", (ops[0] / "CMakeLists.txt").read_text())
            self.assertFalse(list(project.rglob("configure.sh")))
            self.assertFalse(list(project.rglob("receipt.json")))
            count += 1
        self.assertEqual(count, 39)
        missing = next(v for v in self.manifest.values() if not v.get("community_legacy"))
        with self.assertRaisesRegex(ValueError, "尚无 Direct Launch"):
            local.spec(missing, 1, {})

    def test_planning_contains_public_shapes_and_clean_child(self):
        project = self.root / "Exp_0"
        meta = local.spec(self.manifest["Exp"], 12, {})
        local.prepare(project, meta, self.q)
        local.write(self.q.HARDWARE_ROOT / "device_0.json", {"identity": {"soc": "Ascend910_9362"}})
        local.write(project / "precision/precision.json", {"input_metadata": [{"name": "x"}]})
        action = {"project": project, "stage": "planning", "version": 0}
        payload = local.read(self.q.stage_input("Exp", action, 1))
        self.assertEqual(len(payload["cannbench"]["public_shapes"]), 20)
        self.assertEqual(payload["cannbench"]["local_case"], 12)
        self.assertEqual(payload["architecture_profile"], "dav-2201")
        self.assertTrue(any("exp_kernel.cpp" in path for path in payload["kernel_files"]))
        self.assertTrue(any("exp_plugin.cpp" in path for path in payload["host_files"]))
        self.assertNotIn("golden.py", json.dumps(payload))
        local.write(project / "strategy/strategy.json", {"strategy": {
            "targets": ["op_kernel/exp_kernel.cpp::exp_kernel"], "kinds": ["vectorize"]}})
        child = self.root / "Exp_1"
        self.q.prepare_child(project, child, "Exp")
        self.assertEqual(local.read(child / "cannbench.json"), meta)
        self.assertFalse((child / "precision").exists())
        self.assertEqual(local.read(child / "workspace.json")["status"], "PREPARED")
        (child / "op_host/exp_plugin.cpp").write_text("// changed")
        with self.assertRaisesRegex(ValueError, "插件"):
            local.check_plugin(child, meta)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch unavailable")
    def test_fake_device_runs_local_baseline_only_and_reuses_it(self):
        # Exercise the bundled OpRunner, RestoredCall, CSV parser and aggregation on CPU.
        import torch
        sys.path.insert(0, str(local.BENCH / "src"))
        from kernel_eval.eval.perf_eval import PerfEvaluator
        from kernel_eval.utils.device_manager import DeviceManager
        device = SimpleNamespace(set_device=lambda d: None, synchronize=lambda: None,
                                 get_device_name=lambda d: "Ascend910B2C", is_available=lambda: True)
        runtime = {"soc": "Ascend910B2C", "arch": "ascend910b", "device": 0, "timing": local.TIMING}
        self.q.DEVICE_VALIDATION_LOCK = self.root / "device_validation.lock"
        self.q.ASCENDC_TMPDIR = self.root / "tmp"
        calls = []

        def fake_build(project, meta, log):
            calls.append("build")
            (project / "precision/_C.abi3.so").write_bytes(b"test")

        def fake_exp(x, base, scale, shift):
            calls.append("exp")
            if calls.count("exp") > 1:
                return x.clone()
            return torch.exp(x.float() * scale + shift).to(x.dtype)

        def fake_command(cmd, cwd, stdout, **kwargs):
            args = shlex.split(cmd[-1])
            project = Path(args[args.index("--project-dir") + 1])
            if "validate_precision.py" in cmd[-1]:
                from contextlib import redirect_stdout
                with redirect_stdout(stdout):
                    direct_launch.validate("Exp", project)
                stdout.flush()
            else:
                perf.collect("Exp", 0, False, str(project))
            return 0

        # Individual kernel medians add to 3. The median of complete calls is 10.
        steps = [(8, 1), (1, 8), (1, 1), (20, 1), (1, 100)]
        def fake_profiler(evaluator, invoke, directory, warmup, repeat, **kwargs):
            self.assertEqual((warmup, repeat), (0, 1))
            i = int(Path(directory).name.split("-")[-1])
            self.assertEqual(calls.count("exp"), 5 + i)
            invoke()
            a, b = steps[i]
            (Path(directory) / "kernel_details.csv").write_text(
                f"Name,Duration(us)\nfirst,{a}\nsecond,{b}\nfirst,1\n")
            (Path(directory) / "api_statistic.csv").write_text("API Name,Count\naclrtLaunchKernel,3\n")

        with (patch.object(sys, "argv", ["script", "Exp", "--case", "12", "--baseline"]),
              patch.object(local, "BASE", self.root), patch.object(local, "detect", return_value=runtime),
              patch.object(local.shutil, "which", return_value="placeholder"),
              patch.object(self.q, "managed_run", fake_command),
              patch.dict(os.environ), patch.object(perf, "SUITE", local.LOCAL_SUITE),
              patch.object(profile, "prepare_utils"), patch.object(DeviceManager, "to_device", lambda _, x: x),
              patch.object(PerfEvaluator, "_prepare_warmup_tensors"),
              patch.object(PerfEvaluator, "_boost_freq_and_clear_cache") as boost,
              patch.object(PerfEvaluator, "_clear_cache") as clear,
              patch.object(PerfEvaluator, "_profile", fake_profiler),
              patch.object(direct_launch, "build", fake_build),
              patch.dict(sys.modules, {"torch_npu": SimpleNamespace()}),
              patch.object(torch, "npu", device, create=True),
              patch.object(torch.Tensor, "npu", lambda x: x, create=True),
              patch.object(torch.ops, "load_library", lambda path: None),
              patch.object(torch.ops, "cann_bench", SimpleNamespace(exp=fake_exp))):
            local.main(self.q)
            local.main(self.q)
        self.assertEqual(calls, ["build"] + ["exp"] * 10)
        self.assertEqual(boost.call_count, 1)
        self.assertEqual(clear.call_count, 5)
        report = self.q.latency_report(self.q.WORKSPACE / "Exp_0")
        self.assertEqual(report["step_kernel_us"], [10, 10, 3, 22, 102])
        self.assertEqual(report["elapsed_us"], 10)
        self.assertEqual(self.q.next_action("Exp")["stage"], "planning")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch unavailable")
    def test_exp_public_input_and_golden_on_cpu(self):
        import torch
        meta = local.spec(self.manifest["Exp"], 12, {})
        module = direct_launch.precision.load_python_file(local.DATA / meta["reference"] / "golden.py")
        args = direct_launch.arguments(meta, module)
        self.assertEqual((args[0].shape, args[0].dtype), ((1000007,), torch.bfloat16))
        self.assertEqual(args[1:], (-1.0, 0.5, 0.5))
        y = module.exp(*args)
        self.assertEqual(direct_launch.compare(y, y.clone(), torch), (0, 0))
        x = torch.tensor([float("inf")])
        self.assertEqual(direct_launch.compare(x, x, torch), (0, 0))
        for bad in [float("nan"), -float("inf"), 42]:
            with self.assertRaises(AssertionError):
                direct_launch.compare(x, torch.tensor([float(bad)]), torch)


if __name__ == "__main__":
    unittest.main()
