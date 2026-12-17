import csv
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_performance as perf
import probe_hardware
from collect_performance import msprof_command, parse_task_duration, preserve_pipe_utilization_csv


class LatencyTest(unittest.TestCase):
    def test_arm_config_alias_is_one_file_but_distinct_configs_are_ambiguous(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Path("data/platform_config/Ascend910B2.ini")
            native = root / "aarch64-linux" / config
            native.parent.mkdir(parents=True)
            native.write_text("[SoCInfo]\nai_core_cnt=24\nvector_core_cnt=48\n"
                              "[AICoreSpec]\ncube_freq=1800\n[AICoreMemoryRates]\nddr_rate=32\n")
            (root / "arm64-linux").symlink_to("aarch64-linux", target_is_directory=True)
            values = {"aic_core_count": 24, "aiv_core_count": 48, "hbm_bytes_per_cycle_per_core": 32}
            result = probe_hardware.platform_config(root, "Ascend 910B2", values)
            self.assertEqual(result["cube_frequency_mhz"], 1800)
            other = root / "other-linux" / config
            other.parent.mkdir(parents=True)
            other.write_text(native.read_text())
            with self.assertRaisesRegex(RuntimeError, "无法唯一定位"):
                probe_hardware.platform_config(root, "Ascend 910B2", values)

    def test_child_without_comparable_latency_is_not_a_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(perf.best_prior(Path(directory) / "Op_0"))
            with self.assertRaisesRegex(RuntimeError, "缺少有效的历史时延"):
                perf.best_prior(Path(directory) / "Op_1")

    def test_task_duration_accepts_any_decrease_at_csv_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / "Op_1"
            child.mkdir()
            source = root / "op_summary.csv"
            with (patch.object(perf, "resolve_operator", return_value=({}, child)),
                  patch.object(perf, "require_precision", return_value="fingerprint"),
                  patch.object(perf, "best_prior", return_value=(0, 10.0)),
                  patch.object(perf, "shell_prefix", return_value=""),
                  patch.object(perf, "run"), patch.object(perf, "latest", return_value=source)):
                for duration, expected in [(9.999, True), (10, False), (10.001, False)]:
                    with self.subTest(duration=duration):
                        source.write_text(f"Op Name,Task Type,Task Duration(us)\nOp,AI_CORE,{duration}\n")
                        report = perf.load_json(perf.collect("Op", 0, False, str(child)))
                        self.assertEqual(report["task_duration_us"], duration)
                        self.assertEqual(report["accepted"], expected)
                        self.assertEqual(report["threshold_percent"], 0.0)

    def test_msprof_command_exports_csv(self):
        command = msprof_command(Path("/tmp/profile"), "python runner.py")
        self.assertIn("--export=on", command)
        self.assertIn("--aic-metrics=PipeUtilization", command)

    def test_selects_exact_operator_instead_of_last_task(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "op_summary.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["Op Name", "Task Type", "Task Duration(us)"])
                writer.writeheader()
                writer.writerow({"Op Name": "WantedCustom", "Task Type": "AI_VECTOR_CORE", "Task Duration(us)": "12.5"})
                writer.writerow({"Op Name": "Unrelated", "Task Type": "AI_VECTOR_CORE", "Task Duration(us)": "1"})
            self.assertEqual(parse_task_duration(path, "WantedCustom"), 12.5)

    def test_preserves_pipe_utilization_csv_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            report = root / "performance"
            report.mkdir()
            source.write_bytes(b"Op Name,Task Duration(us)\nWantedCustom,12.5\n")
            target = preserve_pipe_utilization_csv(source, report)
            self.assertEqual(target.name, "op_summary_PipeUtilization.csv")
            self.assertEqual(target.read_bytes(), source.read_bytes())


if __name__ == "__main__":
    unittest.main()
