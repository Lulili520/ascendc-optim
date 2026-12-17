"""Local CANNBench Direct Launch integration. No account or submission API."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import sys
import tempfile
from pathlib import Path

from suite_config import LOCAL_SUITE, load_suite_manifest, suite_paths

ROOT = Path(__file__).resolve().parents[1]
DATA, BASE, _ = suite_paths(ROOT, LOCAL_SUITE)
BENCH = DATA / "cann-bench"
TEMPLATE = BENCH / "examples/direct_launch_example"
UTILS = BENCH / "src/cann_bench_utils"
SEED = 1234
TIMING = {"version": "v2.1.1", "protocol": "restored_io_v2", "level": "Level1",
          "warmup": 3, "repeat": 5, "freq_boost": True,
          "aggregation": "median_of_invocation_totals"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tree_hash(*paths):
    h = hashlib.sha256()
    for root in paths:
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if path.is_file() and "__pycache__" not in path.parts:
                h.update((root.name + "/" + str(path.relative_to(root))).encode() + b"\0")
                h.update(path.read_bytes())
    return h.hexdigest()


def cases(entry):
    import yaml
    return yaml.safe_load((DATA / entry["reference"] / "cases.yaml").read_text())["cases"]


def agent_contract(operator, project):
    entry = load_suite_manifest(ROOT, LOCAL_SUITE)[operator]
    meta = read(project / "cannbench.json")
    keys = ("case_id", "input_shape", "dtype", "attrs")
    return {"local_case": meta["case_id"], "schema": meta["schema"],
            "public_shapes": [{k: case.get(k) for k in keys} for case in cases(entry)],
            "editable": ["op_kernel/"], "read_only": ["op_host/"],
            "rule": "对本地用例计算静态工作量，逐路径证明全部合法形状、类型和参数仍正确。禁止按用例特判。"}


def spec(entry, case_id, runtime):
    import yaml
    source = entry.get("community_legacy")
    if not source:
        raise ValueError(f"{entry['operator']} 尚无 Direct Launch 源码，请先适配算子实现")
    op = DATA / source["source"]
    reference = DATA / entry["reference"]
    proto = yaml.safe_load((reference / "proto.yaml").read_text())
    selected = [c for c in cases(entry) if c["case_id"] == case_id]
    if len(selected) != 1:
        raise ValueError(f"{entry['operator']} 没有唯一的公开用例 {case_id}")
    return {"operator": entry["operator"], "function": entry["function"],
            "source": source["source"], "reference": entry["reference"],
            "case_id": case_id, "case": selected[0], "seed": SEED,
            "schema": proto["schema"], "names": [v["name"] for v in proto["inputs"]],
            "runtime": runtime, "version": DATA.name,
            "assets": tree_hash(op, reference / "cases.yaml", reference / "proto.yaml",
                                reference / "golden.py", TEMPLATE, BENCH / "src/kernel_eval")}


def prepare(base, meta, controller):
    """Normalize the source layout without importing any remote job directory."""
    source = DATA / meta["source"]
    if base.exists():
        if read(base / "cannbench.json") != meta or not (base / "workspace.json").is_file():
            raise ValueError(f"{base} 已存在，元数据不匹配，请使用独立工作区")
        if tree_hash(base / "op_kernel") != tree_hash(source / "op_kernel"):
            raise ValueError(f"{base} 基线已修改，拒绝覆盖或继续")
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent) as temp:
        project = Path(temp) / base.name
        shutil.copytree(source / "op_kernel", project / "op_kernel")
        shutil.copytree(source / "op_plugin", project / "op_host")
        write(project / "cannbench.json", meta)
        write(project / "workspace.json", {
            "operator": meta["operator"], "version": 0, "parent_version": None,
            "source_project": str(source), "vendor": "direct_" + meta["function"],
            "status": "PREPARED", "source_fingerprint": controller.fingerprint(project),
            "precision": None, "performance": None, "updated_at": controller.now()})
        project.rename(base)


def check_plugin(project, meta):
    source = DATA / meta["source"] / "op_plugin"

    def files(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    if not source.is_dir() or files(project / "op_host") != files(source):
        raise ValueError(f"{project} 的 Direct Launch 插件必须与原始源码一致")


def materialize(project, destination, meta):
    """Only the disposable build tree uses the original op_plugin directory name."""
    check_plugin(project, meta)
    source = DATA / meta["source"]
    shutil.copytree(TEMPLATE, destination, ignore=shutil.ignore_patterns(
        "add", "sqrt", "tests", "build", "dist", "*.so", "__pycache__", "*.egg-info"))
    op = destination / "csrc/ops" / source.name
    shutil.copytree(project / "op_host", op / "op_plugin")
    shutil.copytree(project / "op_kernel", op / "op_kernel")
    cmake = (source / "CMakeLists.txt").read_text()
    # Old solutions specified dav-2201 per operator. The v2 template sets it once.
    cmake = re.sub(r'(?m)^\s*"--npu-arch=dav-2201"\s*$', '', cmake)
    (op / "CMakeLists.txt").write_text(cmake)
    (destination / "cann_bench/__init__.py").write_text(
        "import torch\nfrom . import _C\n" +
        f"{meta['function']} = torch.ops.cann_bench.{meta['function']}\n")


def precision_valid(project, fingerprint):
    try:
        report = read(project / "precision/precision.json")
        completed = read(project / "precision/command_pass.json")
        workspace = read(project / "workspace.json")
        return bool(fingerprint and report["status"] == "PASS" and report["exit_code"] == 0
                    and completed == {"exit_code": 0, "source_fingerprint": fingerprint}
                    and workspace["precision"]["status"] == "PASS"
                    and workspace["source_fingerprint"] == report["source_fingerprint"] == fingerprint
                    and report["measurement_id"] == digest(read(project / "cannbench.json"))
                    and report["artifacts"] == artifact_stats(project))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def artifact_stats(project):
    # Avoid reading multi-GB arguments on every scheduler poll.
    result = {}
    for name in ("inputs.pt", "_C.abi3.so"):
        st = (project / "precision" / name).stat()
        result[name] = [st.st_size, st.st_mtime_ns, st.st_ino]
    return result


def evidence_hash(project):
    base = project / "performance/samples"
    return tree_hash(*(base / str(i) / filename for i in range(TIMING["repeat"])
                       for filename in ("kernel_details.csv", "api_statistic.csv")))


def valid_samples(steps, elapsed):
    return (isinstance(steps, list) and len(steps) == TIMING["repeat"]
            and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in steps)
            and type(elapsed) in (int, float) and elapsed > 0
            and elapsed == round(statistics.median(steps), 2))


def same_measurement(project, report):
    try:
        return (report.get("timing") == TIMING
                and report["measurement_id"] == digest(read(project / "cannbench.json"))
                and valid_samples(report["step_kernel_us"], report["elapsed_us"])
                and report["evidence_sha256"] == evidence_hash(project))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def detect(controller, baseline):
    import torch
    import torch_npu
    if not torch.npu.is_available():
        raise RuntimeError("没有可用的昇腾 NPU")
    if not hasattr(torch_npu, "profiler") or not (UTILS / "setup.py").is_file():
        raise RuntimeError("需要 torch_npu.profiler 和 v2.1.1 的 src/cann_bench_utils，请检查运行包")
    soc = torch.npu.get_device_name(0).replace(" ", "")
    arch = next((arch for prefix, arch in (("Ascend910B", "ascend910b"),
                 ("Ascend910_93", "ascend910_93"), ("Ascend950", "ascend950"))
                 if soc.startswith(prefix)), None)
    if not arch:
        raise RuntimeError(f"Direct Launch 无法确定 {soc} 对应的编译目标")
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    sdk = home / (platform.machine() + "-linux")
    compiler = sdk / "ccec_compiler/bin/bisheng"
    if not compiler.is_file():
        raise RuntimeError(f"找不到编译器 {compiler}")
    controller.SDK_INCLUDE_ROOTS = (sdk / "asc/include", sdk / "asc/impl")
    if not baseline and arch == "ascend950":
        raise RuntimeError("当前知识库缺少 dav-3510，950 仅可使用 --baseline 实测")
    if not baseline and not all(p.is_dir() for p in controller.SDK_INCLUDE_ROOTS):
        raise RuntimeError(f"SDK 头文件不完整，请检查 {sdk}/asc")
    return {"soc": soc, "arch": arch, "device": 0, "cann": str(home),
            "timing": TIMING, "utils_sha256": tree_hash(UTILS), "python": sys.implementation.cache_tag,
            "torch": str(torch.__version__), "torch_npu": str(torch_npu.__version__),
            "host": platform.node(), "compiler_mtime": compiler.stat().st_mtime_ns}


def run_baseline(controller, item):
    project = controller.WORKSPACE / (item["operator"] + "_0")
    for stage, ready in (("precision", controller.precision_ok), ("performance", controller.latency)):
        if ready(project):
            continue
        action = {"kind": "command", "stage": stage, "version": 0, "project": project}
        print(f"{project.name} {stage} ...", flush=True)
        if controller.run_command(item, action) or not ready(project):
            raise RuntimeError(f"{stage} 失败，详见 {project / stage} 和 {controller.RUNS}")
    print(f"{project.name} elapsed_us={controller.latency(project)} "
          f"samples_us={controller.latency_report(project)['step_kernel_us']}")


def show_best(controller, item):
    name = item["operator"]
    print(name, item["state"], item.get("result_reason", ""))
    accepted = [(n, controller.latency(p)) for n, p in controller.projects(name)
                if controller.accepted(p)]
    baseline = controller.latency(controller.WORKSPACE / f"{name}_0")
    if accepted and baseline:
        version, us = min(accepted, key=lambda pair: pair[1])
        print(f"best={name}_{version} elapsed_us={us:.2f} "
              f"improvement_vs_baseline={(baseline-us)/baseline:.2%}")


def local_queue(controller, names):
    old = controller.load_json(controller.QUEUE) or {}
    previous = old.get("inactive", {})
    previous.update({i["operator"]: i for i in old.get("items", [])})
    items = []
    for index, name in enumerate(names, 1):
        item = previous.pop(name, {"operator": name, "stage_attempts": {}})
        if item.get("state") == "environment_failed":
            action = controller.next_action(name)
            if action.get("environment_retry"):
                item["stage_attempts"].pop(controller.stage_key(action), None)
        item.update(position=index, state="pending")
        items.append(item)
    return {"generated_at": controller.now(), "mode": LOCAL_SUITE,
            "max_rounds": controller.MAX_ROUNDS, "items": items, "inactive": previous}


def main(controller):
    parser = argparse.ArgumentParser(prog="./cannbench.sh", description="本地 Direct Launch 优化，不提交远端")
    parser.add_argument("operators", nargs="+", help="例如 Exp 或 Exp SwiGlu")
    parser.add_argument("--case", type=int, default=1, help="固定的公开用例编号，默认 1")
    parser.add_argument("--baseline", action="store_true", help="只跑 _0 的精度和时延，不启动 Agent")
    args = parser.parse_args()
    if not (DATA / "operators.json").is_file():
        parser.error(f"缺少题库 {DATA}，请使用包含 kernel/ 的本地运行包")
    manifest = load_suite_manifest(ROOT, LOCAL_SUITE)
    aliases = {alias.lower(): name for name, row in manifest.items() for alias in (name, row["function"])}
    try:
        names = list(dict.fromkeys(aliases[v.lower()] for v in args.operators))
    except KeyError as error:
        parser.error(f"未知算子 {error}")
    try:
        for tool in ["cmake", "g++"] + ([] if args.baseline else ["codex", "npu-smi"]):
            if not shutil.which(tool):
                raise RuntimeError(f"当前环境缺少 {tool}")
        controller.DEVICE_VALIDATION_LOCK.parent.mkdir(parents=True, exist_ok=True)
        with controller.DEVICE_VALIDATION_LOCK.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            runtime = detect(controller, args.baseline)
            hardware = None
            if not args.baseline:
                sys.path.insert(0, str(ROOT / ".codex/skills/kernel-performance/scripts"))
                from probe_hardware import probe
                hardware = probe(0, soc=runtime["soc"])
        directory = BASE / f"{runtime['soc']}-{digest(runtime)[:12]}" / f"case_{args.case}"
        controller.configure_workspace(directory)
        controller.RUNS.mkdir(parents=True, exist_ok=True)
        if not args.baseline:
            controller.ASCENDC_TMPDIR.mkdir(parents=True, exist_ok=True)
        print(f"workspace={directory}", flush=True)
        with controller.LOCK.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if hardware:
                write(controller.HARDWARE_ROOT / "device_0.json", hardware)
                controller.architecture_profile()
            for name in names:
                meta = spec(manifest[name], args.case, runtime)
                base = directory / f"{name}_0"
                prepare(base, meta, controller)
                for _, path in controller.projects(name):
                    if read(path / "cannbench.json") != meta:
                        raise ValueError(f"不同设备、用例或源码不能共用 {path}")
                    check_plugin(path, meta)
            queue = local_queue(controller, names)
            if args.baseline:
                for item in queue["items"]:
                    run_baseline(controller, item)
                return
            controller.save(queue)
            if not controller.LOG.exists():
                controller.LOG.write_text("timestamp\tposition\toperator\tstage\treturncode\n")
            signal.signal(signal.SIGINT, controller.request_stop)
            signal.signal(signal.SIGTERM, controller.request_stop)
            controller.run_queue(queue)
            for item in queue["items"]:
                show_best(controller, item)
            if any(i["state"] not in {"completed_max_rounds", "stopped_no_strategy",
                                     "stopped_no_improvement"} for i in queue["items"]):
                raise SystemExit(1)
    except (RuntimeError, ValueError, KeyError, ImportError, OSError) as error:
        raise SystemExit(f"CANNBenchLocal: {error}") from error
