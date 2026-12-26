"""Versioned Direct Launch contract shared by OpenRSI and the device worker."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import shutil
import statistics
import tempfile
from pathlib import Path

from open_science import PROJECT
from open_science.cannbench import providers
from open_science.core.files import now, read, sha

ROOT = PROJECT
VERSION = providers.VERSION
DATA = ROOT / providers.DATA_DIR
BASE = ROOT / "kernel_workspace" / "CANNBenchLocal"
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp"}
BENCH = DATA / "cann-bench"
TEMPLATE = BENCH / "examples/direct_launch_example"
UTILS = BENCH / "src/cann_bench_utils"
PLANNING_ROUNDS = 10


def panel_gate(parent, current, initial):
    """Compare official hundredths exactly. Only a small positive gain needs confirmation."""
    if not len(parent) == len(current) == len(initial) == 5:
        raise ValueError("expected five paired cases")
    before, after, base = (
        [round(t * 100) for t in times] for times in (parent, current, initial)
    )
    if min(before + after + base) <= 0:
        raise ValueError("invalid panel timings")
    if any(
        t * 100 > min(p, b) * 105 for t, p, b in zip(after, before, base, strict=True)
    ):
        return "regression"
    old, new = math.prod(before), math.prod(after)
    if new >= old:
        return "no_gain"
    return "confirm" if new * 100**5 >= old * 99**5 else "pass"


MAX_COMPILE_REPAIRS = 3
MAX_ATTEMPTS = PLANNING_ROUNDS * (1 + MAX_COMPILE_REPAIRS)
DEFAULT_EVAL_LIMIT = 1 + MAX_ATTEMPTS  # Include the seed baseline.

SEED = 0
PRECISION = {
    "protocol": "cannbench-2.1.1",
    "checker": "relative_error",
    "golden": "fp64_cpu",
    "eval_seed": SEED,
}
TIMING = {
    "version": "v2.1.1",
    "protocol": "restored_io_v2",
    "level": "Level1",
    "warmup": 3,
    "repeat": 5,
    "freq_boost": True,
    "aggregation": "median_of_invocation_totals",
}


def profile(hardware):
    soc = hardware["identity"]["soc"]
    if soc.startswith(("Ascend910B", "Ascend910_93")):
        return "dav-2201"
    raise ValueError(f"缺少 {soc} 的架构契约")


def load_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def tree_hash(*paths):
    h = hashlib.sha256()
    for root in paths:
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if path.is_file() and "__pycache__" not in path.parts:
                h.update(
                    (root.name + "/" + str(path.relative_to(root))).encode() + b"\0"
                )
                h.update(path.read_bytes())
    return h.hexdigest()


def cases(entry):
    import yaml

    return yaml.safe_load((DATA / entry["reference"] / "cases.yaml").read_text())[
        "cases"
    ]


def spec(entry, case_id, runtime, provider="auto"):
    import yaml

    provider, source = providers.select(entry, provider)
    if not source:
        raise ValueError(
            f"{entry['operator']} 尚无 Direct Launch 源码，请先适配算子实现"
        )
    op = ROOT / source
    providers.verify_snapshot(ROOT, entry, op)
    reference = DATA / entry["reference"]
    adapter = {}
    if provider == "aoa":
        # The positional argument tuple comes from Golden. AOA can reorder
        # attrs or accept them via **kwargs. Bind by name for both stages.
        fn = next(
            n
            for n in ast.parse((reference / "golden.py").read_bytes()).body
            if isinstance(n, ast.FunctionDef) and n.name == entry["function"]
        )
        adapter = dict(
            arguments=[a.arg for a in fn.args.args],
            bundle_sha256=providers.verify_aoa(ROOT, entry["id"]),
        )
    proto = yaml.safe_load((reference / "proto.yaml").read_text())
    selected = [c for c in cases(entry) if c["case_id"] == case_id]
    if len(selected) != 1:
        raise ValueError(f"{entry['operator']} 没有唯一的公开用例 {case_id}")
    return {
        **adapter,
        "operator": entry["operator"],
        "function": entry["function"],
        "source": source,
        "provider": provider,
        "revision": providers.revision(ROOT, provider),
        "reference": entry["reference"],
        "case_id": case_id,
        "case": selected[0],
        "seed": SEED,
        "precision_protocol": PRECISION,
        "schema": proto["schema"],
        "names": [v["name"] for v in proto["inputs"]],
        "runtime": runtime,
        "version": DATA.name,
        "assets": tree_hash(
            op / "op_kernel",
            op / "op_plugin",
            op / "CMakeLists.txt",
            *([providers.wrapper(op)] if provider == "aoa" else []),
            reference / "cases.yaml",
            reference / "proto.yaml",
            reference / "golden.py",
            TEMPLATE,
            BENCH / "src/kernel_eval",
        ),
    }


def prepare(base, meta):
    """Normalize the source layout without importing any remote job directory."""
    source = ROOT / meta["source"]
    if base.exists():
        if (
            digest(read(base / "cannbench.json")) != digest(meta)
            or not (base / "workspace.json").is_file()
        ):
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
        write(
            project / "workspace.json",
            {
                "operator": meta["operator"],
                "version": 0,
                "parent_version": None,
                "source_project": str(source),
                "vendor": "direct_" + meta["function"],
                "status": "PREPARED",
                "source_fingerprint": fingerprint(project),
                "precision": None,
                "performance": None,
                "updated_at": now(),
            },
        )
        project.rename(base)


def check_plugin(project, meta):
    source = ROOT / meta["source"] / "op_plugin"

    def files(root):
        return {
            p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()
        }

    if not source.is_dir() or files(project / "op_host") != files(source):
        raise ValueError(f"{project} 的 Direct Launch 插件必须与原始源码一致")


def materialize(project, destination, meta):
    """Only the disposable build tree uses the original op_plugin directory name."""
    check_plugin(project, meta)
    source = ROOT / meta["source"]
    shutil.copytree(
        TEMPLATE,
        destination,
        ignore=shutil.ignore_patterns(
            "add", "sqrt", "tests", "build", "dist", "*.so", "__pycache__", "*.egg-info"
        ),
    )
    op = destination / "csrc/ops" / source.name
    shutil.copytree(project / "op_host", op / "op_plugin")
    shutil.copytree(project / "op_kernel", op / "op_kernel")
    cmake = (source / "CMakeLists.txt").read_text()
    # Old solutions specified dav-2201 per operator. The v2 template sets it once.
    cmake = re.sub(r'(?m)^\s*"--npu-arch=dav-2201"\s*$', "", cmake)
    (op / "CMakeLists.txt").write_text(cmake)
    if meta["provider"] == "aoa":
        if meta["function"] == "linear_cross_entropy":
            shutil.copytree(source.parents[1] / "compat", destination / "csrc/compat")
        shutil.copy2(providers.wrapper(source), destination / "cann_bench/__init__.py")
        return
    (destination / "cann_bench/__init__.py").write_text(
        "import torch\nfrom . import _C\n"
        + f"{meta['function']} = torch.ops.cann_bench.{meta['function']}\n"
    )


def precision_valid(project, fingerprint):
    try:
        report = read(project / "precision/precision.json")
        completed = read(project / "precision/command_pass.json")
        workspace = read(project / "workspace.json")
        return bool(
            fingerprint
            and report["status"] == "PASS"
            and report.get("precision_protocol") == PRECISION
            and report.get("checker_passed") is True
            and report["exit_code"] == 0
            and completed == {"exit_code": 0, "source_fingerprint": fingerprint}
            and workspace["precision"]["status"] == "PASS"
            and workspace["source_fingerprint"]
            == report["source_fingerprint"]
            == fingerprint
            and report["measurement_id"] == digest(read(project / "cannbench.json"))
            and report["artifacts"] == artifact_stats(project)
        )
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
    return tree_hash(
        *(
            base / str(i) / filename
            for i in range(TIMING["repeat"])
            for filename in ("kernel_details.csv", "api_statistic.csv")
        )
    )


def valid_samples(steps, elapsed):
    return (
        isinstance(steps, list)
        and len(steps) == TIMING["repeat"]
        and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in steps)
        and type(elapsed) in (int, float)
        and elapsed > 0
        and elapsed == round(statistics.median(steps), 2)
    )


def same_measurement(project, report):
    try:
        return (
            report.get("timing") == TIMING
            and report["measurement_id"] == digest(read(project / "cannbench.json"))
            and valid_samples(report["step_kernel_us"], report["elapsed_us"])
            and report["evidence_sha256"] == evidence_hash(project)
        )
    except (OSError, KeyError, ValueError, TypeError):
        return False


def sources(project):
    files = {}
    for folder in ("op_host", "op_kernel"):
        root = project / folder
        if root.is_symlink() or not root.is_dir():
            raise ValueError("bad source directory")
        for p in sorted(root.rglob("*")):
            if p.is_symlink() or not (p.is_dir() or p.is_file()) or ".git" in p.parts:
                raise ValueError(f"invalid source entry {p}")
            if p.is_file():
                files[p.relative_to(project).as_posix()] = p.read_bytes()
    return files


def fingerprint(project):
    return sha(
        b"".join(k.encode() + b"\0" + v for k, v in sorted(sources(project).items()))
    )


def entry(operator):
    for row in read(DATA / "operators.json")["operators"]:
        if row["operator"] == operator:
            return dict(row, function=row["id"])
    raise ValueError(f"unknown operator {operator}")


def improves(duration, best):
    """One acceptance rule shared by the NPU receipt and OpenRSI Evolve."""
    return best is None or duration < best


LACT_HEADER = "repositories/aoa-cannbench-auto/AOA/lact_ttt_chunk/csrc/ops/lact_ttt_chunk/op_kernel/include/lact_ttt_chunk_launch.h"
LACT_SHA = "0ef90a623fd40b4cb1d1e40c458103731ae20a65a04ea606473fe0eb39fa4c45"

DEVICE_SOURCES = (
    LACT_HEADER,
    "knowledge/optimization/taxonomy.json",
    "src/open_science/__init__.py",
    "src/open_science/ascendc/__init__.py",
    "src/open_science/ascendc/contract.py",
    "src/open_science/cannbench/__init__.py",
    "src/open_science/cannbench/providers.py",
    "src/open_science/core/__init__.py",
    "src/open_science/core/files.py",
    "repositories/lock.json",
    "repositories/snapshot.sha256",
    "repositories/aoa.json",
    "src/open_science/ascendc/workspace.py",
    *(
        "src/open_science/ascendc/npu/" + file
        for file in (
            "__init__.py",
            "worker.py",
            "stage.py",
            "precision.py",
            "scoring.py",
            "timing.py",
            "failure.py",
            "hardware.py",
            "hardware_probe.cpp",
        )
    ),
    *(
        "skills/kernel-" + file
        for file in (
            "strategy/scripts/validate_strategy.py",
            "strategy/scripts/validate_planning.py",
            "implementation/scripts/validate_implementation.py",
            "implementation/scripts/validate_source_effect.py",
        )
    ),
)


def device_version():
    return digest({key: sha((ROOT / key).read_bytes()) for key in DEVICE_SOURCES})
