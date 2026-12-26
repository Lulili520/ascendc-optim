"""Build and validate one public Direct Launch case, without installing wheels."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import UTC, datetime
from pathlib import Path

from open_science.cannbench.providers import verify_aoa, wrapper

from ..contract import (
    BASE,
    BENCH,
    DATA,
    LACT_HEADER,
    LACT_SHA,
    PRECISION,
    ROOT,
    artifact_stats,
    digest,
    materialize,
    read,
    write,
)
from ..contract import fingerprint as source_fingerprint

ENVIRONMENT_TOKENS = (
    "no space left on device",
    "not enough space left",
    "device or resource busy",
    "resource temporarily unavailable",
)


def write_result(project: Path, result: dict) -> None:
    result_dir = project / "precision"
    result_dir.mkdir(exist_ok=True)
    (result_dir / "precision.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (result_dir / "precision.log").write_text(
        "\n".join(f"{key}={value}" for key, value in result.items()) + "\n",
        encoding="utf-8",
    )
    workspace_path = project / "workspace.json"
    workspace = (
        json.loads(workspace_path.read_text()) if workspace_path.is_file() else {}
    )
    workspace.update(
        {
            "operator": result["operator"],
            "status": "PRECISION_PASS",
            "source_fingerprint": result["source_fingerprint"],
            "precision": {
                "status": "PASS",
                "exit_code": 0,
                "precision_protocol": result["precision_protocol"],
                "checker_metrics": result["checker_metrics"],
                "result": "precision/precision.json",
            },
            "performance": None,
            "updated_at": result["completed_at"],
        }
    )
    workspace_path.write_text(
        json.dumps(workspace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_failure(
    project: Path,
    name: str,
    error: BaseException,
    failure_stage: str,
    stage: str,
    log_path: Path,
) -> None:
    completed_at = datetime.now(UTC).isoformat()
    fingerprint = source_fingerprint(project)
    exit_code = (
        error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
    )
    if not log_path.is_file():
        log_path.parent.mkdir(exist_ok=True)
        log_path.write_text(str(error) + "\n", encoding="utf-8")
    relative_log = log_path.relative_to(project).as_posix()
    failure_status = (
        "ADAPTER_MISSING"
        if failure_stage == "adapter"
        else "ENVIRONMENT_FAILED"
        if failure_stage == "environment"
        else "BUILD_FAILED"
        if failure_stage == "build"
        else "PRECISION_FAILED"
    )
    result = {
        "operator": name,
        "status": failure_status,
        "exit_code": exit_code,
        "failure_stage": failure_stage,
        "failure_type": getattr(error, "failure_type", None),
        "stage": stage,
        "reason": str(error),
        "log": relative_log,
        "source_fingerprint": fingerprint,
        "completed_at": completed_at,
    }
    result_dir = project / "precision"
    result_dir.mkdir(exist_ok=True)
    (result_dir / "precision.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (result_dir / "precision.log").write_text(
        "\n".join(f"{key}={value}" for key, value in result.items()) + "\n",
        encoding="utf-8",
    )
    workspace_path = project / "workspace.json"
    workspace = (
        json.loads(workspace_path.read_text()) if workspace_path.is_file() else {}
    )
    workspace.update(
        {
            "operator": name,
            "status": failure_status,
            "source_fingerprint": fingerprint,
            "precision": {
                "status": "NOT_RUN"
                if failure_stage in {"adapter", "build", "environment"}
                else "FAILED",
                "exit_code": exit_code,
                "failure_stage": failure_stage,
                "stage": stage,
                "reason": str(error),
                "result": "precision/precision.json",
                "log": relative_log,
            },
            "performance": None,
            "updated_at": completed_at,
        }
    )
    workspace_path.write_text(
        json.dumps(workspace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def argument_metadata(name: str, value, torch) -> dict:
    if isinstance(value, torch.Tensor):
        return {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)}
    return {"name": name, "value": value, "type": type(value).__name__}


def is_environment_error(error: BaseException, log_path: Path) -> bool:
    values = [str(error)]
    if isinstance(error, subprocess.CalledProcessError):
        values.append(str(error.output or ""))
    if log_path.is_file():
        values.append(log_path.read_text(encoding="utf-8", errors="replace"))
    text = "\n".join(values).lower()
    return any(token in text for token in ENVIRONMENT_TOKENS)


def payload_bytes(value, torch) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(payload_bytes(item, torch) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(payload_bytes(item, torch) for item in value)
    return 0


def save_reference_cache(cache_path: Path, payload: dict, torch) -> bool:
    """Best-effort atomic cache publication; cache I/O must not fail precision."""
    required = payload_bytes(payload, torch)
    free = shutil.disk_usage(cache_path.parent).free
    reserve = 512 * 1024 * 1024
    if free < required + reserve:
        print(
            f"REFERENCE_CACHE_SKIPPED=insufficient_space required={required} free={free}",
            flush=True,
        )
        return False
    temporary = cache_path.with_suffix(".pt.tmp")
    try:
        try:
            torch.save(payload, temporary)
            temporary.replace(cache_path)
            return True
        except (OSError, RuntimeError) as error:
            # The expected tensor is already available in memory.  A cache is
            # only an acceleration for later runs, never a correctness gate.
            print(
                "REFERENCE_CACHE_SKIPPED=write_failed "
                f"error={type(error).__name__}:{error}",
                flush=True,
            )
            return False
    finally:
        temporary.unlink(missing_ok=True)


def outputs(value, torch):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for member in value for t in outputs(member, torch)]
    raise ValueError(f"未适配的输出类型 {type(value).__name__}")


def input_metadata(name, value, torch):
    if isinstance(value, (tuple, list)):
        return {
            "name": name,
            "items": [input_metadata(str(i), v, torch) for i, v in enumerate(value)],
        }
    return argument_metadata(name, value, torch)


def build(project, meta, log):
    dest = project / "precision/_C.abi3.so"
    dest.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        source = Path(folder) / "direct_launch"
        materialize(project, source, meta)
        if meta["function"] == "lact_ttt_chunk" and meta["provider"] == "aoa":
            header = ROOT / LACT_HEADER
            if file_hash(header) != LACT_SHA:
                raise ValueError("LactTttChunk header changed")
            shutil.copyfile(
                header,
                source / "csrc/ops/lact_ttt_chunk/op_kernel/include" / header.name,
            )
        # Same build step as the template's wheel builder, skipping pip and global registration.
        subprocess.run(
            [sys.executable, "setup.py", "cmake_build"],
            cwd=source,
            check=True,
            env=dict(os.environ, NPU_ARCH=meta["runtime"]["arch"]),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        shutil.copy2(source / "cann_bench/_C.abi3.so", dest)


def bind_dispatcher(op, names):
    """Map Golden positional inputs to registered names, including keyword-only attrs."""
    schema = getattr(getattr(op, "default", None), "_schema", None)
    if schema is None:
        return op
    args = schema.arguments
    registered = [a.name for a in args]
    if set(names) == set(registered) and len(names) == len(registered):
        if names != registered or any(a.kwarg_only for a in args):
            return lambda *values: op(**dict(zip(names, values, strict=True)))
    return op


def load_operator(project, meta, torch):
    """Use the exact same extension and calling convention for both measurements."""
    folder = project / "precision"
    if meta["provider"] == "jiaqian":
        torch.ops.load_library(str(folder / "_C.abi3.so"))
        op = getattr(torch.ops.cann_bench, meta["function"])
        tree = ast.parse((DATA / meta["reference"] / "golden.py").read_bytes())
        func = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == meta["function"]
        )
        return bind_dispatcher(
            op, [a.arg for a in func.args.args + func.args.kwonlyargs]
        )
    # Some AOA operators (e.g. LSTM) convert arguments before invoking a
    # differently named dispatcher op. Keep that wrapper read-only and bind
    # its relative _C import to this candidate, never a global installation.
    if verify_aoa(ROOT, meta["function"]) != meta["bundle_sha256"]:
        raise ValueError("AOA source changed since the experiment started")
    source = wrapper(ROOT / meta["source"])
    if meta["function"] == "linear_cross_entropy":
        source = Path(shutil.copy2(source, folder / "__init__.py"))
    name = "_ascendc_" + digest(meta)
    spec = importlib.util.spec_from_file_location(
        name, source, submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        entry = getattr(module, meta["function"])
        if meta["function"] == "flash_attention_score_grad_enhance":

            def invoke(*values):
                # signature.bind(...).apply_defaults() includes the final **kwargs mapping.
                *args, extra = values
                return entry(**dict(zip(meta["arguments"], args, strict=True)), **extra)

            return invoke
        return lambda *args: entry(**dict(zip(meta["arguments"], args, strict=True)))
    except BaseException:
        sys.modules.pop(name, None)
        raise


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class OutputMismatch(AssertionError):
    """A completed comparison failed, but the runtime is still healthy."""


class LoadedOperator:
    """One registered extension per process, never shared between source versions."""

    identity = None
    entry = None
    library = None

    def resolve(self, project, meta, torch, log, *, compile_first):
        key = digest(
            [
                project.name,
                source_fingerprint(project),
                {k: v for k, v in meta.items() if k not in ("case", "case_id")},
            ]
        )
        dest = project / "precision/_C.abi3.so"
        if self.identity is None:
            if compile_first:
                build(project, meta, log)
            self.library = dest
            self.checksum = file_hash(dest)
            self.entry = load_operator(project, meta, torch)
            self.identity = key
            print(f"OPERATOR_LOAD pid={os.getpid()} key={key}", file=log)
        elif key != self.identity:
            raise RuntimeError("new operator version requires a fresh process")
        else:
            if file_hash(self.library) != self.checksum:
                raise RuntimeError("loaded library changed")
            if compile_first and dest != self.library:
                dest.unlink(missing_ok=True)
                shutil.copy2(self.library, dest)
            if file_hash(dest) != self.checksum:
                raise RuntimeError("measurement binary differs from loaded library")
            print(f"OPERATOR_REUSE pid={os.getpid()} key={key}", file=log)
        return self.entry


loaded = None


def operator_for(project, meta, torch, log, *, compile_first):
    if loaded is not None:
        return loaded.resolve(project, meta, torch, log, compile_first=compile_first)
    if compile_first:
        build(project, meta, log)
    return load_operator(project, meta, torch)


def prepare_cache(engine, case, folder):
    """Use only cache entries that the pinned official evaluator can validate."""
    if importlib.util.find_spec("safetensors") is None:
        return False
    from kernel_eval.data.tensor_cache import (
        TensorCache,
        TensorCacheError,
        TensorCacheUnsupportedError,
        identity_for,
    )

    try:
        identity = identity_for(engine, case)
        target = folder / TensorCache.key(identity)
        hit = target.is_dir()
        if not hit:
            folder.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(folder).free < 12 * 1024**3:
                return False
            try:
                engine.build_tensor_cache(case)
            except TensorCacheError as exc:
                # Only skip unsupported *new* fixtures. Corrupt existing entries,
                # source drift and cache integrity errors must remain fatal.
                if not str(exc).startswith(
                    (
                        "Unsupported cache value type:",
                        "Cache v1 requires contiguous dense CPU tensors",
                        "Cache v1 requires one dtype per input",
                        "Cache v1 does not support aliased input storages",
                    )
                ):
                    raise
                raise TensorCacheUnsupportedError(str(exc)) from exc
        os.utime(target)
        used = 0
        for entry in sorted(
            (
                x
                for x in folder.iterdir()
                if re.fullmatch("[0-9a-f]{64}", x.name)
                and x.is_dir()
                and not x.is_symlink()
            ),
            key=lambda x: x.stat().st_mtime_ns,
            reverse=True,
        ):
            used += sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            if used > 4 * 1024**3 and entry != target:
                shutil.rmtree(entry)
        engine.config.tensor_cache_mode = "prefer"
        return hit
    except TensorCacheUnsupportedError as exc:
        print(f"Official cache unavailable for this case: {exc}")
        return False


def official_case(meta, custom, inputs, torch):
    """Delegate case preparation, both references, execution and verdict to CANNBench."""
    if str(BENCH / "src") not in sys.path:
        sys.path.insert(0, str(BENCH / "src"))
    from kernel_eval.config import Config
    from kernel_eval.data.tensor_cache import case_seed
    from kernel_eval.eval.evaluator import Evaluator

    if (
        meta["precision_protocol"] != PRECISION
        or meta["seed"] != PRECISION["eval_seed"]
    ):
        raise ValueError("precision contract mismatch")
    rel = "/".join(Path(meta["reference"]).parts[-2:])
    card = meta["runtime"].get("identity", {}).get("physical_npu", 0)
    folder = BASE / "official-tensors" / str(card)
    cfg = Config(
        tasks_root=str(DATA / "official-tasks/data"),
        device_type="npu",
        device_id=0,
        enable_profiler=False,
        eval_seed=meta["seed"],
        tensor_cache_dir=str(folder),
        tensor_cache_tasks=[rel],
    )
    engine = Evaluator(cfg)
    # The standalone public export flattens operator fields in proto.yaml.
    import yaml

    try:
        if (
            cfg.checker_name != PRECISION["checker"]
            or engine.bench_config.golden_precision != PRECISION["golden"]
        ):
            raise RuntimeError("unexpected CANNBench precision defaults")
        (case,) = (
            x
            for x in engine.case_loader.scan_all()
            if x.rel_path == rel
            and x.case_num == meta["case_id"]
            and x.operator == meta["operator"]
        )
        loader = engine.operator_loader
        proto = yaml.safe_load((loader.bench_root / rel / "proto.yaml").read_text())
        if "operator" not in proto:
            loader._cache[rel] = loader._parse_operator(proto, rel, Path(rel).name)
        if loader.get_operator(rel).name != case.operator:
            raise ValueError("operator metadata mismatch")
        seed = case_seed(case, cfg.eval_seed)
        import numpy

        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)
        if meta["operator"] == "LSTM":
            # TensorCache v1 cannot represent Tensor[] arguments.
            engine.config.tensor_cache_mode = "off"
            hit = False
        else:
            hit = prepare_cache(engine, case, folder)
        if engine.config.tensor_cache_mode == "off":
            # A failed optional build may have consumed RNG state.
            random.seed(seed)
            numpy.random.seed(seed)
            torch.manual_seed(seed)
        signature = inspect.signature(engine.golden_loader.get_golden_function(rel))
        captured = {}

        def bind(params):
            args = signature.bind(**params)
            args.apply_defaults()
            return tuple(args.arguments.values())

        def call(**params):
            result = custom(*bind(params))
            tensors = outputs(result, torch)
            captured["shape"] = [list(x.shape) for x in tensors]
            captured["dtype"] = [str(x.dtype) for x in tensors]
            return result

        run_ai = engine.op_runner.run_ai_op

        def capture(func, params, *args, **kwargs):
            values = bind(params)
            if not save_reference_cache(inputs, values, torch):
                raise OSError("cannot retain official inputs for profiling")
            captured["inputs"] = [
                input_metadata(k, v, torch)
                for k, v in zip(signature.parameters, values, strict=True)
            ]
            return run_ai(func, params, *args, **kwargs)

        engine.op_runner.run_ai_op = capture
        result = engine.evaluate_case(case, ai_op_func=call)
        check = result.accuracy_result
        if not result.success or check is None or not check.is_passed():
            reason = f"{result.failure_type}: {result.error_msg}"
            error = (OutputMismatch if check is not None else RuntimeError)(reason)
            error.failure_type = result.failure_type
            raise error
        if not inputs.is_file() or not captured.get("shape"):
            raise RuntimeError("missing official case inputs or outputs")
        stats = check.get_metadata()
        return dict(
            precision_protocol=PRECISION,
            checker_passed=True,
            case_seed=seed,
            reference_cache_hit=hit,
            official_case=case.get_case_id_str(),
            input_metadata=captured["inputs"],
            output_shape=captured["shape"][0]
            if len(captured["shape"]) == 1
            else captured["shape"],
            output_dtype=captured["dtype"][0]
            if len(captured["dtype"]) == 1
            else captured["dtype"],
            checker_metrics={
                key: float(stats[key])
                for key in ("mere", "mare", "max_diff", "threshold")
                if isinstance(stats.get(key), (int, float))
                and math.isfinite(stats[key])
            },
        )
    finally:
        engine.perf_evaluator.shutdown()


def validate(name, project):
    folder = project / "precision"
    folder.mkdir(exist_ok=True)
    log_path = folder / "precision_run.log"
    fingerprint = source_fingerprint(project)
    meta = read(project / "cannbench.json")
    workspace = read(project / "workspace.json")
    workspace.update(
        status="BUILDING",
        source_fingerprint=fingerprint,
        performance=None,
        precision=None,
    )
    write(project / "workspace.json", workspace)
    (folder / "precision.json").unlink(missing_ok=True)
    (folder / "command_pass.json").unlink(missing_ok=True)
    (project / "performance/latency.json").unlink(missing_ok=True)
    stage = "environment"
    try:
        with (
            log_path.open("w", buffering=1) as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            import torch
            import torch_npu  # noqa: F401

            torch.npu.set_device(0)
            if torch.npu.get_device_name(0).replace(" ", "") != meta["runtime"]["soc"]:
                raise RuntimeError("设备与当前工作版本不匹配")
            stage = "adapter"
            if name != meta["operator"]:
                raise ValueError("算子与工作版本不匹配")
            reference = DATA / meta["reference"] / "golden.py"
            inputs = folder / "inputs.pt"
            inputs.unlink(missing_ok=True)
            parent_version = (
                read(project / "workspace.json")["parent_version"]
                if (project / "panel.json").is_file()
                else 0
            )
            base = project.parent / f"{name}_{parent_version}"
            if base != project and digest(read(base / "cannbench.json")) != digest(
                meta
            ):
                raise ValueError("子版本与基线的测试契约不一致")
            stage = "build"
            custom = operator_for(project, meta, torch, log, compile_first=True)
            stage = "precision"
            from .timing import prepare_utils

            prepare_utils(meta["runtime"], log)
            details = official_case(meta, custom, inputs, torch)
            if source_fingerprint(project) != fingerprint:
                raise RuntimeError("验证期间源码发生变化")
            write_result(
                project,
                {
                    "operator": name,
                    "status": "PASS",
                    "exit_code": 0,
                    "reference": str(reference),
                    "case_id": meta["case_id"],
                    "measurement_id": digest(meta),
                    "artifacts": artifact_stats(project),
                    **details,
                    "source_fingerprint": fingerprint,
                    "completed_at": datetime.now(UTC).isoformat(),
                },
            )
        print(f"precision=PASS case={meta['case_id']} checker={PRECISION['checker']}")
    except Exception as error:
        with log_path.open("a") as log:
            traceback.print_exc(file=log)
        message = log_path.read_text(errors="replace").lower()
        failure = stage
        if (
            isinstance(error, (OSError, ImportError))
            or is_environment_error(error, log_path)
            or any(
                token in message
                for token in ("no module named", "command not found", "out of memory")
            )
        ):
            failure = "environment"
        write_failure(project, name, error, failure, stage, log_path)
        raise
