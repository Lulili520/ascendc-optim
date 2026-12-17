"""Build and validate one public Direct Launch case, without installing wheels."""
from __future__ import annotations

import contextlib
import inspect
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import validate_precision as precision
from cannbench_local import BENCH, DATA, artifact_stats, digest, materialize, read, write


def arguments(meta, golden_module):
    """Use the website's YAML + Golden with the bundled CANNBench generator."""
    import numpy
    import torch
    sys.path.insert(0, str(BENCH / "src"))
    from kernel_eval.data.data_generator import DataGenerator
    from kernel_eval.utils.param_builder import ParamBuilder

    raw = meta["case"]
    seed = meta["seed"]
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    shapes, types = raw["input_shape"], raw["dtype"]
    if shapes and not isinstance(shapes[0], list) and shapes[0] is not None:
        shapes = [shapes]
    attrs = raw.get("attrs") or {}
    tensors = DataGenerator(seed).generate_input_tensors_from_case(
        shapes, [types] if isinstance(types, str) else types, raw.get("value_range") or [], seed=seed)
    golden = getattr(golden_module, meta["function"])
    signature = inspect.signature(golden)
    if hasattr(golden_module, "get_input"):
        values = dict(zip(meta["names"], tensors, strict=True))
        values.update(attrs)
        values.setdefault("skip2_exist", True)
        tensors = golden_module.get_input(**values)
        names = [k for k, p in signature.parameters.items() if "Tensor" in str(p.annotation)]
        params = dict(zip(names, tensors, strict=True))
        params.update({k: v for k, v in attrs.items() if k in signature.parameters and k not in params})
    else:
        case = SimpleNamespace(input_shapes=shapes, attrs=attrs)
        params = ParamBuilder().build_call_params(golden, case, tensors)
    bound = signature.bind(**params)
    bound.apply_defaults()
    if bound.kwargs:
        raise ValueError(f"Direct Launch 需要单独适配关键字参数 {list(bound.kwargs)}")
    return bound.args


def outputs(value, torch):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for member in value for t in outputs(member, torch)]
    raise ValueError(f"未适配的输出类型 {type(value).__name__}")


def compare(actual, expected, torch):
    values, refs = outputs(actual, torch), outputs(expected, torch)
    if not values or len(values) != len(refs):
        raise AssertionError("输出数量不匹配")
    maximum = total = 0.0
    count = 0
    for index, (a, b) in enumerate(zip(values, refs)):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise AssertionError(f"输出 {index} 规格不匹配 {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
        for x, y in zip(a.flatten().split(1 << 22), b.flatten().split(1 << 22)):
            if not x.numel():
                continue
            if not x.is_floating_point() and not torch.equal(x, y):
                raise AssertionError(f"整数输出 {index} 不一致")
            x, y = x.float(), y.float()
            # Equal infinities are valid for Exp. NaNs and mismatched infinities fail.
            torch.testing.assert_close(x, y, atol=precision.ATOL, rtol=precision.RTOL, equal_nan=False)
            error = torch.where(x == y, 0.0, (x - y).abs())
            maximum = max(maximum, error.max().item())
            total += error.double().sum().item()
            count += x.numel()
    return maximum, total / max(count, 1)


def input_metadata(name, value, torch):
    if isinstance(value, (tuple, list)):
        return {"name": name, "items": [input_metadata(str(i), v, torch) for i, v in enumerate(value)]}
    return precision.argument_metadata(name, value, torch)


def build(project, meta, log):
    dest = project / "precision/_C.abi3.so"
    dest.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        source = Path(folder) / "direct_launch"
        materialize(project, source, meta)
        # Same build step as the template's wheel builder, skipping pip and global registration.
        subprocess.run([sys.executable, "setup.py", "cmake_build"], cwd=source, check=True,
                       env=dict(os.environ, NPU_ARCH=meta["runtime"]["arch"]),
                       stdout=log, stderr=subprocess.STDOUT)
        shutil.copy2(source / "cann_bench/_C.abi3.so", dest)


def validate(name, project):
    folder = project / "precision"
    folder.mkdir(exist_ok=True)
    log_path = folder / "precision_run.log"
    fingerprint = precision.source_fingerprint(project)
    meta = read(project / "cannbench.json")
    workspace = read(project / "workspace.json")
    workspace.update(status="BUILDING", source_fingerprint=fingerprint, performance=None, precision=None)
    write(project / "workspace.json", workspace)
    (folder / "precision.json").unlink(missing_ok=True)
    (folder / "command_pass.json").unlink(missing_ok=True)
    (project / "performance/latency.json").unlink(missing_ok=True)
    stage = "environment"
    try:
        with log_path.open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            import torch
            import torch_npu  # noqa: F401
            torch.npu.set_device(0)
            if torch.npu.get_device_name(0).replace(" ", "") != meta["runtime"]["soc"]:
                raise RuntimeError("设备与当前工作版本不匹配")
            stage = "adapter"
            if name != meta["operator"]:
                raise ValueError("算子与工作版本不匹配")
            reference = DATA / meta["reference"] / "golden.py"
            module = precision.load_python_file(reference)
            golden = getattr(module, meta["function"])
            inputs = folder / "inputs.pt"
            inputs.unlink(missing_ok=True)
            base = project.parent / f"{name}_0"
            if base != project:
                if read(base / "cannbench.json") != meta:
                    raise ValueError("子版本与基线的测试契约不一致")
                try:
                    inputs.hardlink_to(base / "precision/inputs.pt")
                except OSError:
                    shutil.copy2(base / "precision/inputs.pt", inputs)
                args = torch.load(inputs, map_location="cpu", weights_only=True)
            else:
                args = arguments(meta, module)
                if not precision.save_reference_cache(inputs, args, torch):
                    raise OSError("无法保存本地计时输入，请检查磁盘空间及权限")
            stage = "build"
            build(project, meta, log)
            torch.ops.load_library(str(folder / "_C.abi3.so"))
            custom = getattr(torch.ops.cann_bench, meta["function"])
            stage = "precision"
            with torch.inference_mode():
                print("CUSTOM_START")
                actual = custom(*precision.to_npu(args, torch))
                torch.npu.synchronize()
                actual = precision.to_cpu(actual, torch)
                print("CUSTOM_DONE")
                expected = golden(*args)
                maximum, mean = compare(actual, expected, torch)
            if precision.source_fingerprint(project) != fingerprint:
                raise RuntimeError("验证期间源码发生变化")
            result = outputs(actual, torch)
            shapes = [list(t.shape) for t in result]
            types = [str(t.dtype) for t in result]
            names = inspect.signature(golden).parameters
            precision.write_result(project, {
                "operator": name, "status": "PASS", "exit_code": 0, "reference": str(reference),
                "case_id": meta["case_id"], "measurement_id": digest(meta),
                "artifacts": artifact_stats(project),
                "atol": precision.ATOL, "rtol": precision.RTOL,
                "max_abs": maximum, "mean_abs": mean, "source_fingerprint": fingerprint,
                "output_shape": shapes[0] if len(shapes) == 1 else shapes,
                "output_dtype": types[0] if len(types) == 1 else types,
                "input_metadata": [input_metadata(k, v, torch) for k, v in zip(names, args)],
                "completed_at": datetime.now(timezone.utc).isoformat()})
        print(f"precision=PASS case={meta['case_id']} max_abs={maximum}")
    except Exception as error:
        with log_path.open("a") as log:
            traceback.print_exc(file=log)
        message = log_path.read_text(errors="replace").lower()
        failure = stage
        if (isinstance(error, (OSError, ImportError)) or precision.is_environment_error(error, log_path)
                or any(token in message for token in ("no module named", "command not found", "out of memory"))):
            failure = "environment"
        precision.write_failure(project, name, error, failure, stage, log_path)
        raise
