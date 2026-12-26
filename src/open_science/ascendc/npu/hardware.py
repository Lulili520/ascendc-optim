#!/usr/bin/env python3
"""Probe current Ascend hardware and write a performance hardware config."""

from __future__ import annotations

import configparser
import ctypes
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .. import contract

SOURCE = Path(__file__).with_name("hardware_probe.cpp")


def run(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"命令失败({completed.returncode})：{' '.join(command)}\n{detail}"
        )
    return completed.stdout


def resolve_cann() -> Path:
    value = os.environ.get("ASCEND_HOME_PATH")
    if not value:
        raise RuntimeError("ASCEND_HOME_PATH 未设置，请先 source activate_evokernel.sh")
    root = Path(value).resolve()
    if not root.is_dir():
        raise RuntimeError(f"ASCEND_HOME_PATH 不存在：{root}")
    return root


def bind_device(logical):
    """A frozen multi-case baseline can narrow, never extend, the activated pool."""
    pool = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if type(logical) is not int or logical < 0 or str(logical) not in pool:
        raise ValueError("requested device outside the activated device pool")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(logical)


def bind_operator(operator):
    """Pick one host logical device per operator before loading Torch or CANN."""
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is None:
        return
    pool = visible.split(",")
    if len(set(pool)) != len(pool) or any(
        not re.fullmatch(r"0|[1-9][0-9]*", value) for value in pool
    ):
        raise ValueError("invalid ASCEND_RT_VISIBLE_DEVICES")
    index = int(hashlib.sha256(operator.encode()).hexdigest(), 16) % len(pool)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = pool[index]


def host_logical_device(device):
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is None:
        return device
    actual = ctypes.c_int32(-1)
    status = ctypes.CDLL("libascendcl.so").aclrtGetLogicDevIdByUserDevId(
        device, ctypes.byref(actual)
    )
    if status or str(actual.value) != visible:
        raise RuntimeError("CANN device mapping differs from the evaluation slot")
    return actual.value


def device_identity(logical_device: int) -> dict:
    output = run(["npu-smi", "info", "-m"])
    pattern = re.compile(
        r"^\s*(?P<physical>\d+)\s+(?P<chip>\d+)\s+"
        r"(?P<logical>-|\d+)\s+(?P<name>Ascend\s+\S+|\S+)\s*$"
    )
    for line in output.splitlines():
        match = pattern.match(line)
        if match and match.group("logical") == str(logical_device):
            return {
                "logical_device": logical_device,
                "physical_npu": int(match.group("physical")),
                "chip_id": int(match.group("chip")),
                "chip_name": match.group("name"),
            }
    raise RuntimeError(f"npu-smi 映射中找不到逻辑 device {logical_device}")


def platform_values(cann: Path) -> dict:
    target = cann / f"{platform.machine()}-linux"
    include = target / "asc/include"
    public_include = target / "include"
    library = target / "lib64"
    if not include.is_dir() or not library.is_dir():
        raise RuntimeError("当前 CANN 缺少 PlatformAscendC host headers 或 libraries")
    with tempfile.TemporaryDirectory(prefix="ascend-hardware-probe-") as temp:
        executable = Path(temp) / "hardware_probe"
        run(
            [
                "g++",
                "-std=c++17",
                str(SOURCE),
                f"-I{include}",
                f"-I{public_include}",
                f"-L{library}",
                "-ltiling_api",
                "-lplatform",
                "-lunified_dlog",
                f"-Wl,-rpath,{library}",
                "-o",
                str(executable),
            ]
        )
        return json.loads(run([str(executable)]))


def platform_config(cann: Path, chip_name: str, values: dict) -> dict:
    soc = chip_name.replace(" ", "")
    # CANN on ARM also exposes a symlink arm64-linux -> aarch64-linux.
    candidates = sorted(
        {
            path.resolve()
            for path in cann.glob(f"*-linux/data/platform_config/{soc}.ini")
        }
    )
    if len(candidates) != 1:
        raise RuntimeError(f"无法唯一定位当前 SoC 配置 {soc}.ini：{candidates}")
    parser = configparser.ConfigParser(strict=False)
    parser.read(candidates[0], encoding="utf-8")
    try:
        aic = parser.getint("SoCInfo", "ai_core_cnt")
        aiv = parser.getint("SoCInfo", "vector_core_cnt")
        frequency = parser.getint("AICoreSpec", "cube_freq")
        ddr_rate = parser.getint("AICoreMemoryRates", "ddr_rate")
    except (configparser.Error, ValueError) as error:
        raise RuntimeError(
            f"当前 SoC 配置缺少核数、频率或 ddr_rate：{error}"
        ) from error
    if aic != values.get("aic_core_count") or aiv != values.get("aiv_core_count"):
        raise RuntimeError("PlatformAscendC 核数与当前 SoC 配置不一致")
    if ddr_rate != values.get("hbm_bytes_per_cycle_per_core"):
        raise RuntimeError("PlatformAscendC HBM Byte/cycle 与当前 SoC 配置不一致")
    return {
        "soc": soc,
        "aic_core_count": aic,
        "aiv_core_count": aiv,
        "cube_frequency_mhz": frequency,
        "hbm_bytes_per_cycle_per_core": ddr_rate,
    }


def probe(device: int, *, soc: str | None = None) -> dict:
    identity = device_identity(host_logical_device(device))
    if soc:
        # npu-smi may only report the chip family; torch_npu gives the subtype.
        identity["chip_name"] = soc
    cann = resolve_cann()
    values = platform_values(cann)
    config = platform_config(cann, identity["chip_name"], values)
    peak_per_core = (
        config["hbm_bytes_per_cycle_per_core"] * config["cube_frequency_mhz"] / 1000.0
    )
    return {
        "identity": {
            **identity,
            "soc": config["soc"],
            "soc_version_enum": values.get("soc_version_enum"),
        },
        "compute": {
            "aic_core_count": config["aic_core_count"],
            "aiv_core_count": config["aiv_core_count"],
            "cube_frequency_mhz": config["cube_frequency_mhz"],
            "vector_frequency_mhz": None,
        },
        "memory_capacity": {
            "ub_bytes_per_core": values.get("ub_bytes_per_core"),
            "l1_bytes_per_core": values.get("l1_bytes_per_core"),
            "l0a_bytes_per_core": values.get("l0a_bytes_per_core"),
            "l0b_bytes_per_core": values.get("l0b_bytes_per_core"),
            "l0c_bytes_per_core": values.get("l0c_bytes_per_core"),
            "l2_bytes": values.get("l2_bytes"),
            # PlatformAscendC returns 0 when HBM capacity is unavailable on
            # this platform. Preserve unknown as null instead of a false size.
            "hbm_bytes": values.get("hbm_bytes") or None,
        },
        "memory_bandwidth": {
            "hbm_bytes_per_cycle_per_core": values.get("hbm_bytes_per_cycle_per_core"),
            "l2_bytes_per_cycle_per_core": values.get("l2_bytes_per_cycle_per_core"),
            "gm_peak_bandwidth_gbps_per_core": peak_per_core,
        },
        "derived": {
            "gm_peak_bandwidth_gbps_per_core": peak_per_core,
            "gm_peak_formula": "hbm_bytes_per_cycle_per_core * cube_frequency_mhz / 1000",
        },
        "sources": {
            "identity": "npu-smi info -m",
            "topology_capacity_and_rates": "CANN PlatformAscendC",
            "rated_frequency": "CANN platform_config",
            "gm_peak_bandwidth": "derived from CANN values",
        },
        "collected_at": datetime.now(UTC).isoformat(),
    }


def detect(baseline):
    import torch
    import torch_npu

    if not torch.npu.is_available():
        raise RuntimeError("没有可用的昇腾 NPU")
    if (
        not hasattr(torch_npu, "profiler")
        or not (contract.UTILS / "setup.py").is_file()
    ):
        raise RuntimeError(
            "需要 torch_npu.profiler 和 v2.1.1 的 src/cann_bench_utils，请检查运行包"
        )
    if "ASCEND_RT_VISIBLE_DEVICES" in os.environ and torch.npu.device_count() != 1:
        raise RuntimeError("expected exactly one visible evaluation device")
    soc = torch.npu.get_device_name(0).replace(" ", "")
    arch = next(
        (
            arch
            for prefix, arch in (
                ("Ascend910B", "ascend910b"),
                ("Ascend910_93", "ascend910_93"),
                ("Ascend950", "ascend950"),
            )
            if soc.startswith(prefix)
        ),
        None,
    )
    if not arch:
        raise RuntimeError(f"Direct Launch 无法确定 {soc} 对应的编译目标")
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    sdk = home / (platform.machine() + "-linux")
    compiler = sdk / "ccec_compiler/bin/bisheng"
    if not compiler.is_file():
        raise RuntimeError(f"找不到编译器 {compiler}")
    include_roots = (sdk / "asc/include", sdk / "asc/impl")
    if not baseline and arch == "ascend950":
        raise RuntimeError("当前知识库缺少 dav-3510，950 仅可使用 --baseline 实测")
    if not baseline and not all(p.is_dir() for p in include_roots):
        raise RuntimeError(f"SDK 头文件不完整，请检查 {sdk}/asc")
    return {
        "soc": soc,
        "arch": arch,
        "device": 0,
        "cann": str(home),
        "timing": contract.TIMING,
        "utils_sha256": contract.tree_hash(contract.UTILS),
        "python": sys.implementation.cache_tag,
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "host": platform.node(),
        "compiler_mtime": compiler.stat().st_mtime_ns,
    }


def sdk_root():
    return (
        Path(os.environ["ASCEND_HOME_PATH"]).resolve()
        / (platform.machine() + "-linux")
        / "asc"
    )
