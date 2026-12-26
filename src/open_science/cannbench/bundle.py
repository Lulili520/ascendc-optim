"""Prepare 950DT Direct Launch projects from a pinned public Git tree."""

import ast
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from open_science import PROJECT
from open_science.core.files import read, sha

from .providers import REPOS, VERSION, aoa_variant

REPO = "aoa-cannbench-auto"
HARDWARE = "950dt"
BENCHMARK = "official-tasks"
RELEASE = VERSION.removeprefix("v")
# These AOA1.0 archives contain backspaces in a generated header comment,
# which the site's WEB-ZIP-010 text check rejects. AOA supplies clean originals.
AOA_TEXT_ONLY = {"grouped_matmul", "grouped_matmul_swiglu_quant", "lact_ttt_chunk"}


def source_tree(git, tree, op):
    """Read committed files only. No workspace files, credentials or build outputs."""
    raw = git("archive", "--format=tar", tree)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for entry in archive:
            if entry.isdir():
                continue
            path = Path(entry.name)
            if (
                not entry.isfile()
                or path.is_absolute()
                or ".." in path.parts
                or path.suffix
                not in {".txt", ".cpp", ".h", ".sh", ".py", ".cmake", ".json", ".md"}
            ):
                raise ValueError(f"基线包含非预期文件 {entry.name}")
            data = archive.extractfile(entry).read()
            data.decode("utf-8")
            if op == "lact_ttt_chunk" and path.name in {
                "sync_pipe.h",
                "sync_pipe_impl.h",
            }:
                # Two Doxygen commands were saved as form-feed and backspace.
                marker = b"/*!\n * \x0cile " + path.name.encode() + b"\n * \x08rief "
                fixed = b"/*!\n * \\file " + path.name.encode() + b"\n * \\brief "
                data = data.replace(marker, fixed)
            if re.search(rb"[\x00-\x08\x0e-\x1f\x7f]", data):
                raise ValueError(f"文件包含平台禁止的控制字符 {entry.name}")
            if path.suffix == ".sh":
                subprocess.run(["bash", "-n"], input=data, check=True)
            if path.suffix == ".py":
                ast.parse(data)
            files[entry.name] = data
    return files


def pack(operator, project=PROJECT):
    repos = project / REPOS
    pins = read(repos / "lock.json")
    pin = pins[REPO]

    def git(*args, repo=REPO):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repos / repo), *args]
        )

    targets = json.loads(git("show", pin["commit"] + ":manifest.json"))["targets"]
    ops = targets["AOA1.0"]["operators"]
    names = {s.lower(): op for op, r in ops.items() for s in (op, r["operator_name"])}
    op = names.get(operator.lower())
    if not op or not op.isidentifier():
        raise ValueError(f"未找到 950DT 算子 {operator}")
    variant = "AOA" if op in AOA_TEXT_ONLY else aoa_variant(op)
    target = targets[variant]
    row = target["operators"][op]
    if target["entry"]["hardware"] != HARDWARE or row["dir"] != op:
        raise ValueError("上游硬件或算子标识不匹配")
    source = f"{variant}/{op}"
    files = source_tree(git, pin["commit"] + ":" + source, op)
    required = {
        "build.sh",
        "setup.py",
        "CMakeLists.txt",
        "cann_bench/__init__.py",
        f"csrc/ops/{op}/CMakeLists.txt",
    }
    if not required.issubset(files) or b"dav-3510" not in files["CMakeLists.txt"]:
        raise ValueError("缺少 950DT 构建文件或编译目标")
    if op == "grouped_matmul_swiglu_quant":
        # This Direct Launch project registers both kinds of source in one folder.
        for name in ("plugin.cpp", "decode.cpp"):
            if f"csrc/ops/{op}/{name}" not in files:
                raise ValueError(f"缺少算子文件 {name}")
    else:
        for subdir in ("op_kernel", "op_plugin"):
            if not any(name.startswith(f"csrc/ops/{op}/{subdir}/") for name in files):
                raise ValueError(f"缺少算子目录 {subdir}")
    # The AOA snapshot contains csrc/CMakeLists.txt (add_subdirectory(ops))
    # but omits the auto-discovery file at that path.
    registration = "csrc/ops/CMakeLists.txt"
    if (
        registration not in files
        and b"add_subdirectory(ops)" in files["csrc/CMakeLists.txt"]
    ):
        files[registration] = git(
            "show",
            pins["cann-bench"]["commit"]
            + ":examples/direct_launch_example/"
            + registration,
            repo="cann-bench",
        )
    for license_file in ("LICENSE", "Third_Party_Open_Source_Software_Notice"):
        files[license_file] = git(
            "show", pins["cann-bench"]["commit"] + ":" + license_file, repo="cann-bench"
        )
    files["NOTICE.txt"] = (
        f"Source: {pin['url']}\nCommit: {pin['commit']}\nDirectory: {source}\n"
        f"Original 950DT benchmark job: {row['job_id']} (CANNBench {row['source_version']}).\n"
        f"Private compatibility evaluation of the original {variant} implementation.\n"
        f"Direct Launch registration template, CANN license and third party notices from cann-bench {pins['cann-bench']['commit']}.\n"
    ).encode()
    if op == "lact_ttt_chunk":
        files["NOTICE.txt"] += (
            b"Fixed Doxygen comment escapes in sync_pipe.h and sync_pipe_impl.h.\n"
        )
    payload = zip_sources(files)
    return payload, dict(
        operator=op,
        target_hardware=HARDWARE,
        benchmark_slug=BENCHMARK,
        benchmark_version=RELEASE,
        is_private=True,
        implementation_language="ascendc",
        source=pin["url"],
        commit=pin["commit"],
        directory=source,
        upstream_job=row["job_id"],
        sha256=sha(payload),
        bytes=len(payload),
        files=sorted(files),
    )


def zip_sources(files):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    payload = buffer.getvalue()
    if len(payload) > 10 * 1024 * 1024:
        raise ValueError("超出 10 MiB ZIP 限制")
    return payload


# ArgMax requires its own vector translation unit and different CMake options.
FIRST_TEN = (
    ("exp", "swi_glu"),
    ("apply_rotary_pos_emb", "cross_entropy_loss"),
    ("arg_max",),
    ("cummin", "dynamic_quant"),
    ("gather", "gcd", "grid_sampler_3d"),
)


def pack_group(operators, project=PROJECT):
    """Merge operators only when their build files and Python setup agree."""
    if len(operators) == 1:
        return pack(operators[0], project)
    members = []
    shared = {}
    files = {}
    exports = []
    notices = []
    init = "cann_bench/__init__.py"
    for operator in operators:
        payload, meta = pack(operator, project)
        op = meta["operator"]
        with ZipFile(io.BytesIO(payload)) as archive:
            parts = {name: archive.read(name) for name in archive.namelist()}
        notices.append(parts.pop("NOTICE.txt"))
        wrapper = parts.pop(init).decode()
        tree = ast.parse(wrapper)
        function = tree.body.pop()
        if (
            not isinstance(function, ast.FunctionDef)
            or function.name != op
            or function.decorator_list
        ):
            raise ValueError(f"{op} 入口需要独立打包")
        exports.append(ast.get_source_segment(wrapper, function))
        for name in list(parts):
            if name.startswith(f"csrc/ops/{op}/"):
                if name in files:
                    raise ValueError(f"重复的算子 {op}")
                files[name] = parts.pop(name)
        common = {
            name: data.replace(b"\r\n", b"\n").strip() for name, data in parts.items()
        }
        if not members:
            shared = common
            preamble = ast.dump(tree)
            header = "\n".join(wrapper.splitlines()[: function.lineno - 1]).rstrip()
            files.update(parts)
        elif shared != common or preamble != ast.dump(tree):
            raise ValueError(f"{op} 与本组构建配置不一致，请单独提交")
        members.append(
            {k: meta[k] for k in ("operator", "directory", "upstream_job", "sha256")}
        )
    names = [item["operator"] for item in members]
    files[init] = ("\n\n".join([header, *exports]) + "\n").encode()
    files["NOTICE.txt"] = (
        b"Combined Direct Launch exports for private evaluation.\n\n"
        + b"\n".join(notices)
    )
    payload = zip_sources(files)
    return payload, dict(
        operator="+".join(names),
        selected_operators=names,
        members=members,
        target_hardware=HARDWARE,
        benchmark_slug=BENCHMARK,
        benchmark_version=RELEASE,
        is_private=True,
        implementation_language="ascendc",
        source=meta["source"],
        commit=meta["commit"],
        sha256=sha(payload),
        bytes=len(payload),
        files=sorted(files),
    )
