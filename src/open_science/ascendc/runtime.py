"""Verify the embedded snapshot and install only the files used by the NPU."""

import io
import shlex
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

from open_science.cannbench.catalog import inventory
from open_science.cannbench.providers import (
    DATA_DIR,
    REPOS,
    VERSION,
    aoa_files,
    verify_aoa,
)
from open_science.core.files import read, sha
from open_science.knowledge.catalog import Catalog
from open_science.knowledge.memory import checklist

from .contract import DEVICE_SOURCES

DATA = DATA_DIR
DEVICE_DATA = (
    "ascendc/community/jiaqian/",
    "official-tasks/data/",
    "official-tasks/LICENSE",
    "official-tasks/Third_Party_Open_Source_Software_Notice",
    "cann-bench/examples/direct_launch_example/",
    "cann-bench/src/kernel_eval/",
    "cann-bench/src/cann_bench_utils/",
    "cann-bench/tasks/metadata/",
    "cann-bench/tasks/suite_manifest.json",
    "cann-bench/LICENSE",
    "cann-bench/Third_Party_Open_Source_Software_Notice",
    "cann-bench/VERSION",
    "cann-bench/requirements.txt",
)
SKILLS = ("strategy", "implementation", "precision", "performance")


def files(project, *, full=False):
    """Select immutable snapshot entries, never traverse experiments or user files."""
    for name in DEVICE_SOURCES:
        yield name, None
    for line in (project / REPOS / "snapshot.sha256").read_text().splitlines():
        checksum, name = line.split("  ./", 1)
        if full or name in ("operators.json",) or name.startswith(DEVICE_DATA):
            yield (DATA / name).as_posix(), checksum
    for key in read(project / REPOS / "aoa.json"):
        verify_aoa(project, key)
        for path in aoa_files(project, key):
            yield path.relative_to(project).as_posix(), None


def manifest(project, *, full=False):
    result = {}
    for name, expected in files(project, full=full):
        path = project / name
        if (
            path.resolve() != path
            or Path(name).is_absolute()
            or not path.is_relative_to(project)
            or name in result
            or not path.is_file()
        ):
            raise ValueError(f"missing or unsafe runtime file: {name}")
        digest = sha(path.read_bytes())
        if expected is not None and digest != expected:
            raise ValueError(f"snapshot checksum mismatch: {name}")
        result[name] = digest
    return result


def doctor(project):
    entries = manifest(project, full=True)
    pins = read(project / REPOS / "lock.json")
    for name, pin in pins.items():
        repo = project / REPOS / name
        if (
            not (repo / ".git").is_dir()
            or subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip()
            != pin["commit"]
        ):
            raise ValueError(f"missing or wrong revision: {repo}")
    for skill in SKILLS:
        path = project / "skills" / f"kernel-{skill}" / "SKILL.md"
        if not path.is_file():
            raise ValueError(f"missing skill: {skill}")
    for name in (
        "AGENTS.md",
        "prompts/common.md",
        "prompts/planning.md",
        "prompts/implementation.md",
        "prompts/compile_fix.md",
    ):
        if not (project / name).is_file() or not (project / name).read_text().strip():
            raise ValueError(f"missing contract: {name}")
    checklist(project)
    rows = list(inventory(project))
    counts = {
        "operators": len(rows),
        "cases": sum(len(row["cases"]) for row in rows),
        "legacy": sum(row["provider"] == "jiaqian" for row in rows),
    }
    expected = read(project / DATA / "operators.json")["stats"]
    if any(expected[k] != v for k, v in counts.items()) or not all(
        row["source"] for row in rows
    ):
        raise ValueError(f"incomplete snapshot: {counts}")
    return dict(
        project=str(project),
        version=VERSION,
        operators=counts["operators"],
        cases=counts["cases"],
        direct_launch=len(rows),
        defaults=dict(Counter(row["provider"] for row in rows)),
        repositories={name: pin["commit"][:12] for name, pin in pins.items()},
        skills=list(SKILLS),
        knowledge=Catalog(project / "knowledge").validate(project / DATA),
        verified_files=sum(name.startswith("kernel/") for name in entries),
        device_files=sum(1 for _ in files(project)),
    )


def checksums(entries):
    return "".join(f"{v}  {k}\n" for k, v in entries.items()).encode()


def device_archive(project):
    entries = manifest(project)
    buf = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=buf) as archive:
        for name in entries:
            archive.add(project / name, arcname=name, recursive=False)
        content = checksums(entries)
        info = tarfile.TarInfo("device.sha256")
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def shell(device, script, data):
    args = ["bash", "-c", script, "openrsi", device.checkout]
    if device.host:
        args = device.prefix + [shlex.join(args)]
    subprocess.run(args, input=data, check=True)


# Extract into a private staging directory on the same filesystem. Refuse
# replacement even if another process creates the destination during transfer.
INSTALL = """
set -e
umask 077
target=$1
if [[ -e "$target" || -L "$target" ]]; then
    echo "设备目录已存在，保留原目录。请用 check 核验或指定新的 --remote-root" >&2
    exit 1
fi
parent=$(dirname -- "$target")
mkdir -p -- "$parent"
stage=$(mktemp -d "$parent/.openrsi.XXXXXXXX")
trap 'rm -r -- "$stage"' EXIT
tar -xzf - --no-same-owner -C "$stage"
(cd "$stage" && sha256sum --quiet -c device.sha256)
mv -nT -- "$stage" "$target"
test ! -d "$stage"
trap - EXIT
echo "已安装并校验 $target"
"""


def deploy(project, device):
    if not device.host or not Path(device.checkout).is_absolute():
        raise ValueError("deploy 需要 SSH 主机和绝对设备路径")
    shell(device, INSTALL, device_archive(project))


def check(project, device):
    shell(
        device,
        """
set -e
cd -- "$1"
sha256sum --quiet -c -
source /data/lu/activate_evokernel.sh
npu-smi info -m
""",
        checksums(manifest(project)),
    )
