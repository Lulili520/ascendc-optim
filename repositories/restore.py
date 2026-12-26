"""Fetch missing locked checkouts and reconstruct the read-only optimization inputs."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

REPOS = Path(__file__).resolve().parent
ROOT = REPOS.parent


def checkout(name, pin):
    dest = REPOS / name
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=REPOS) as tmp:
            work = Path(tmp) / "checkout"
            subprocess.run(["git", "init", "-q", work], check=True)
            for args in (
                ["remote", "add", "origin", pin["url"]],
                ["fetch", "--depth=1", "origin", pin["commit"]],
                ["checkout", "-q", "--detach", pin["commit"]],
            ):
                subprocess.run(["git", "-C", work, *args], check=True)
            work.rename(dest)
    if dest.is_symlink() or not (dest / ".git").is_dir():
        raise ValueError(f"expected local Git checkout: {dest}")
    head = subprocess.check_output(
        ["git", "-C", dest, "rev-parse", "HEAD"], text=True
    ).strip()
    if head != pin["commit"]:
        raise ValueError(f"{dest} has another revision, preserving it")
    print(name, head[:12])


def build_snapshot(dest, reference):
    """Write only allowlisted files in staging. Never extract an untrusted ZIP tree."""
    index = json.loads((REPOS / "operators.json").read_bytes())
    if hashlib.sha256(reference).hexdigest() != index["archive_sha256"]:
        raise ValueError("reference checksum changed")
    manifest = (REPOS / "snapshot.sha256").read_text()
    with ZipFile(io.BytesIO(reference)) as z:
        for line in manifest.splitlines():
            sha, name = line.split("  ./", 1)
            target = dest / name
            if target.resolve() != target or not target.is_relative_to(dest):
                raise ValueError(f"unsafe path: {name}")
            if name.startswith("official-tasks/data/"):
                data = z.read(name)
            else:
                source = name.replace("official-tasks/", "cann-bench/").replace(
                    "ascendc/community/jiaqian/", "cannbench-operator-solutions/"
                )
                data = (REPOS / source).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"source checksum changed: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    (dest / "SHA256SUMS").write_text(manifest)


def main():
    for name, pin in json.loads((REPOS / "lock.json").read_bytes()).items():
        checkout(name, pin)
    index = json.loads((REPOS / "operators.json").read_bytes())
    dest = ROOT / "kernel/CANNBench" / index["git_tag"]
    if dest.exists():
        print("保留已有题库", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(index["archive"], timeout=90) as response:
        reference = response.read()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "data"
        build_snapshot(stage, reference)
        stage.rename(dest)
    print("已校验并恢复优化所需的公开数据", dest)


if __name__ == "__main__":
    main()
