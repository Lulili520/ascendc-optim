"""Local or SSH transport. Host names come from user SSH config, never model text."""

import fcntl
import json
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .contract import device_version

QWEN_ROOT = "/data/lu/ascendc-optim/device-qwen38-23-v1"


class Device:
    def __init__(self, host, checkout):
        self.host = host
        self.checkout = str(checkout)
        if host and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@+-]*", host):
            raise ValueError("use an SSH config alias")
        config = os.environ.get("ASCEND_SSH_CONFIG")
        flags = ["-F", config] if config else []
        self.prefix = (
            ["ssh", *flags, "-T", "-oBatchMode=yes", "-oConnectTimeout=15", host]
            if host
            else []
        )

    def activation(self):
        pool = (
            "export ASCEND_RT_VISIBLE_DEVICES=2,3; "
            if self.host and self.checkout == QWEN_ROOT
            else ""
        )
        return (
            "set -e; cd "
            + shlex.quote(self.checkout)
            + "; source /data/lu/activate_evokernel.sh >&2; "
            + pool
            + 'export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"; '
        )

    def request(self, request):
        if self.checkout == QWEN_ROOT and request.get("logical_device") not in (2, 3):
            raise ValueError("dedicated Qwen checkout requires logical device 2 or 3")
        command = (
            self.activation() + "exec python -B -m open_science.ascendc.npu.worker"
        )
        argv = ["bash", "-lc", command]
        if self.host:
            argv = self.prefix + [shlex.join(argv)]
        result = subprocess.run(
            argv,
            input=json.dumps(request),
            text=True,
            stdout=subprocess.PIPE,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"device {request['action']} failed (exit {result.returncode})"
            )
        for line in reversed(result.stdout.splitlines()):
            if line.startswith("OPENRSI_RESULT="):
                payload = json.loads(line.partition("=")[2])
                if (
                    request["action"] == "probe"
                    and payload.get("device_version") != device_version()
                ):
                    raise ValueError("主控与设备工具版本不一致，请检查设备运行包")
                return payload
        raise RuntimeError("missing worker receipt")

    def sdk(self, remote, cache):
        if not self.host:
            return Path(remote)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.with_suffix(".lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not cache.exists():
                self._fetch_headers(remote, cache)
            self._check_headers(cache)
        return cache

    @staticmethod
    def _check_headers(cache):
        if not all((cache / name).is_dir() for name in ("include", "impl")):
            raise ValueError("incomplete SDK headers")

    def _fetch_headers(self, remote, cache):
        # Fetch only the SDK headers. Never unpack paths outside cache.
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            cmd = shlex.join(
                [
                    "tar",
                    "--hard-dereference",
                    "-chzf",
                    "-",
                    "-C",
                    remote,
                    "include",
                    "impl",
                ]
            )
            with tempfile.TemporaryFile() as buf:
                subprocess.run(self.prefix + [cmd], stdout=buf, check=True)
                buf.seek(0)
                with tarfile.open(fileobj=buf, mode="r:gz") as archive:
                    for item in archive:
                        p = Path(item.name)
                        if (
                            not p.parts
                            or p.parts[0] not in ("include", "impl")
                            or ".." in p.parts
                            or not (item.isfile() or item.isdir())
                        ):
                            raise ValueError("unexpected SDK entry")
                        archive.extract(item, tmp, filter="data")
            self._check_headers(Path(tmp))
            Path(tmp).rename(cache)
