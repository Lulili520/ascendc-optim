"""Serialize commands and keep one isolated runtime per operator version."""

import contextlib
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import traceback
from pathlib import Path

from ..contract import ROOT, fingerprint, precision_valid, write

LOCK = ROOT / "kernel_workspace/device_validation.lock"


def precision_ok(project):
    return precision_valid(project, fingerprint(project)) if project.exists() else False


class Session(contextlib.AbstractContextManager):
    """Keep NPU state in one subprocess. Each CLI command still has its own exit code."""

    process = None
    channel = None

    def connect(self):
        if self.process is None:
            self.channel, remote = socket.socketpair(type=socket.SOCK_SEQPACKET)
            with remote:
                self.process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        __spec__.name,
                        "--serve",
                        str(remote.fileno()),
                    ],
                    pass_fds=(remote.fileno(),),
                    cwd=ROOT,
                    stdout=sys.stderr,
                )
        return self.channel.fileno()

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            self.process.wait()
            self.process = None

    def __exit__(self, *exc):
        self.close()


def run(stage, project, attempt, session=None):
    if stage not in {"precision", "performance", "diagnostic"}:
        raise ValueError("unknown stage")
    logs = project.parent / "optimization_runs"
    logs.mkdir(exist_ok=True)
    log = logs / f"{project.name}.{stage}.attempt{attempt}.log"
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+") as lock, log.open("w") as output:
        fcntl.flock(lock, fcntl.LOCK_EX)
        passed = project / "precision/command_pass.json"
        if stage == "precision":
            passed.unlink(missing_ok=True)
        # The child inherits the lock if the SSH worker disconnects mid-command.
        args = [sys.executable, "-B", "-m", __spec__.name, stage, str(project)]
        fds = (lock.fileno(),)
        if session is not None:
            fds += (session.connect(),)
            args.extend(map(str, fds))
        code = subprocess.run(
            args,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            pass_fds=fds,
            check=False,
        ).returncode
        if code not in (0, 3) and session is not None:
            session.close()
        if stage == "precision" and code == 0:
            if not re.search(
                r"^precision=PASS\b", log.read_text(errors="replace"), re.M
            ):
                return 1
            write(passed, dict(exit_code=0, source_fingerprint=fingerprint(project)))
        return code


def execute(phase, path):
    operator = path.name.rsplit("_", 1)[0]
    if phase == "precision":
        from .precision import validate

        validate(operator, path)
    elif phase == "diagnostic":
        from .timing import diagnose

        diagnose(path)
    elif phase == "performance":
        from .timing import collect

        collect(operator, path)
    else:
        raise ValueError(phase)


def serve(channel):
    from . import precision

    os.environ["ASCEND_LAUNCH_MODE"] = "ACL"
    precision.loaded = precision.LoadedOperator()
    while True:
        data, fds, _, _ = socket.recv_fds(channel, 65536, 2)
        if not data:
            return
        log_fd, lock_fd = fds
        # Hold the received device lock even if the SSH controller disappears.
        with os.fdopen(lock_fd, "a"), os.fdopen(log_fd, "w", buffering=1) as output:
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                try:
                    phase, directory = json.loads(data)
                    execute(phase, Path(directory))
                    status = b"ok"
                except precision.OutputMismatch:
                    traceback.print_exc()
                    status = b"mismatch"
                except Exception:
                    traceback.print_exc()
                    status = b"error"
        channel.sendall(status)
        if status == b"error":
            return


if __name__ == "__main__":
    phase, directory, *extra = sys.argv[1:]
    if phase == "--serve":
        with socket.socket(fileno=int(directory)) as channel:
            serve(channel)
    elif extra:
        lock, endpoint = map(int, extra)
        with socket.socket(fileno=endpoint) as channel:
            request = json.dumps([phase, directory]).encode()
            socket.send_fds(channel, [request], [sys.stdout.fileno(), lock])
            sys.exit({b"ok": 0, b"mismatch": 3}.get(channel.recv(32), 1))
    else:
        execute(phase, Path(directory))
