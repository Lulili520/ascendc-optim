"""Run only in a fresh, already unprivileged interpreter, before starting a CLI."""

import ctypes
import os
import platform
import pwd
import sys
from pathlib import Path


def restrict(root):
    if (
        platform.machine() != "x86_64"
        or os.getuid() == 0
        or os.getuid() != pwd.getpwnam("openrsi-agent").pw_uid
        or os.getgroups()
        or root.stat().st_uid != 0
        or root.stat().st_mode & 0o022
    ):
        raise PermissionError(
            "expected a locked Linux worker and controller-owned staging tree"
        )

    libc = ctypes.CDLL(None, use_errno=True)

    def checked(value):
        if value < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return value

    # Linux x86-64 Landlock ABI, using all available filesystem rights through v3.
    abi = checked(libc.syscall(444, 0, 0, 1))
    rights = (1 << (12 + min(abi, 3))) - 1
    mask = ctypes.c_uint64(rights)
    rules = checked(libc.syscall(444, ctypes.byref(mask), 8, 0))

    class Rule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("rights", ctypes.c_uint64), ("parent", ctypes.c_int32)]

    def allow(path, access):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            checked(libc.syscall(445, rules, 1, ctypes.byref(Rule(access, fd)), 0))
        finally:
            os.close(fd)

    # System tools and stage inputs are read-only. DAC further limits writes to
    # the assigned output paths, workspace scratch and ephemeral Codex home.
    for path in ["/usr", "/opt/openrsi-agent/bin"]:
        allow(path, 1 | 4 | 8)
    for path in (
        "/etc/ld.so.cache",
        "/etc/passwd",
        "/etc/group",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/resolv.conf",
        "/dev/urandom",
        "/dev/random",
    ):
        if Path(path).exists():
            allow(path, 4)
    allow("/dev/null", 2 | 4)
    allow(root, rights & ~(1 | 64 | 512 | 1024 | 2048))
    checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    checked(libc.syscall(446, rules, 0))
    os.close(rules)


if __name__ == "__main__":
    try:
        restrict(Path(sys.argv[1]))
    except OSError as exc:
        raise SystemExit(f"worker_linux.py failed to enforce Landlock: {exc}") from exc
    if sys.argv[2] in ("check", "claude-check"):
        try:
            Path("/etc/hostname").read_bytes()
        except PermissionError:
            pass
        else:
            raise SystemExit("Landlock did not block a non-allowlisted file")
        import subprocess

        subprocess.run(
            [
                "/usr/bin/bash",
                "-c",
                "cat /etc/hosts >/dev/null && ! cat /etc/hostname >/dev/null 2>&1",
            ],
            check=True,
        )
        if sys.argv[2] == "claude-check":
            os.execv("/opt/openrsi-agent/bin/claude", ["claude", "--version"])
        os.execv("/opt/openrsi-agent/bin/codex", ["codex", "--version"])
    if sys.argv[2] == "claude":
        binary = "/opt/openrsi-agent/bin/claude"
        os.execv(binary, [binary, *sys.argv[3:]])
    if sys.argv[2] not in ("response", "source"):
        raise SystemExit("unexpected stage permissions")
    # Only replace nested Bubblewrap after both UID and Landlock checks succeeded.
    policy = "danger-full-access"
    binary = "/opt/openrsi-agent/bin/codex"
    os.execv(binary, [binary, "exec", "--sandbox", policy, *sys.argv[3:]])
