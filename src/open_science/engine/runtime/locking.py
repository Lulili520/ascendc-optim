"""OS-owned advisory lock, automatically released even on process termination."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class RunLockBusyError(ValueError):
    """Another operation already owns the run's advisory lock."""


@contextmanager
def run_lock(root: Path) -> Iterator[None]:
    with (root / ".run.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RunLockBusyError(
                "this run is already open by another operation"
            ) from exc
        try:
            yield
        finally:
            handle.seek(0)
            if sys.platform == "win32":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
