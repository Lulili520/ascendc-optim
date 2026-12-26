"""Shared operator assignments for a baseline run. The caller holds the card lock."""

import fcntl
import os

from open_science.ascendc import contract as c


def key(task):
    return f"{task['operator']}-{task['case']:02d}"


def assign(task, owners, devices):
    card = owners.get(task["operator"])
    return dict(
        task, physical=card, logical=devices[str(card)] if card is not None else None
    )


def claim(root, manifest, card, attempted):
    """Reclaim unfinished work on this card first. Persist ownership before launch."""
    if str(card) not in manifest["devices"]:
        raise ValueError("unknown device")
    groups = {}
    for t in manifest["tasks"]:
        groups.setdefault(t["operator"], []).append(t)
    with (root / "dispatch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "assignments.json"
        owners = c.read(path)
        for name, tasks in groups.items():
            if (
                owners.get(name) == card
                and name not in attempted
                and any(
                    not (root / "results" / (key(t) + ".json")).exists() for t in tasks
                )
            ):
                return name
        for name, tasks in groups.items():
            if name in owners:
                continue
            if any((root / "results" / (key(t) + ".json")).exists() for t in tasks):
                raise RuntimeError(f"results without device assignment for {name}")
            owners[name] = card
            c.write(path, owners)
            return name
    return None


def bind(devices, card):
    logical = str(devices[str(card)])
    if logical not in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(","):
        raise RuntimeError("assigned device is outside the activated evaluation pool")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = logical


def check_origin(manifest, filename, packet):
    """Only explicitly pinned receipts can come from the predecessor."""
    if packet["worker"] != manifest["worker"]:
        if manifest.get("imported_receipts", {}).get(filename) != c.digest(packet):
            raise ValueError(f"unverified receipt {filename}")
