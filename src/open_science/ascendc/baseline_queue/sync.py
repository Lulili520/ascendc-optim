"""Sync complete device evidence and the corresponding score tables to the controller."""

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from dispatch import assign, check_origin

from open_science.ascendc.evaluator import verify
from open_science.ascendc.performance_context import export_panels
from open_science.core.files import read

q = Path(__file__).resolve().parent
manifest = read(q / "queue.json")
tasks = {f"{t['operator']}-{t['case']:02d}.json": t for t in manifest["tasks"]}
known = set()
while True:
    args = ["ssh", "-oBatchMode=yes"]
    if os.environ.get("ASCEND_SSH_CONFIG"):
        args += ["-F", os.environ["ASCEND_SSH_CONFIG"]]
    args += [
        os.environ.get("ASCEND_HOST", "asc4"),
        f"cd {shlex.quote('/data/lu/ascendc-optim/' + q.name)} && tar --exclude='*.tmp' -czf - progress.json cases.csv operators.csv inputs.json status-*.json hardware results assignments.json $(test ! -d runtime || echo runtime)",
    ]
    data = subprocess.check_output(args, timeout=100)
    packet = {}
    pending = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as ar:
        for item in ar:
            p = Path(item.name)
            if item.isdir():
                continue
            if not item.isfile() or p.is_absolute() or ".." in p.parts:
                raise ValueError(p)
            if p in known:
                continue
            content = ar.extractfile(item).read()
            if p.parent.name == "results":
                r = json.loads(content)
                check_origin(manifest, p.name, r)
                pending[p.name] = r["task"]
                a = r["receipt"]
                if not a.get("failure"):
                    verify(
                        a,
                        dict(
                            r["task"],
                            soc="Ascend910B2C",
                            fingerprint=r["fingerprint"],
                            measurement_id=r["measurement_id"],
                        ),
                    )
            packet[p] = content
    owners = json.loads(packet[Path("assignments.json")])
    for name, task in pending.items():
        assert task["operator"] in owners
        assert task == assign(tasks[name], owners, manifest["devices"])
    for p, content in packet.items():
        path = q / p
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".new")
        tmp.write_bytes(content)
        tmp.replace(path)
        if p.parent.name == "results":
            known.add(p)
    export_panels(q)
    print(read(q / "progress.json")["counts"], flush=True)
    if "--once" in sys.argv or (
        len(known) == len(tasks)
        and not read(q / "progress.json")["counts"].get("queued")
    ):
        break
    if read(q / "progress.json")["state"] in {"stopped", "incomplete"}:
        break
    time.sleep(75)
