"""Baseline-only queue for the deployed OpenRSI worker. One process per physical device."""

import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dispatch import assign, bind, claim, key

from open_science.ascendc import contract as c
from open_science.ascendc.npu import stage, worker
from open_science.core.files import now

root = Path(__file__).resolve().parent
card = int(sys.argv[1])
queue = c.read(root / "queue.json")
assert queue["worker"] == c.device_version() and queue["timing"] == c.TIMING
assert (
    hashlib.sha256((c.BENCH / "tasks/metadata/910b2.json").read_bytes()).hexdigest()
    == queue["metadata_sha256"]
)
devices = queue["devices"]
assert queue["precision_protocol"] == c.PRECISION
bind(devices, card)


def assigned():
    owners = c.read(root / "assignments.json")
    return [
        assign(t, owners, devices)
        for t in queue["tasks"]
        if owners.get(t["operator"]) == card
    ]


def dest(t):
    return root / "results" / (key(t) + ".json")


def stamp(**kw):
    c.write(root / f"status-{card}.json", dict(updated=now(), pid=os.getpid(), **kw))


def one(name, session):
    stage.LOCK = stage.LOCK.with_name(f"device_validation.npu{card}.lock")
    tasks = [t for t in assigned() if t["operator"] == name and not dest(t).exists()]
    if not tasks:
        return
    first = tasks[0]
    spec, hw = worker.probe(dict(first, baseline=True))
    assert (
        hw["identity"]["physical_npu"] == card
        and hw["identity"]["logical_device"] == first["logical"]
    )
    c.write(root / "hardware" / f"{name}.json", hw)
    c.write(root / "runtime" / f"{name}.json", spec["runtime"])
    for t in tasks:
        start = time.time()
        k = key(t)
        print(now(), card, "start", k, flush=True)
        stamp(state="running", case=k)
        meta = c.spec(c.entry(name), t["case"], spec["runtime"], t["provider"])
        assert meta["source"] == t["source"] and meta["revision"] == t["revision"]
        folder = (
            c.BASE
            / "openrsi"
            / c.digest([root.name, name, card])[:32]
            / f"case_{t['case']}"
        )
        project = folder / (name + "_0")
        c.prepare(project, meta)
        fp = c.fingerprint(project)
        req = dict(
            t,
            version=0,
            base=fp,
            fingerprint=fp,
            measurement_id=c.digest(meta),
            baseline=True,
        )
        if shutil.disk_usage(root).free < 12 * 1024**3:
            raise RuntimeError("insufficient free disk")
        report = worker.validate(req, folder, meta, session=session)
        if not report.get("failure"):
            assert c.precision_valid(project, fp)
            lat = report["latency"]
            assert (
                lat["source_fingerprint"] == fp
                and lat["measurement_id"] == req["measurement_id"]
            )
            assert report["precision"]["status"] == "PASS" and report[
                "command_pass"
            ] == dict(exit_code=0, source_fingerprint=fp)
            assert c.valid_samples(lat["step_kernel_us"], lat["elapsed_us"])
            assert c.evidence_hash(Path(report["path"])) == lat["evidence_sha256"]
        c.write(
            dest(t),
            dict(
                worker=queue["worker"],
                task=t,
                receipt=report,
                fingerprint=fp,
                measurement_id=req["measurement_id"],
                finished=now(),
                seconds=time.time() - start,
                reused=False,
            ),
        )
        print(
            now(),
            k,
            report.get("failure") or report["latency"]["elapsed_us"],
            flush=True,
        )
        # The full-suite archive keeps the input metadata, seed, raw CSVs and receipts.
        # Only evict this newly generated scratch tensor after its final stage.
        (project / "precision/inputs.pt").unlink(missing_ok=True)


def supervise():
    stage.LOCK.parent.mkdir(parents=True, exist_ok=True)
    with (
        stage.LOCK.open("a+") as shared,
        (root / f"card-{card}.lock").open("a+") as own,
    ):
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(shared, fcntl.LOCK_SH)
        attempted = set()
        while (name := claim(root, queue, card, attempted)) is not None:
            attempted.add(name)
            jobs = assigned()
            for attempt in range(2):
                if all(dest(t).exists() for t in jobs if t["operator"] == name):
                    break
                stamp(state="probe", operator=name)
                ret = subprocess.run(
                    [sys.executable, "-B", __file__, str(card), name],
                    pass_fds=(shared.fileno(), own.fileno()),
                ).returncode
                if ret == 0:
                    break
                print(now(), name, "worker exit", ret, flush=True)
                time.sleep(5)
        missing = [key(t) for t in assigned() if not dest(t).exists()]
        stamp(state="incomplete" if missing else "finished", missing=missing)


if len(sys.argv) == 3:
    with stage.Session() as session:
        one(sys.argv[2], session)
else:
    supervise()
