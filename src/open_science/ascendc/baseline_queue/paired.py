"""Collect the pinned five V0 cases on Qwen's dedicated 910B2C pair."""

import base64
import fcntl
import gzip
import json
import os
import shlex
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from open_science.ascendc import contract as c
from open_science.ascendc import panel
from open_science.ascendc.device import QWEN_ROOT, Device
from open_science.ascendc.evaluator import verify
from open_science.core.checkpoint import once
from open_science.core.files import now, read, save, sha

CARDS = {2: 4, 3: 5}
REMOTE = """
import contextlib,fcntl,json,sys,shutil
from open_science.ascendc import contract as c
from open_science.ascendc.npu import hardware,stage,worker
q=json.load(sys.stdin)
name=q['operator']
logical=q['logical_device']
card=q['physical']
worker.check(c.device_version()==q['worker'],'worker changed')
worker.check((logical,card) in ((2,4),(3,5)) and hardware.device_identity(logical)['physical_npu']==card,'unexpected NPU')
stage.LOCK.parent.mkdir(parents=True,exist_ok=True)
with stage.LOCK.open('a+') as shared, (stage.LOCK.parent / f'baseline.{card}.lock').open('a+') as own, contextlib.redirect_stdout(sys.stderr):
 fcntl.flock(own,fcntl.LOCK_EX)
 fcntl.flock(shared,fcntl.LOCK_SH)
 stage.LOCK=stage.LOCK.with_name(f'device_validation.npu{card}.lock')
 spec,hw=worker.probe(dict(q,case=q['cases'][0],baseline=True))
 worker.check(hw['identity']['physical_npu']==card and hw['identity']['logical_device']==logical,'binding changed')
 root=c.BASE/'openrsi'/q['run']
 c.write(root/'hardware/device_0.json',hw)
 with stage.Session() as session:
  for case in q['cases']:
   worker.check(shutil.disk_usage(c.ROOT).free>12*1024**3,'insufficient disk')
   meta=c.spec(c.entry(name),case,spec['runtime'],q['provider'])
   folder=root/f'case_{case}'
   req=dict(q,case=case,version=0,baseline=True,measurement_id=c.digest(meta),base=q['fingerprint'])
   report=worker.validate(req,folder,meta,session=session)
   if report.get('failure'):
    raise RuntimeError((name,case,report['failure'],str(report.get('detail'))[-450:]))
   project=folder/(name+'_0')
   worker.check(c.precision_valid(project,q['fingerprint']),'precision evidence changed')
   worker.check(c.evidence_hash(project)==report['latency']['evidence_sha256'],'CSV changed')
   report.pop('path',None)
   c.write(folder/'v0-receipt.json',report)
   print('CASE='+json.dumps(dict(meta_json=json.dumps(meta),receipt=report),allow_nan=False),file=sys.__stdout__,flush=True)
   (project/'precision/inputs.pt').unlink(missing_ok=True)
"""


def unpack(data):
    # As in worker.probe, preserve NaN/Infinity in official value_range
    # inside a string. All measurements still require strict JSON.
    if "meta_json" in data:
        return dict(meta=json.loads(data["meta_json"]), receipt=data["receipt"])
    return data


def validate(row, case, logical, data):
    data = unpack(data)
    meta = data["meta"]
    runtime = meta["runtime"]
    identity = runtime["identity"]
    if (identity["physical_npu"], identity["logical_device"]) != (
        CARDS[logical],
        logical,
    ) or c.digest(
        c.spec(c.entry(row["operator"]), case, runtime, row["provider"])
    ) != c.digest(meta):
        raise ValueError("incorrect V0 identity")
    return verify(
        data["receipt"],
        dict(
            operator=row["operator"],
            case=case,
            soc=runtime["soc"],
            measurement_id=c.digest(meta),
            fingerprint=row["source_fingerprint"],
        ),
    )


def collect(root, device, name, logical):
    row = panel.resolve(name)
    cases = [t["case"] for t in panel.targets(row)]
    directory = root / "results" / name
    with tempfile.TemporaryDirectory() as tmp:
        starter = Path(tmp) / "v0"
        panel.restore(row, starter)
        changes = {
            "op_kernel/" + f: base64.b64encode(
                (starter / "op_kernel" / f).read_bytes()
            ).decode()
            for f in row["files"]
        }
    missing = []
    for case in cases:
        path = directory / f"{case}.json"
        if path.exists():
            validate(row, case, logical, read(path))
        else:
            missing.append(case)
    if not missing:
        return
    q = dict(
        operator=name,
        worker=c.device_version(),
        logical_device=logical,
        physical=CARDS[logical],
        provider=row["provider"],
        cases=missing,
        fingerprint=row["source_fingerprint"],
        seed_changes=changes,
        run=c.digest([root.name, name, logical, panel.V0])[:32],
    )
    cmd = device.activation() + "exec python -Bu -c " + shlex.quote(REMOTE)
    with subprocess.Popen(
        device.prefix + [shlex.join(["bash", "-lc", cmd])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        proc.stdin.write(json.dumps(q))
        proc.stdin.close()
        for line in proc.stdout:
            if not line.startswith("CASE="):
                continue
            data = json.loads(line[5:])
            case = missing.pop(0)
            us = validate(row, case, logical, data)
            once(directory / f"{case}.json", data)
            print(now(), name, case, "NPU", CARDS[logical], us, "us", flush=True)
        if proc.wait() or missing:
            raise RuntimeError(f"{name}: incomplete cases {missing}")


def main():
    root = Path(os.environ["QWEN_BASELINE"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    device = Device(os.environ["ASCEND_HOST"], os.environ["ASCEND_REMOTE_ROOT"])
    if device.checkout != QWEN_ROOT or os.environ.get("OPENRSI_V0_SHA256"):
        raise ValueError("need original V0 and dedicated remote")
    rows = panel.registry()
    if len(rows) != 60:
        raise ValueError("expected 60 operators")
    owners = {name: 2 + i % 2 for i, name in enumerate(rows)}
    lock = (root / "collect.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    once(
        root / "manifest.json",
        dict(
            host=device.host,
            checkout=device.checkout,
            worker=c.device_version(),
            source=panel.V0,
            logical=owners,
        ),
    )

    def lane(logical):
        failures = []
        for name, card in owners.items():
            if card != logical:
                continue
            for i in range(2):
                save(
                    root / f"card-{logical}.json",
                    dict(operator=name, started=now(), attempt=i + 1),
                )
                try:
                    collect(root, device, name, logical)
                    break
                except Exception as e:
                    print(now(), name, "ERROR", str(e)[-500:], flush=True)
                    if i == 0:
                        time.sleep(5)
            else:
                failures.append(name)
        save(root / f"card-{logical}.json", dict(finished=now(), failures=failures))
        return failures

    with ThreadPoolExecutor(max_workers=2) as pool:
        failures = sum(pool.map(lane, CARDS), [])
    if failures:
        raise RuntimeError(f"blocked: {failures}")
    result = {}
    for name, row in rows.items():
        cases = []
        for target in panel.targets(row):
            case = target["case"]
            data = read(root / "results" / name / f"{case}.json")
            validate(row, case, owners[name], data)
            cases.append(unpack(data))
        if (
            len(cases) != 5
            or len({c.digest(item["meta"]["runtime"]) for item in cases}) != 1
        ):
            raise ValueError(name)
        result[name] = dict(row, cases=cases)
    raw = gzip.compress(json.dumps(result, ensure_ascii=False).encode(), mtime=0)
    digest = sha(raw)
    dst = c.ROOT / "runs/ascendc" / ("v0-" + digest + ".json.gz")
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
        f.write(raw)
    os.replace(f.name, dst)
    once(root / "published.json", dict(sha256=digest, cases=300, operators=60))
    print(now(), "published", digest, flush=True)


if __name__ == "__main__":
    main()
