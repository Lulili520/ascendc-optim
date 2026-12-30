"""Pinned 910B2C source overlays, original measurements and paired decisions."""

import gzip
import json
import math
import os
import re
from functools import lru_cache

from open_science.core.files import sha

from . import contract as c
from .evaluator import require, verify
from .patches import normalize

ORIGINAL = "c6860a1d7646594e656770f911fcaf91bfa747914413006ac7125bd1edce4344"
V0 = os.environ.get("OPENRSI_V0_SHA256", ORIGINAL)
PORTS = c.ROOT / "ports/910b2c"


def load_registry(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("910B2C V0 registry changed")
    return json.loads(gzip.decompress(data))


@lru_cache(maxsize=1)
def registry():
    original = load_registry(PORTS / "v0.json.gz", ORIGINAL)
    if V0 == ORIGINAL:
        return original
    if not re.fullmatch("[a-f0-9]{64}", V0):
        raise ValueError("invalid V0 digest")
    fresh = load_registry(c.ROOT / "runs/ascendc" / f"v0-{V0}.json.gz", V0)
    if set(fresh) != set(original):
        raise ValueError("different operator coverage")
    for i, (name, old) in enumerate(original.items()):
        new = fresh[name]
        if dict(new, cases=old["cases"]) != old:
            raise ValueError("different V0 source")
        for current, prior in zip(new["cases"], old["cases"], strict=True):
            meta = current["meta"]
            identity = meta["runtime"]["identity"]
            if (identity["logical_device"], identity["physical_npu"]) != (
                2 + i % 2,
                4 + i % 2,
            ) or c.digest(dict(meta, runtime=prior["meta"]["runtime"])) != c.digest(
                prior["meta"]
            ):
                raise ValueError("different V0 device or case")
            verify(
                current["receipt"],
                dict(
                    operator=name,
                    case=meta["case_id"],
                    soc=meta["runtime"]["soc"],
                    measurement_id=c.digest(meta),
                    fingerprint=new["source_fingerprint"],
                ),
            )
    return fresh


def resolve(name):
    for x in registry().values():
        if name.lower() in (x["operator"].lower(), x["function"].lower()):
            return x
    raise ValueError(f"unknown V0 operator: {name}")


def restore(row, starter, resume=False):
    record = resolve(row["operator"])
    if any(record[k] != row[k] for k in ("provider", "revision", "source")):
        raise ValueError("V0 source mismatch")
    if not resume:
        normalize(c.ROOT, row, starter)
        for name in record["files"]:
            file = starter / "op_kernel" / name
            src = PORTS / row["operator"] / name
            if (
                not file.is_file()
                or src.resolve() != src
                or file.suffix not in c.SOURCE_SUFFIXES
            ):
                raise ValueError("invalid V0 overlay")
            file.write_bytes(src.read_bytes())
    if c.fingerprint(starter) != record["source_fingerprint"]:
        raise ValueError("V0 fingerprint mismatch")
    entry = c.entry(row["operator"])
    for item in record["cases"]:
        meta = item["meta"]
        if c.digest(
            c.spec(entry, meta["case_id"], meta["runtime"], row["provider"])
        ) != c.digest(meta):
            raise ValueError(
                f"V0 assets changed for {row['operator']} #{meta['case_id']}"
            )
    return record


def targets(record):
    return [
        dict(
            case=m["case_id"],
            measurement_id=c.digest(m),
            soc=m["runtime"]["soc"],
            logical_device=m["runtime"]["identity"]["logical_device"],
            physical_npu=m["runtime"]["identity"]["physical_npu"],
        )
        for m in (item["meta"] for item in record["cases"])
    ]


def decision(parent, current):
    # Exact comparisons on the official two-decimal measurements, including ties.
    require(
        len(parent) == len(current) == 5 and min([*parent, *current]) > 0,
        "invalid panel",
    )
    return c.panel_gate(parent, current, parent) in ("pass", "confirm")


def initial_times(name):
    return [r["receipt"]["latency"]["elapsed_us"] for r in resolve(name)["cases"]]


def confirmed(parent, values, initial, repeat):
    gate = c.panel_gate(parent, values, initial)
    require(
        (repeat is not None) == (gate == "confirm"),
        "missing or unexpected confirmation",
    )
    return gate == "pass" or (
        gate == "confirm"
        and c.panel_gate(parent, repeat, initial) in ("pass", "confirm")
    )


def aggregate(req, receipt):
    specs = req["targets"]
    rows = receipt["results"]
    require(
        len(rows) == len(specs) == len({s["case"] for s in specs}) == 5,
        "incomplete panel",
    )
    require(
        specs == targets(resolve(req["operator"]))
        and req["case"] == specs[0]["case"]
        and req["measurement_id"] == specs[0]["measurement_id"],
        "changed panel",
    )
    if not req["version"] and req.get("inherited"):
        require(c.digest(rows) == req["inherited"], "inherited evidence changed")
    elif not req["version"]:
        record = resolve(req["operator"])
        require(
            req["fingerprint"] == record["source_fingerprint"]
            and c.digest(rows)
            == c.digest([item["receipt"] for item in record["cases"]]),
            "changed V0 evidence",
        )
    values = [
        verify(r, dict(s, operator=req["operator"], fingerprint=req["fingerprint"]))
        for s, r in zip(specs, rows, strict=True)
    ]
    previous = req["parent_us"] if req["version"] else values
    accepted = not req["version"] or decision(previous, values)
    guarded = "initial_us" in req
    repeat = None
    if guarded:
        initial = initial_times(req["operator"])
        require(req["initial_us"] == initial and req["version"] > 0, "changed V0 guard")
        if "confirmation" in receipt:
            second = receipt["confirmation"]
            require(len(second) == 5, "incomplete confirmation")
            repeat = [
                verify(
                    r, dict(s, operator=req["operator"], fingerprint=req["fingerprint"])
                )
                for s, r in zip(specs, second, strict=True)
            ]
            require(
                all(
                    r["latency"].get("completed_at")
                    and r["latency"]["completed_at"]
                    != prior["latency"].get("completed_at")
                    for prior, r in zip(rows, second, strict=True)
                ),
                "reused first timing",
            )
        accepted = confirmed(previous, values, initial, repeat)
    cases = [
        dict(
            s,
            elapsed_us=t,
            parent_us=p,
            speedup=p / t,
            delta_pct=100 * (t - p) / p,
            regression=round(t * 100) * 100 > round(p * 100) * 105,
            step_kernel_us=r["latency"]["step_kernel_us"],
            precision="PASS",
            evidence_sha256=r["latency"]["evidence_sha256"],
        )
        for s, t, p, r in zip(specs, values, previous, rows, strict=True)
    ]
    if guarded:
        for i, case in enumerate(cases):
            case.update(
                initial_us=initial[i], confirmation_us=repeat[i] if repeat else None
            )
            case["regression"] = any(
                round(t * 100) * 100
                > min(round(previous[i] * 100), round(initial[i] * 100)) * 105
                for t in ([values[i], repeat[i]] if repeat else [values[i]])
            )
    checksums = [x["evidence_sha256"] for x in cases]
    if repeat:
        checksums.extend(x["latency"]["evidence_sha256"] for x in second)
    return dict(
        elapsed_us=math.prod(values) ** 0.2,
        accepted=accepted,
        panel=cases,
        evidence_sha256=c.digest(checksums),
        source_fingerprint=req["fingerprint"],
        measurement_id=req["measurement_id"],
        soc=specs[0]["soc"],
        case_id=req["case"],
    )
