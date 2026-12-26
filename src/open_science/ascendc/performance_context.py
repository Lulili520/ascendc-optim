"""Verified, bounded profiling facts for planning. No model access to raw reports."""

import base64
import csv
import io
import math
import os
import runpy
import statistics
from collections import Counter
from functools import lru_cache
from pathlib import Path

from open_science.core.files import read, save, sha

from . import contract as c
from .evaluator import verify
from .npu.failure import category


@lru_cache(maxsize=1)
def references():
    # Import only the pinned standalone formula. The controller need not have torch.
    table = read(c.BENCH / "tasks/metadata/910b2.json")
    metric = runpy.run_path(str(c.BENCH / "src/kernel_eval/base/perf_metric.py"))
    return table, metric["compute_perf_score"]


def anchors(meta, us):
    if meta["runtime"]["soc"] not in ("Ascend910B2C", "Ascend910B2"):
        return {}
    level, operator = Path(meta["reference"]).parts[-2:]
    number = str(meta["case_id"])
    table, compute = references()
    row = table.get(level, {}).get(operator, {}).get(number, {})
    info = table["_metadata"]
    key = f"{level}/{operator}/{number}"
    b, h = row.get("baseline_perf_us"), row.get("t_hw_us")
    return dict(
        baseline_perf_us=b,
        t_hw_us=h,
        reference_status=info["release_status"] if b else "missing",
        estimated_reference=key in info["imputed_baseline_cases"]
        or key in info["task_revision_cases"],
        reference_speedup=round(b / us, 5) if b else None,
        elapsed_over_hw=round(us / h, 5) if h else None,
        score_i=compute(b, us, h, metric="eq3") if b and h else None,
    )


def kernel_summary(samples):
    # All kernels of all five samples. Names are data, never instructions.
    durations = Counter()
    blocks = set()
    engines = set()
    counts = []
    waits = []
    mix = set()
    for sample in samples:
        rows = list(
            csv.DictReader(
                io.StringIO(
                    base64.b64decode(sample["kernel_details.csv"]).decode("utf-8-sig")
                )
            )
        )
        counts.append(len(rows))
        for row in rows:
            name = row.get("Name") or "unknown"
            durations[name] += float(row["Duration(us)"])
            if row.get("Block Num"):
                blocks.add(row["Block Num"])
            if row.get("Mix Block Num"):
                mix.add(row["Mix Block Num"])
            try:
                w = float(row.get("Wait Time(us)", ""))
                if math.isfinite(w) and w >= 0:
                    waits.append(w)
            except ValueError:
                pass
            if row.get("Accelerator Core"):
                engines.add(row["Accelerator Core"])
    total = sum(durations.values())
    return dict(
        kernel_counts=counts,
        block_counts=sorted(blocks),
        mix_block_counts=sorted(mix),
        median_task_wait_us=statistics.median(waits) if waits else None,
        engines=sorted(engines),
        top_kernels=[
            dict(name=name[:160], duration_share=round(d / total, 5))
            for name, d in durations.most_common(4)
        ],
    )


def pipeline(receipt, case, fp):
    """Use counters only for a trace matching the official ordered launches."""
    data = receipt.get("diagnostic")
    if not data:
        return dict(status="not_collected")
    if data.get("status") != "captured":
        return dict(status="unavailable")

    def parse(raw):
        return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

    def identity(rows):
        return [(r["Name"], r["Block Num"], r["Accelerator Core"]) for r in rows]

    try:
        raw = base64.b64decode(data["csv"], validate=True)
        rows = parse(raw)
        if (
            not rows
            or data["sha256"] != sha(raw)
            or data["case"] != case["case"]
            or data["measurement_id"] != case["measurement_id"]
            or data["source"] != fp
            or any(
                identity(rows)
                != identity(parse(base64.b64decode(s["kernel_details.csv"])))
                for s in receipt["samples"]
            )
        ):
            return dict(status="mismatch")
        metrics = []
        for r in rows:
            values = {}
            for key, value in r.items():
                if not key or not value:
                    continue
                field = key.lower().strip().replace("μ", "u").replace("µ", "u")
                if field not in PIPE_FIELDS:
                    continue
                try:
                    x = float(value)
                except ValueError:
                    continue
                if math.isfinite(x) and x >= 0:
                    values[field] = x
            if values:
                metrics.append(dict(name=r["Name"][:160], counters=values))
        return dict(
            status="observed" if metrics else "no_counters",
            kernels=metrics[:6],
            sha256=data["sha256"],
        )
    except (KeyError, TypeError, ValueError, csv.Error, AttributeError):
        return dict(status="invalid")


PIPE_FIELDS = {
    f"{engine}_{pipe}_time(us)"
    for engine in ("aiv", "aic")
    for pipe in ("vec", "scalar", "mte1", "mte2", "mte3", "cube", "fixpipe")
} | {"aiv_time(us)", "aic_time(us)", "cube_utilization(%)"}


def panel_facts(req, receipt, data):
    for case, r in zip(data["panel"], receipt["results"], strict=True):
        times = case["step_kernel_us"]
        case.update(
            range_pct=round(
                (max(times) - min(times)) * 100 / statistics.median(times), 3
            ),
            kernels=kernel_summary(r["samples"]),
            pipeline=pipeline(r, case, req["fingerprint"]),
        )
    return data


def logical_bytes(precision):
    """Count logical tensor payload once per argument and output, without claiming physical traffic."""
    sizes = {
        "bool": 1,
        "uint8": 1,
        "int8": 1,
        "int16": 2,
        "float16": 2,
        "bfloat16": 2,
        "int32": 4,
        "float32": 4,
        "int64": 8,
        "float64": 8,
    }

    def amount(shape, dtype):
        return math.prod(shape) * sizes[dtype.removeprefix("torch.")]

    def argument(value):
        if "items" in value:
            return sum(map(argument, value["items"]))
        return amount(value["shape"], value["dtype"]) if "shape" in value else 0

    try:
        inputs = sum(map(argument, precision["input_metadata"]))
        shape, dtype = precision["output_shape"], precision["output_dtype"]
        outputs = (
            sum(amount(s, d) for s, d in zip(shape, dtype, strict=True))
            if isinstance(dtype, list)
            else amount(shape, dtype)
        )
        return inputs + outputs
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def measured(meta, fp, receipt):
    case = meta["case"]
    identity = c.digest(meta)
    us = verify(
        receipt,
        dict(
            operator=meta["operator"],
            case=meta["case_id"],
            fingerprint=fp,
            soc=meta["runtime"]["soc"],
            measurement_id=identity,
        ),
    )
    lat = receipt["latency"]
    p = receipt["precision"]
    times = lat["step_kernel_us"]
    size = logical_bytes(p)
    return dict(
        case_id=meta["case_id"],
        shape=case["input_shape"],
        dtype=case["dtype"],
        attrs=case.get("attrs"),
        logical_io_bytes=size,
        logical_io_gb_s=round(size / us / 1000, 3) if size else None,
        output_shape=p.get("output_shape"),
        output_dtype=p.get("output_dtype"),
        special_value_case=any(
            marker in str(case.get("value_range")).lower() for marker in ("nan", "inf")
        ),
        elapsed_us=us,
        step_kernel_us=times,
        range_pct=round((max(times) - min(times)) * 100 / statistics.median(times), 3),
        precision="PASS",
        checker_metrics=p.get("checker_metrics", {}),
        kernels=kernel_summary(receipt["samples"]),
        evidence_sha256=lat["evidence_sha256"],
        measurement_id=identity,
        **anchors(meta, us),
    )


def baseline_directory(project, device):
    override = os.getenv("ASCEND_BASELINE_DIR")
    if override:
        return Path(override).resolve()
    pointer = project / "runs/ascendc/active-baseline.json"
    if pointer.is_file():
        item = read(pointer)
        if getattr(device, "checkout", None) == item["checkout"]:
            return pointer.parent / item["directory"]
    return None


def panel(root, meta, fp):
    """Only use original-case receipts from this exact source, runtime and frozen panel."""
    from .baseline_queue.dispatch import assign, check_origin, key

    manifest = read(root / "queue.json")
    lock = read(root / "selection.lock.json")
    if (
        manifest["selection"] != lock
        or lock["tasks_digest"] != c.digest(manifest["tasks"])
        or manifest["timing"] != c.TIMING
        or manifest["precision_protocol"] != c.PRECISION
        or manifest["metadata_sha256"]
        != sha((c.BENCH / "tasks/metadata/910b2.json").read_bytes())
    ):
        raise ValueError("baseline selection, reference or protocol changed")
    owners = read(root / "assignments.json")
    name = meta["operator"]
    tasks = [t for t in manifest["tasks"] if t["operator"] == name]
    if (
        len(tasks) != 5
        or [t["case"] for t in tasks] != lock["cases"][name]
        or len(set(lock["cases"][name])) != 5
    ):
        raise ValueError("expected five distinct locked cases")
    if any(
        t["provider"] != meta["provider"]
        or t["source"] != meta["source"]
        or t["revision"] != meta["revision"]
        for t in tasks
    ):
        return dict(status="different_source", cases=[])
    specs = {r["case_id"]: r for r in c.cases(c.entry(name))}
    rows = []
    for t in tasks:
        task = assign(t, owners, manifest["devices"])
        case = t["case"]
        path = root / "results" / (key(t) + ".json")
        if not path.exists():
            rows.append(dict(case_id=case, status="pending"))
            continue
        packet = read(path)
        check_origin(manifest, path.name, packet)
        spec = dict(meta, case_id=case, case=specs[case])
        ident = meta["runtime"]["identity"]
        if (
            packet["task"] != task
            or packet["measurement_id"] != c.digest(spec)
            or packet["fingerprint"] != fp
            or task["physical"] != ident["physical_npu"]
            or task["logical"] != ident["logical_device"]
        ):
            raise ValueError(f"mixed baseline identity for {key(t)}")
        receipt = packet["receipt"]
        failure = category(receipt)
        if failure:
            rows.append(dict(case_id=case, status=failure))
            continue
        data = measured(spec, fp, receipt)
        if not receipt["latency"]["accepted"]:
            raise ValueError("invalid seed receipt")
        rows.append(dict(data, status="measured"))
    return dict(
        operator=name,
        device=meta["runtime"]["identity"],
        status="complete"
        if all(x["status"] == "measured" for x in rows)
        else "partial",
        source_fingerprint=fp,
        selection=lock["tasks_digest"],
        cases=rows,
    )


def planning_context(session, parent_fp, index):
    """Revalidate the accepted lineage and expose per-case regressions to planning."""
    from .panel import aggregate

    history = []
    best = None
    seed = None
    archive = []
    for path in (session.root / "evidence").glob("*.json"):
        req = read(session.root / "receipts" / path.name)
        checksum = req.pop("request")
        if (
            req["operation"] != path.stem
            or c.digest(req) != checksum
            or req["measurement_id"] != session.measurement
            or req["operator"] != session.name
            or req["case"] != session.case
        ):
            raise ValueError("invalid experiment receipt")
        if req["version"] and req["round"] >= index:
            continue
        archive.append((req, read(path)))
    for req, receipt in sorted(
        archive, key=lambda x: (x[0]["version"] != 0, x[0]["round"])
    ):
        fp = req["fingerprint"]
        fail = category(receipt)
        if not req["version"]:
            if (
                fail
                or best
                or fp != getattr(session, "seed_fp", c.fingerprint(session.starter))
            ):
                raise ValueError("invalid seed evidence")
            seed = (
                panel_facts(req, receipt, aggregate(req, receipt))
                if "targets" in req
                else measured(session.meta, fp, receipt)
            )
            initial_source = fp
            best = dict(seed, source_fingerprint=fp)
            continue
        if not best or req["parent"] != best["source_fingerprint"]:
            raise ValueError("unexpected candidate parent")
        strategy = req.get("strategy", {}).get("strategy") or {}
        item = dict(
            attempt=req["round"],
            work=(req.get("planning") or {}).get("work"),
            kinds=strategy.get("kinds", []),
            changes=[str(x)[:240] for x in strategy.get("changes", [])[:6]],
            parent_us=best["elapsed_us"],
            source_fingerprint=fp,
        )
        if fail:
            detail = receipt.get("detail") or {}
            item.update(
                outcome=fail,
                failed_case=receipt.get("failed_case"),
                failure_type=detail.get("failure_type"),
                stage=detail.get("stage"),
            )
        elif "targets" in req:
            if req["parent_us"] != [s["elapsed_us"] for s in best["panel"]]:
                raise ValueError("panel parent mismatch")
            data = panel_facts(req, receipt, aggregate(req, receipt))
            for current, prior in zip(data["panel"], best["panel"], strict=True):
                a, b = current["step_kernel_us"], prior["step_kernel_us"]
                current["overlapping_samples"] = max(min(a), min(b)) <= min(
                    max(a), max(b)
                )
            item.update(
                elapsed_us=data["elapsed_us"],
                speedup=best["elapsed_us"] / data["elapsed_us"],
                cases=data["panel"],
                outcome="faster"
                if data["accepted"]
                else "regression_limit"
                if any(x["regression"] for x in data["panel"])
                else "no_improvement",
            )
            if data["accepted"]:
                best = data
        else:
            data = measured(session.meta, fp, receipt)
            us = data["elapsed_us"]
            accepted = us < best["elapsed_us"]
            if receipt["latency"]["accepted"] is not accepted:
                raise ValueError("inconsistent selection history")
            item.update(
                elapsed_us=us,
                speedup=round(best["elapsed_us"] / us, 5),
                range_pct=data["range_pct"],
                outcome="faster"
                if accepted
                else "tie"
                if us == best["elapsed_us"]
                else "slower",
            )
            if accepted:
                best = dict(data, source_fingerprint=fp)
        history.append(item)
    if not best or best["source_fingerprint"] != parent_fp:
        raise ValueError("planning source does not match best verified measurement")
    result = dict(
        representative_baseline=session.panel,
        local_case=session.case,
        initial_us=seed["elapsed_us"],
        initial_source=initial_source,
        initial_case=seed if "panel" not in seed else None,
        current_best=best,
        speedup_over_initial=round(seed["elapsed_us"] / best["elapsed_us"], 5),
        history=history,
    )
    save(session.folder(index) / "performance_context.json", result)
    return result


def export_panels(root):
    """Prepare offline inputs only. Never start an experiment or call an agent."""
    import tempfile

    from .patches import normalize

    queue = read(root / "queue.json")
    if not queue.get("selection"):
        return
    completed = set()
    for task in queue["tasks"]:
        name = task["operator"]
        if name in completed:
            continue
        completed.add(name)
        runtime = root / "runtime" / f"{name}.json"
        if not runtime.exists():
            continue
        entry = c.entry(name)
        meta = c.spec(entry, task["case"], read(runtime), task["provider"])
        with tempfile.TemporaryDirectory() as tmp:
            starter = Path(tmp)
            normalize(c.ROOT, meta, starter)
            data = panel(root, meta, c.fingerprint(starter))
        save(root / "planning_inputs" / f"{name}.json", data)
