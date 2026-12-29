"""Attach frozen references and retain a reproducible record of supplied evidence."""

import re
from pathlib import Path

from open_science.core.files import read, save, sha
from open_science.knowledge.catalog import Catalog


def sdk_locations(roots, symbols):
    """Bounded local header lookup. Return locations, never guessed signatures."""
    names = {
        x for x in symbols if x and re.fullmatch(r"[A-Za-z_]\w{0,63}", x, re.ASCII)
    }
    if not names:
        return {}
    pattern = re.compile(
        rb"\b(" + b"|".join(k.encode() for k in sorted(names)) + rb")\b"
    )
    hits = {k: [] for k in sorted(names)}
    remaining = 16 * 1024 * 1024
    for root in roots:
        files = sorted(
            Path(root).rglob("*.h"), key=lambda p: ("interface" not in p.parts, str(p))
        )
        for path in files:
            if path.is_symlink() or not path.is_file():
                continue
            if remaining <= 0 or all(len(x) >= 3 for x in hits.values()):
                return hits
            with path.open("rb") as stream:
                body = stream.read(min(remaining, 512 * 1024))
            remaining -= len(body)
            for m in pattern.finditer(body):
                name = m[1].decode()
                if len(hits[name]) < 3:
                    pos = dict(path=str(path), line=1 + body.count(b"\n", 0, m.start()))
                    if pos not in hits[name]:
                        hits[name].append(pos)
    return hits


def attach(root, payload):
    catalog = Catalog(root / "knowledge")
    steps = payload["generation"].get("review_steps", [])
    references = list(dict.fromkeys(module for r in steps for module in r["modules"]))
    if payload["stage"] == "planning":
        contract = payload["knowledge_contract"]
        for key in references:
            if key not in contract["core"]:
                path = catalog.modules[key]
                contract["core"][key] = (
                    catalog._json(path)
                    if path.endswith(".json")
                    else catalog._text(path)
                )
                contract["rules"][key] = catalog.rules[key]
                if key in catalog.sources:
                    contract["references"][key] = catalog.sources[key]
    else:
        locations = sdk_locations(
            payload.get("sdk_include_roots", []), [r["api"] for r in steps]
        )
        if locations:
            payload["generation"]["sdk_locations"] = locations
        extra = [str(catalog._path(catalog.modules[key])) for key in references]
        payload["knowledge"] = list(dict.fromkeys(extra + payload["knowledge"]))
    payload["generation"]["reference_priority"] = references


def trace_for(payload):
    hints = payload["generation"]
    if payload["stage"] == "planning":
        modules = sorted(payload["knowledge_contract"]["core"])
    else:
        modules = sorted({Path(p).stem for p in payload["knowledge"]})
    return dict(
        state=hints["state"],
        stage=payload["stage"],
        modules=modules,
        architecture=payload.get("architecture_profile"),
        sdk_matches=sorted(k for k, v in hints.get("sdk_locations", {}).items() if v),
        lessons=[x["id"] for x in hints["lessons"]],
        observations=[x["key"] for x in hints["observations"]],
        routes=[x["key"] for x in hints.get("review_steps", [])],
        signatures=sorted(
            {x["failure"] for x in hints["observations"] if x.get("failure")}
            | {x["signature"] for x in hints.get("review_steps", []) if x["signature"]}
        ),
    )


def record(folder, path, payload):
    save(
        folder / "optimization_runs" / (payload["stage"] + ".exposure.json"),
        dict(trace=trace_for(payload), input=path.name, digest=sha(path.read_bytes())),
    )


def load(folder, operator):
    runs = folder / "optimization_runs"
    traces = {}
    for stage in ("planning", "implementation", "compile_fix"):
        receipt = runs / (stage + ".exposure.json")
        if not receipt.exists():
            continue
        doc = read(receipt)
        name = doc["input"]
        if Path(name).name != name or not name.endswith(f".{stage}.input.json"):
            raise ValueError("invalid agent input path")
        path = runs / f"{operator}.stages" / name
        data = read(path)
        if (
            data["stage"] != stage
            or data["operator"] != operator
            or sha(path.read_bytes()) != doc["digest"]
            or trace_for(data) != doc["trace"]
        ):
            raise ValueError("changed agent input")
        traces[stage] = doc["trace"]
    return traces
