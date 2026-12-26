"""Resolve read-only Direct Launch projects from pinned, independent sources."""

import hashlib
import json
import re
from pathlib import Path

VERSION = "v2.1.1"
DATA_DIR = Path("kernel/CANNBench") / VERSION
REPOS = Path("repositories")
AOA = REPOS / "aoa-cannbench-auto"
PROVIDERS = ("auto", "jiaqian", "aoa")


def aoa_variant(key):
    # AOA1.0 expects external Blaze headers for LCE and reported only 18/20
    # for the attention gradient. Both alternatives have standalone sources.
    if key in (
        "linear_cross_entropy",
        "flash_attention_score_grad_enhance",
    ):
        return "AOA"
    return "AOA1.0"


def local_variant(key):
    # Keep 910B2C adaptation independent of the 950DT submission bundle.
    return "AOA" if key == "embedding_hash_table_lookup_or_insert" else aoa_variant(key)


def select(row, requested="auto"):
    """Resolve once. Never switch implementation after a build/measurement failure."""
    if requested not in PROVIDERS:
        raise ValueError(f"unknown source {requested}")
    key = row["id"]
    if not re.fullmatch(r"[a-z][a-z0-9_]*", key):
        raise ValueError("invalid operator id")
    legacy = row.get("community_legacy")
    if requested == "auto":
        requested = "jiaqian" if legacy else "aoa"
    if requested == "aoa":
        return requested, (AOA / local_variant(key) / key / "csrc/ops" / key).as_posix()
    if not legacy:
        return requested, None
    path = Path(legacy["source"])
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.is_relative_to("ascendc/community/jiaqian")
    ):
        raise ValueError("bad legacy source")
    return requested, (DATA_DIR / path).as_posix()


def wrapper(op):
    return op.parents[2] / "cann_bench/__init__.py"


def aoa_files(project, key):
    """Only pinned operator inputs may enter a device package, never Git or build scripts."""
    _, rel = select({"id": key}, "aoa")
    op = project / rel
    yield op / "CMakeLists.txt"
    yield wrapper(op)
    folders = [op / "op_kernel", op / "op_plugin"]
    if key == "linear_cross_entropy":
        folders.append(op.parents[1] / "compat")
    for folder in folders:
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"missing or unsafe source: {folder}")
        for p in sorted(folder.rglob("*")):
            if p.is_symlink():
                raise ValueError(f"unsafe source: {p}")
            if p.is_file():
                yield p


def aoa_digest(project, key):
    h = hashlib.sha256()
    for file in aoa_files(project, key):
        if file.resolve() != file:
            raise ValueError(f"unsafe source: {file}")
        h.update(file.relative_to(project).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def verify_aoa(project, key):
    expected = json.loads((project / REPOS / "aoa.json").read_bytes())[key]
    if key == "embedding_hash_table_lookup_or_insert":
        expected = "89e87db51d3a66311a78777665db67f7ff207e37c6fc2e56e6f25a62e07b09cf"
    if aoa_digest(project, key) != expected:
        raise ValueError(f"AOA source checksum mismatch: {key}")
    return expected


def verify_snapshot(project, entry, source):
    """Reject local changes even when the host and device share a checkout."""
    data = project / DATA_DIR
    hashes = {}
    for line in (project / REPOS / "snapshot.sha256").read_text().splitlines():
        digest, name = line.split("  ./", 1)
        hashes[data / name] = digest
    ref = data / entry["reference"]
    paths = [
        data / "operators.json",
        ref / "cases.yaml",
        ref / "proto.yaml",
        ref / "golden.py",
    ]
    if source.is_relative_to(data):
        paths.extend(p for p in hashes if p.is_relative_to(source))
        if any(p.is_file() and p not in hashes for p in source.rglob("*")):
            raise ValueError(f"unexpected source file in {source}")
    for path in paths:
        if path.resolve() != path or hashlib.sha256(
            path.read_bytes()
        ).hexdigest() != hashes.get(path):
            raise ValueError(f"snapshot checksum mismatch: {path}")


def revision(project, provider):
    pins = json.loads((project / REPOS / "lock.json").read_bytes())
    repo = {"aoa": "aoa-cannbench-auto", "jiaqian": "cannbench-operator-solutions"}[
        provider
    ]
    return pins[repo]["commit"]


def describe(project, name, provider="auto"):
    """Show provenance for all local implementations, including reference-only ones."""

    def read(path):
        return json.loads((project / path).read_bytes())

    row = next(
        (
            r
            for r in read(DATA_DIR / "operators.json")["operators"]
            if name.lower() in (r["operator"].lower(), r["id"].lower())
        ),
        None,
    )
    if not row:
        raise ValueError(f"unknown operator {name}")
    key = row["id"]
    chosen, source = select(row, provider)
    pins = read(REPOS / "lock.json")
    aoa = AOA
    other = "AOA" if local_variant(key) == "AOA1.0" else "AOA1.0"
    manifest = read(aoa / "manifest.json")["targets"]
    full = REPOS / "cannbench-dsl/baselines/950pr/full60"
    selection = next(
        item for item in read(full / "selection.json") if item["operator"] == key
    )
    options = {}
    for kind in PROVIDERS[1:]:
        _, path = select(row, kind)
        if path:
            options[kind] = dict(
                path=path,
                commit=revision(project, kind),
                job=(
                    row["community_legacy"]["job"]
                    if kind == "jiaqian"
                    else manifest[local_variant(key)]["operators"][key]["job_id"]
                ),
            )
    return dict(
        operator=row["operator"],
        function=key,
        cases=row["public_cases"],
        official=str(DATA_DIR / row["reference"]),
        selected=chosen if source else None,
        direct_launch=options,
        references={
            other: dict(
                path=str(aoa / other / key),
                job=manifest[other]["operators"][key]["job_id"],
                commit=pins["aoa-cannbench-auto"]["commit"],
            ),
            "full60": dict(
                path=str(full),
                backend=selection["backend"],
                files=list(selection["sources"]),
                commit=pins["cannbench-dsl"]["commit"],
            ),
        },
    )
