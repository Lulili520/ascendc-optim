"""Export standalone 910B2C Direct Launch projects without touching pinned inputs."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from open_science.ascendc import contract as c
from open_science.cannbench import providers

HERE = Path(__file__).resolve().parent
ALT = "embedding_hash_table_lookup_or_insert"
ALT_SHA = "89e87db51d3a66311a78777665db67f7ff207e37c6fc2e56e6f25a62e07b09cf"
HEADER_SHA = "0ef90a623fd40b4cb1d1e40c458103731ae20a65a04ea606473fe0eb39fa4c45"


def alternate_source():
    op = providers.AOA / "AOA" / ALT / "csrc/ops" / ALT
    digest = hashlib.sha256()
    root = c.ROOT / op
    paths = [root / "CMakeLists.txt", providers.wrapper(root)]
    for folder in ("op_kernel", "op_plugin"):
        paths.extend(sorted((root / folder).rglob("*")))
    for p in paths:
        if p.resolve() != p:
            raise ValueError(p)
        if p.is_file():
            digest.update(str(p.relative_to(c.ROOT)).encode() + b"\0")
            digest.update(hashlib.sha256(p.read_bytes()).digest())
    if digest.hexdigest() != ALT_SHA:
        raise ValueError("unexpected AOA hash-table snapshot")
    return str(op)


def contents(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def export(row, dest):
    name, key = row["operator"], row["id"]
    provider, source = providers.select(row, "aoa" if name == "NMS" else "auto")
    if key == ALT:
        source = alternate_source()
    elif provider == "aoa":
        providers.verify_aoa(c.ROOT, key)
    providers.verify_snapshot(c.ROOT, row, c.ROOT / source)
    meta = dict(
        operator=name,
        function=key,
        source=source,
        provider=provider,
        revision=providers.revision(c.ROOT, provider),
    )
    files = []
    with tempfile.TemporaryDirectory() as temp:
        project = Path(temp) / name
        c.prepare(project, meta)
        for src in sorted((HERE / name).rglob("*")):
            if src.is_symlink():
                raise ValueError(src)
            if src.is_dir():
                continue
            rel = src.relative_to(HERE / name)
            dst = project / "op_kernel" / rel
            if (
                src.suffix not in c.SOURCE_SUFFIXES
                or not dst.is_file()
                or dst.is_symlink()
            ):
                raise ValueError(src)
            shutil.copyfile(src, dst)
            files.append(str(rel))
        if provider == "aoa" and not files:
            raise ValueError(f"missing port for {name}")
        meta.update(files=files, source_fingerprint=c.fingerprint(project))
        c.materialize(project, dest / name, meta)
        op = dest / name / "csrc/ops" / Path(source).name
        for origin, actual in [("op_kernel", "op_kernel"), ("op_host", "op_plugin")]:
            if contents(project / origin) != contents(op / actual):
                raise ValueError(name)
        if name == "LactTttChunk":
            header = (
                c.ROOT
                / providers.AOA
                / "AOA"
                / key
                / "csrc/ops"
                / key
                / "op_kernel/include/lact_ttt_chunk_launch.h"
            )
            if hashlib.sha256(header.read_bytes()).hexdigest() != HEADER_SHA:
                raise ValueError(header)
            shutil.copyfile(header, op / "op_kernel/include" / header.name)
            meta.update(
                extra_header=str(header.relative_to(c.ROOT)),
                extra_header_sha256=HEADER_SHA,
            )
        meta["project_sha256"] = c.tree_hash(dest / name)
    return meta


def main(dest):
    dest.mkdir(parents=True, exist_ok=False)
    rows = c.read(c.DATA / "operators.json")["operators"]
    manifest = [export(row, dest) for row in rows]
    c.write(dest / "sources.json", manifest)
    shutil.copyfile(c.BENCH / "LICENSE", dest / "LICENSE")
    print(f"Exported {len(manifest)} projects to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    main(parser.parse_args().destination)
