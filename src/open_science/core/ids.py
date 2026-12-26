"""Content-derived identities: canonical JSON serialization and SHA-256 digests."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def tree_digest(path: Path | str, *, exclude: Iterable[str] = (".git",)) -> str:
    """Digest a directory by relative POSIX paths and file bytes.

    Used to pin a patch to the exact starter tree it was generated from. Only
    regular files count; directories named in ``exclude`` are skipped.
    """
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")
    skipped = set(exclude)
    entries = {
        item.relative_to(root).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(root.rglob("*"))
        if item.is_file() and not skipped.intersection(item.relative_to(root).parts)
    }
    return digest(entries)
