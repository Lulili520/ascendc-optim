"""Small standard-library helpers shared by controller and device processes."""

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, obj) -> None:
    """Publish one complete JSON document in the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    )
    try:
        with file:
            json.dump(obj, file, ensure_ascii=False, allow_nan=False, indent=2)
        os.replace(file.name, path)
    finally:
        Path(file.name).unlink(missing_ok=True)
