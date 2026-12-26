"""Versioned method data attached to public module outputs."""

from typing import Annotated

from pydantic import Field, JsonValue

from open_science.core.ids import canonical_json
from open_science.core.schemas.common import Contract, Identifier

MAX_PAYLOAD_BYTES = 65536
# Method contexts carry cross-module search snapshots, so they get a ceiling
# large enough for embedded artifacts rather than the extension-sized one.
MAX_METHOD_CONTEXT_BYTES = 8_388_608
MAX_PAYLOAD_DEPTH = 16


def validate_json_payload(
    payload: JsonValue,
    *,
    label: str = "payload",
    max_bytes: int = MAX_PAYLOAD_BYTES,
) -> None:
    """Bound opaque method-owned data so persisted records stay inspectable."""
    if len(canonical_json(payload).encode("utf-8")) > max_bytes:
        raise ValueError(f"{label} exceeds {max_bytes // 1024} KiB")

    def check_depth(item: JsonValue, level: int = 0) -> None:
        if level > MAX_PAYLOAD_DEPTH:
            raise ValueError(f"{label} exceeds nesting limit")
        if isinstance(item, (dict, list)):
            children = item.values() if isinstance(item, dict) else item
            for child in children:
                check_depth(child, level + 1)

    check_depth(payload)


class ModuleExtension(Contract):
    namespace: Identifier
    version: Annotated[int, Field(ge=1)]
    payload: dict[str, JsonValue]


def validate_extensions(values: tuple[ModuleExtension, ...]) -> None:
    if len({value.namespace for value in values}) != len(values):
        raise ValueError("duplicate extension namespace")
    for value in values:
        if len(value.model_dump_json().encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise ValueError("extension exceeds 64 KiB")
        validate_json_payload(value.payload, label="extension")
