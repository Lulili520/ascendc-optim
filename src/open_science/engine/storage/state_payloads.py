"""Content-address large algorithm payloads in the same transaction as their owners.

Only schema-owned dictionary slots can carry a reference. Nested plugin data
is opaque. Exports and callers always receive the original validated JSON.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic import JsonValue

from open_science.core.contracts import Contract, canonical_json, digest
from open_science.core.rules.invariants import ContractViolation

if TYPE_CHECKING:
    from .result_store import ResultStore

_THRESHOLD = 32768
_REFERENCE = "$open_science_state_v1"
_PATHS = {
    "search_state_updates": (("state",),),
    "search_decisions": (("method_context",),),
    "round_selections": (("method_context",),),
    "improvement_contexts": (("method_context",),),
    "checkpoint": (("algorithm_state",), ("next_improvement", "method_context")),
}


class StatePayload(Contract):
    data: dict[str, JsonValue]


def encode(store: ResultStore, kind: str, body: str) -> str:
    if kind not in _PATHS or (
        len(body.encode("utf-8")) < _THRESHOLD and _REFERENCE not in body
    ):
        return body
    document = json.loads(body)
    changed = False
    for path in _PATHS[kind]:
        owner = _owner(document, path)
        if owner is None:
            continue
        payload = owner["payload"]
        if (
            len(canonical_json(payload).encode("utf-8")) < _THRESHOLD
            and _REFERENCE not in payload
        ):
            continue
        key = digest(payload)
        store.put("state_payloads", key, StatePayload(data=payload))
        owner["payload"] = {_REFERENCE: key}
        changed = True
    return canonical_json(document) if changed else body


def decode(store: ResultStore, kind: str, body: str) -> str:
    return _decode_with(
        lambda key: store.get("state_payloads", key, StatePayload), kind, body
    )


def decode_sqlite(db: sqlite3.Connection, kind: str, body: str) -> str:
    """Decode a raw record using a read-only SQLite connection."""

    def load(key: str) -> StatePayload:
        row = db.execute(
            "SELECT body FROM records WHERE kind='state_payloads' AND id=?", (key,)
        ).fetchone()
        if row is None:
            raise ContractViolation(f"missing reference: state_payloads/{key}")
        return StatePayload.model_validate_json(row[0])

    return _decode_with(load, kind, body)


def _decode_with(load: Callable[[str], StatePayload], kind: str, body: str) -> str:
    if kind not in _PATHS or _REFERENCE not in body:
        return body
    document = json.loads(body)
    for path in _PATHS[kind]:
        owner = _owner(document, path)
        if owner is None or set(owner["payload"]) != {_REFERENCE}:
            continue
        key = owner["payload"][_REFERENCE]
        if not isinstance(key, str):
            raise ContractViolation("invalid state reference")
        payload = load(key).data
        if digest(payload) != key:
            raise ContractViolation("algorithm state payload digest mismatch")
        owner["payload"] = payload
    return canonical_json(document)


def _owner(document: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any] | None:
    for field in path:
        child = document.get(field)
        if not isinstance(child, dict):
            return None
        document = child
    return document if isinstance(document.get("payload"), dict) else None
