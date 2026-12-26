"""Static, component-owned extension schemas; no dynamic imports from payloads."""

import json
from collections.abc import Mapping
from typing import Any

from open_science.core.schemas.common import Contract
from open_science.core.schemas.extensions import ModuleExtension, validate_extensions

ExtensionKey = tuple[str, int]
ExtensionSchemas = Mapping[ExtensionKey, type[Contract]]


def extension_schema(model: type[Contract]) -> dict[str, Any]:
    """Compare validation structure, independently of Python class/display names.

    Property names and defaults are semantic. Only schema annotations are omitted;
    local references are expanded with positional back-references for recursion.
    """
    if not issubclass(model, Contract) or model.model_config.get("extra") != "forbid":
        raise ValueError(
            "extension schemas must inherit Contract and forbid extra fields"
        )
    root = model.model_json_schema()

    def normalize(value: Any, path: tuple[str, ...] = ()) -> Any:
        if isinstance(value, list):
            return [normalize(item, path) for item in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            ref = value["$ref"]
            if ref in path:
                target: Any = {"$recursive": path.index(ref)}
            else:
                target = root
                for part in ref.removeprefix("#/").split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
                target = normalize(target, path + (ref,))
            siblings = normalize({k: v for k, v in value.items() if k != "$ref"}, path)
            return {"allOf": [target, siblings]} if siblings else target
        result = {}
        for key, item in value.items():
            if key in ("title", "description", "$defs", "examples", "$comment"):
                continue
            if key in ("properties", "patternProperties", "dependentSchemas"):
                result[key] = {
                    name: normalize(schema, path) for name, schema in item.items()
                }
            elif key in ("default", "const", "enum"):
                result[key] = item
            else:
                result[key] = normalize(item, path)
        return result

    normalized: dict[str, Any] = normalize(root)
    return normalized


def validate_payloads(
    values: tuple[ModuleExtension, ...],
    schemas: ExtensionSchemas,
    *,
    required: frozenset[ExtensionKey] = frozenset(),
    allow_unknown: bool = False,
) -> None:
    for registered in schemas.values():
        extension_schema(registered)
    validate_extensions(values)
    present = {(value.namespace, value.version) for value in values}
    if not required <= present:
        raise ValueError(f"missing required extensions: {sorted(required - present)}")
    for value in values:
        key = (value.namespace, value.version)
        schema = schemas.get(key)
        if schema is None:
            if allow_unknown:
                continue
            raise ValueError(f"unregistered extension: {key}")
        # JSON is the transport representation, including arrays for typed tuples.
        schema.model_validate_json(json.dumps(value.payload), strict=True)


def check_extension_compatibility(
    produced: ExtensionSchemas,
    consumed: ExtensionSchemas,
    required: frozenset[ExtensionKey],
) -> None:
    for schema in (*produced.values(), *consumed.values()):
        extension_schema(schema)
    if not required <= produced.keys() or not required <= consumed.keys():
        raise ValueError("required Idea extensions are incompatible with components")
    for key in produced.keys() & consumed.keys():
        if extension_schema(produced[key]) != extension_schema(consumed[key]):
            raise ValueError(f"extension schema mismatch: {key}")
