"""Materialize public evaluator evidence without reading datasets or settings."""

import inspect

from pydantic import JsonValue

from open_science.core.ids import digest
from open_science.core.protocols.components import BaseEvaluator
from open_science.core.schemas.extensions import (
    MAX_METHOD_CONTEXT_BYTES,
    validate_json_payload,
)


def generation_context(evaluator: BaseEvaluator) -> dict[str, JsonValue]:
    public = evaluator.generation_context()
    if "source" not in public:
        try:
            source = inspect.getsource(type(evaluator))
        except (OSError, TypeError):
            source = ""
        public = {
            **public,
            "source": source,
            "source_scope": "registered_evaluator_class",
        }
    result: dict[str, JsonValue] = {
        "evaluator": evaluator.producer().model_dump(mode="json"),
        "primary_metric": evaluator.primary_metric,
        "direction": evaluator.direction,
        "required_flags": list(evaluator.required_flags),
        **public,
        "context_digest": digest(public),
    }
    validate_json_payload(
        result, label="public evaluator context", max_bytes=MAX_METHOD_CONTEXT_BYTES
    )
    return result
