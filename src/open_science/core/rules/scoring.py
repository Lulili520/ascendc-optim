"""Framework-wide scalar score fallback for raw metric mappings."""

from typing import Any


def is_numeric_metric(value: Any) -> bool:
    """Return True for real numeric values, excluding bools.

    Python's ``bool`` is a subclass of ``int``, so ``isinstance(True, int)``
    is ``True``.  Flag metrics like ``timeout: True`` must not be treated as
    numeric fitness contributions.
    """
    return isinstance(value, (int, float)) and (not isinstance(value, bool))


def get_score(metrics: dict[str, Any]) -> float:
    """Return combined_score if available, otherwise average of all numeric metric
    values."""
    if not metrics:
        return 0.0
    if "combined_score" in metrics:
        try:
            return float(metrics["combined_score"])
        except (ValueError, TypeError):
            pass
    numeric_values = [v for v in metrics.values() if is_numeric_metric(v)]
    return sum(numeric_values) / len(numeric_values) if numeric_values else 0.0
