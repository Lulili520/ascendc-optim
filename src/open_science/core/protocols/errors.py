"""Expected component failures, distinct from programming and contract errors."""

from typing import TypedDict

from open_science.core.cost import ResourceUsage

# Host-level retry classes.  Components may raise finer-grained categories
# (``generation_parse``, ``format_error``, ...); the host normalizes them into
# one of these classes before consulting a stage retry policy.
STAGE_RETRY_CATEGORIES = frozenset(
    {
        "reply_invalid",
        "generation_invalid",
        "evaluation_transient",
        "evaluation_invalid",
    }
)

_STAGE_RETRY_ALIASES = {
    "format_error": "reply_invalid",
    "generation_parse": "generation_invalid",
    "generation_none": "generation_invalid",
    "generation_noop": "generation_invalid",
    "evaluation_timeout": "evaluation_transient",
    "evaluation_infra": "evaluation_transient",
}


def stage_retry_class(category: object) -> str | None:
    """Normalize a stored component category into a host retry class."""
    if not isinstance(category, str):
        return None
    canonical = _STAGE_RETRY_ALIASES.get(category, category)
    return canonical if canonical in STAGE_RETRY_CATEGORIES else None


def stage_retry_category(error: BaseException) -> str | None:
    """Normalize a component failure into a host retry class, if it has one."""
    return stage_retry_class(getattr(error, "category", None))


class ErrorMetadata(TypedDict):
    category: str
    retryable: bool
    fatal: bool
    retry_after_s: float | None


class ComponentError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        usage: ResourceUsage | None = None,
        details: str = "",
        category: str = "component_failure",
        retryable: bool = False,
        fatal: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.usage = usage if usage is not None else ResourceUsage()
        self.details = details
        self.category = category
        self.retryable = retryable
        self.fatal = fatal
        self.retry_after_s = retry_after_s

    def metadata(self) -> ErrorMetadata:
        """Safe technical classification, preserved through wrappers and receipts."""
        return {
            "category": self.category,
            "retryable": self.retryable,
            "fatal": self.fatal,
            "retry_after_s": self.retry_after_s,
        }


class EvaluationError(ComponentError):
    def __init__(
        self,
        message: str,
        *,
        usage: ResourceUsage | None = None,
        details: str = "",
    ) -> None:
        super().__init__(
            message,
            usage=usage or ResourceUsage(eval_units=1),
            details=details,
            category="evaluation_invalid",
        )


class UncertainOperationError(RuntimeError):
    """A non-replayable call started but has no durably recorded outcome."""


class RecoveredFailure(ComponentError):
    """A read-only receipt proves the original operation completed with failure."""
