"""Read-only record access injected by the host, independent of storage layout."""

from typing import Protocol, TypeVar, runtime_checkable

from open_science.core.schemas.common import Contract

T = TypeVar("T", bound=Contract)


@runtime_checkable
class HistoryReader(Protocol):
    def __call__(self, kind: str, model: type[T]) -> tuple[T, ...]: ...
