"""Research persistence port; implementations perform I/O outside the core."""

from abc import ABC, abstractmethod

from open_science.core.schemas.research import ExperimentRecord


class BaseResearchService(ABC):
    @abstractmethod
    def save(self, record: ExperimentRecord) -> None:
        """Validate and persist a fact inside the caller's transaction."""
        ...
