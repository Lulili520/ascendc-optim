"""Read-only search material supplied by the host, independent of storage."""

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

from open_science.core.schemas.candidate import Candidate
from open_science.core.schemas.common import Contract
from open_science.core.schemas.problem import TaskTypeSpec
from open_science.core.schemas.search_trial import SearchTrial


class SearchContext(Contract):
    """Unranked candidate history and resource limits; modules own search policy."""

    candidates: tuple[Candidate, ...] = ()
    trials: tuple[SearchTrial, ...] = ()
    task_spec: TaskTypeSpec
    archive_max_entries: int = Field(default=8, ge=1)
    archive_max_per_entry: int = Field(default=4, ge=1)

    @model_serializer(mode="wrap")
    def omit_empty_trials(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data: dict[str, object] = handler(self)
        if not self.trials:
            data.pop("trials", None)
        return data
