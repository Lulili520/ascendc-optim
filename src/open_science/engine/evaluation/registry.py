"""Bind the AscendC patch task to the active evaluator."""

from open_science.core.contracts import TaskTypeSpec
from open_science.core.protocols.components import BaseEvaluator


class TaskTypeRegistry:
    """Only full, verified kernel patches are eligible for the archive."""

    def __init__(self, evaluator: BaseEvaluator):
        metadata = evaluator.describe()
        self.spec = TaskTypeSpec(
            name="codebase_extension",
            artifact_kind="patch",
            terminal_fidelity="full",
            supported_fidelities=("subset", "full"),
            primary_metric=evaluator.primary_metric,
            direction=evaluator.direction,
            required_flags=evaluator.required_flags,
            evaluator_id=metadata.name,
            evaluator_version=metadata.version,
        )
        self._evaluator = evaluator

    def get(self, task_type: str) -> TaskTypeSpec:
        if task_type != self.spec.name:
            raise ValueError(f"unsupported task type: {task_type}")
        return self.spec

    def all(self):
        return (self.spec,)

    def evaluator(self, task_type: str) -> BaseEvaluator:
        self.get(task_type)
        return self._evaluator
