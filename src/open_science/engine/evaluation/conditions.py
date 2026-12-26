"""Canonical recorded conditions for evaluations made by the run gateway."""

from __future__ import annotations

import platform

from open_science.core.contracts import (
    Evaluation,
    ExperimentConditions,
    TaskTypeSpec,
    digest,
)


def configured_conditions(
    task: TaskTypeSpec, evaluation: Evaluation | None, *, seed: int
) -> ExperimentConditions:
    return ExperimentConditions(
        evaluator_id=task.evaluator_id,
        evaluator_version=task.evaluator_version,
        fidelity=evaluation.fidelity_level if evaluation else task.terminal_fidelity,
        instance_set_digest=evaluation.instance_set_digest
        if evaluation
        else "unmeasured",
        split="configured",
        environment_digest=digest(
            {"platform": platform.platform(), "python": platform.python_version()}
        ),
        protocol_digest=digest(task.model_dump(mode="json")),
        seeds=(seed,),
    )
