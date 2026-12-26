"""Pure rules supplementing, rather than replacing, the master-plan invariants."""

from open_science.core.contracts import Evaluation
from open_science.core.rules.invariants import (
    ContractViolation,
    comparison_key,
)
from open_science.core.schemas.research import (
    ExperimentConditions,
    ExperimentSpec,
)


def validate_measurement(
    evaluation: Evaluation, conditions: ExperimentConditions
) -> None:
    actual = (
        evaluation.evaluator_id,
        evaluation.evaluator_version,
        evaluation.fidelity_level,
        evaluation.instance_set_digest,
    )
    expected = (
        conditions.evaluator_id,
        conditions.evaluator_version,
        conditions.fidelity,
        conditions.instance_set_digest,
    )
    if actual != expected:
        raise ContractViolation("evaluation differs from experiment conditions")


def experiment_comparison_key(
    evaluation: Evaluation, experiment: ExperimentSpec
) -> tuple[str, ...]:
    """Do not mix official and diagnostic results or different trial protocols."""
    if evaluation.problem_id != experiment.problem_id:
        raise ContractViolation("evaluation belongs to another problem")
    validate_measurement(evaluation, experiment.conditions)
    from open_science.core.ids import digest

    return comparison_key(evaluation) + (
        experiment.authority,
        experiment.conditions.split,
        experiment.conditions.environment_digest,
        experiment.conditions.protocol_digest,
        digest(
            {
                "seeds": experiment.conditions.seeds,
                "replicate_count": experiment.conditions.replicate_count,
            }
        ),
    )
