"""Task-to-artifact constraints, independent of execution and evaluation."""

from typing import TYPE_CHECKING

from open_science.core.schemas.artifact import Artifact

if TYPE_CHECKING:
    from open_science.core.schemas.problem import Problem


def validate_artifact(problem: "Problem", artifact: Artifact) -> None:
    """Check problem compatibility, without claiming execution or quality."""
    if artifact.kind != "patch":
        raise ValueError("AscendC requires a source patch")
    if (
        artifact.repo_ref != problem.task_profile.repo_ref
        or artifact.base_digest != problem.task_profile.base_digest
    ):
        raise ValueError("patch targets a different repository or base revision")
