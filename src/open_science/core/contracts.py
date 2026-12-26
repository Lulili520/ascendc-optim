"""Aggregate re-exports of strict, frozen data contracts.

Record types are grouped by domain under ``core.schemas``, hashing under
``core.ids``, and cost accounting under ``core.cost``. This module is the
single stable import surface; consumers never import the submodules directly.
"""

from open_science.core.cost import Budget, CostEvent, CostLedger, ResourceUsage
from open_science.core.ids import canonical_json, digest, tree_digest
from open_science.core.schemas.archive import (
    Admission,
    Archive,
    ArchiveDirective,
    ArchiveEntry,
)
from open_science.core.schemas.artifact import (
    Artifact,
    Patch,
)
from open_science.core.schemas.attempt import Attempt
from open_science.core.schemas.candidate import Candidate
from open_science.core.schemas.common import (
    DERIVATION_VERSION,
    SCHEMA_VERSION,
    BoundedText,
    ComponentRole,
    Contract,
    CostStage,
    Fidelity,
    Finite,
    Identifier,
    Locus,
    NonNegative,
    Producer,
    Record,
    TaskTypeId,
)
from open_science.core.schemas.evaluation import (
    Evaluation,
    EvaluationDraft,
    Metric,
    ValidityFlag,
)
from open_science.core.schemas.experiment_result import ExperimentResult
from open_science.core.schemas.extensions import ModuleExtension
from open_science.core.schemas.feedback import (
    Feedback,
    Insight,
    InsightRef,
    NextStep,
)
from open_science.core.schemas.idea import (
    ArtifactDraft,
    Idea,
    IdeaBatch,
    IdeaBatchRecord,
    IdeaDraft,
)
from open_science.core.schemas.implementation import (
    Implementation,
    Lineage,
    OperatorCall,
)
from open_science.core.schemas.initialization import (
    InitializationInput,
    InitializationMethod,
    InitializationResult,
)
from open_science.core.schemas.inputs import ResearchInputs, SeedArtifact, SourceRef
from open_science.core.schemas.method_context import (
    GenerationMetadata,
    MethodContext,
)
from open_science.core.schemas.problem import (
    CodebaseExtensionProfile,
    Problem,
    TaskTypeSpec,
)
from open_science.core.schemas.research import (
    EvidenceRef,
    ExperimentArm,
    ExperimentConditions,
    ExperimentRecord,
    ExperimentReport,
    ExperimentRun,
    ExperimentSpec,
    Finding,
)
from open_science.core.schemas.run import (
    Checkpoint,
    ComponentChoices,
    FailureRecord,
    RoundModuleInput,
    RunConfig,
    TraceRecord,
)
from open_science.core.schemas.search import SearchContext
from open_science.core.schemas.search_control import (
    ModuleActionInput,
    PostRoundActionInput,
)
from open_science.core.schemas.search_trial import SearchTrial
from open_science.core.schemas.steering import (
    CandidateEvidence,
    IdeaBatchRequest,
    ImprovementContext,
    ImprovementRequest,
    SteeringContext,
)

__all__ = [
    "ResearchInputs",
    "SeedArtifact",
    "SourceRef",
    "ModuleExtension",
    "MethodContext",
    "InitializationInput",
    "InitializationMethod",
    "InitializationResult",
    "GenerationMetadata",
    "CandidateEvidence",
    "ImprovementContext",
    "ImprovementRequest",
    "IdeaBatchRequest",
    "SearchContext",
    "SearchTrial",
    "Admission",
    "Archive",
    "ArchiveDirective",
    "ArchiveEntry",
    "Artifact",
    "Attempt",
    "Budget",
    "Candidate",
    "Checkpoint",
    "ComponentChoices",
    "CodebaseExtensionProfile",
    "BoundedText",
    "ComponentRole",
    "Contract",
    "CostEvent",
    "CostLedger",
    "CostStage",
    "DERIVATION_VERSION",
    "Evaluation",
    "EvaluationDraft",
    "EvidenceRef",
    "ExperimentArm",
    "ExperimentConditions",
    "ExperimentRecord",
    "ExperimentReport",
    "ExperimentResult",
    "ExperimentRun",
    "ExperimentSpec",
    "FailureRecord",
    "Feedback",
    "Finding",
    "Fidelity",
    "Finite",
    "Idea",
    "IdeaDraft",
    "IdeaBatch",
    "IdeaBatchRecord",
    "Identifier",
    "Implementation",
    "Insight",
    "InsightRef",
    "Lineage",
    "Locus",
    "Metric",
    "ArtifactDraft",
    "NextStep",
    "NonNegative",
    "OperatorCall",
    "Patch",
    "Problem",
    "Producer",
    "ModuleActionInput",
    "PostRoundActionInput",
    "Record",
    "RoundModuleInput",
    "RunConfig",
    "ResourceUsage",
    "SCHEMA_VERSION",
    "SteeringContext",
    "TaskTypeId",
    "TaskTypeSpec",
    "TraceRecord",
    "ValidityFlag",
    "canonical_json",
    "digest",
    "tree_digest",
]
