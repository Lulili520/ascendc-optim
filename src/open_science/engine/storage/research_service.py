"""Validated persistence for experiment specifications, receipts and reports."""

from __future__ import annotations

from open_science.core.contracts import (
    Candidate,
    CostEvent,
    Evaluation,
    EvidenceRef,
    ExperimentConditions,
    ExperimentRecord,
    ExperimentReport,
    ExperimentResult,
    ExperimentRun,
    ExperimentSpec,
    FailureRecord,
    Feedback,
    Idea,
    Implementation,
    Problem,
    Record,
    TaskTypeSpec,
    TraceRecord,
)
from open_science.core.protocols.components import TaskRegistry
from open_science.core.protocols.research import BaseResearchService
from open_science.core.rules.invariants import ContractViolation
from open_science.core.rules.research import (
    validate_measurement,
)
from open_science.engine.storage.references import check_embedded
from open_science.engine.storage.result_store import ResultStore

_KINDS: dict[type[Record], str] = {
    ExperimentSpec: "experiment_specs",
    ExperimentRun: "experiment_runs",
    ExperimentReport: "experiment_reports",
}
_EVIDENCE: dict[str, tuple[str, type[Record]]] = {
    "idea": ("ideas", Idea),
    "implementation": ("implementations", Implementation),
    "evaluation": ("evaluations", Evaluation),
    "feedback": ("feedbacks", Feedback),
    "trace": ("traces", TraceRecord),
}


class ResearchService(BaseResearchService):
    """Callers own transactions and explicitly allowlist official protocols.

    This service records plans and receipts. It does not dispatch evaluations,
    debit budgets, change module contracts or manufacture experiment results.
    """

    def __init__(
        self,
        store: ResultStore,
        registry: TaskRegistry | None = None,
        *,
        task_spec: TaskTypeSpec | None = None,
        official_conditions: tuple[ExperimentConditions, ...] = (),
    ) -> None:
        self.store = store
        self.registry = registry
        self.task_spec = task_spec
        self.official_conditions = official_conditions

    def save(self, record: ExperimentRecord) -> None:
        # Revalidation catches unchecked model_copy/model_construct inputs.
        record = type(record).model_validate_json(record.model_dump_json())
        kind = _KINDS[type(record)]
        if self.store.contains(kind, record.id):
            if self.store.get(kind, record.id, type(record)) != record:
                raise ContractViolation("research record identity mismatch")
            return
        self._validate(record, admission=True)
        self.store.put(kind, record.id, record)

    def audit(self) -> None:
        """Recheck stored facts; admission-time archive revisions may be historical."""
        for model, kind in _KINDS.items():
            for record in self.store.records(kind, model):
                self._validate(record, admission=False)
        for result in self.store.records("experiment_results", ExperimentResult):
            self.validate_result(result)

    def validate_result(self, result: ExperimentResult) -> None:
        """Validate result facts before handing them to search or persisting them."""
        self._problem(result.problem_id)
        for evaluation in result.evaluations:
            self._evaluation(evaluation.id, result.problem_id)
        own_events = self.store.cost_events_for(result.candidate_id)
        if {event.id for event in own_events} != set(result.cost_event_ids):
            raise ContractViolation("experiment result cost receipts do not reconcile")
        stage_receipts = {
            event.id
            for event in own_events
            if event.stage in ("execution", "evaluator")
        }
        attempt_receipts = {
            event_id
            for attempt in result.attempts
            for event_id in attempt.cost_event_ids
        }
        if stage_receipts != attempt_receipts:
            raise ContractViolation("experiment attempt cost receipts do not reconcile")
        check_embedded(self.store, "experiment_results", result)

    def _problem(self, problem_id: str) -> Problem:
        problem = self.store.get("problems", problem_id, Problem)
        if problem != self.store.config().problem:
            raise ContractViolation("research record belongs to another problem")
        return problem

    def _implementation(
        self, implementation_id: str, problem_id: str
    ) -> Implementation:
        implementation = self.store.get(
            "implementations", implementation_id, Implementation
        )
        if implementation.idea_id is None:
            config = self.store.config()
            if config.problem.id != problem_id or not any(
                s.artifact == implementation.artifact
                for s in config.research_inputs.seeds
            ):
                raise ContractViolation("implementation has no matching seed")
            return implementation
        idea = self.store.get("ideas", implementation.idea_id, Idea)
        if idea.problem_id != problem_id:
            raise ContractViolation("implementation belongs to another problem")
        return implementation

    def _candidate_owner(self, candidate_id: str, problem_id: str) -> None:
        if self.store.contains("candidates", candidate_id):
            candidate = self.store.get("candidates", candidate_id, Candidate)
            if candidate.problem_id != problem_id:
                raise ContractViolation("candidate belongs to another problem")
            return
        # A draft candidate's ID is already bound on its Implementation.
        for item in self.store.records_for_candidate(
            "implementations", candidate_id, Implementation
        ):
            self._implementation(item.id, problem_id)
            return
        if self.store.records_for_candidate("failures", candidate_id, FailureRecord):
            return
        raise ContractViolation("missing candidate or draft implementation")

    def _evaluation(self, evaluation_id: str, problem_id: str) -> Evaluation:
        evaluation = self.store.get("evaluations", evaluation_id, Evaluation)
        if evaluation.problem_id != problem_id:
            raise ContractViolation("evaluation belongs to another problem")
        self._candidate_owner(evaluation.candidate_id, problem_id)
        if not any(
            item.candidate_id == evaluation.candidate_id
            and item.artifact.content_digest() == evaluation.artifact_digest
            for item in self.store.records_for_candidate(
                "implementations", evaluation.candidate_id, Implementation
            )
        ):
            raise ContractViolation("evaluation has no matching implementation")
        cost = self.store.get("cost_events", evaluation.cost_event_id, CostEvent)
        trace = self.store.get("traces", evaluation.trace_ref, TraceRecord)
        if (
            cost.stage != "evaluator"
            or cost.owner_id != evaluation.candidate_id
            or trace.candidate_id != evaluation.candidate_id
            or trace.operation_id != cost.operation_id
        ):
            raise ContractViolation("evaluation receipt ownership mismatch")
        return evaluation

    def _evidence(self, ref: EvidenceRef, problem_id: str) -> None:
        kind, model = _EVIDENCE[ref.kind]
        record = self.store.get(kind, ref.record_id, model)
        if isinstance(record, Idea):
            if record.problem_id != problem_id:
                raise ContractViolation("idea evidence belongs to another problem")
        elif isinstance(record, Implementation):
            self._implementation(record.id, problem_id)
        elif isinstance(record, Evaluation):
            self._evaluation(record.id, problem_id)
            if ref.metric is not None and ref.metric not in {
                metric.name for metric in record.metrics
            }:
                raise ContractViolation("evidence references an unknown metric")
        elif isinstance(record, (Feedback, TraceRecord)):
            self._candidate_owner(record.candidate_id, problem_id)

    def _validate(self, record: Record, *, admission: bool) -> None:
        if isinstance(record, ExperimentRun):
            self._run(record)
            return
        if not isinstance(record, (ExperimentSpec, ExperimentReport)):
            raise ContractViolation("unsupported experiment record")
        problem = self._problem(record.problem_id)
        for event_id in record.cost_event_ids:
            self.store.get("cost_events", event_id, CostEvent)
        if isinstance(record, ExperimentSpec):
            self._spec(record, problem, admission=admission)
        else:
            self._report(record)

    def _spec(self, spec: ExperimentSpec, problem: Problem, *, admission: bool) -> None:
        task = self.task_spec
        if task is None:
            if self.registry is None:
                raise ContractViolation("no task specification is available")
            task = self.registry.get(problem.task_type)
        if task.name != problem.task_type:
            raise ContractViolation("task specification belongs to another task")
        if (
            spec.conditions.evaluator_id != task.evaluator_id
            or spec.conditions.evaluator_version != task.evaluator_version
            or spec.conditions.fidelity not in task.supported_fidelities
        ):
            raise ContractViolation(
                "experiment uses an unregistered evaluator/fidelity"
            )
        if admission and spec.authority == "official":
            if spec.conditions not in self.official_conditions:
                raise ContractViolation(
                    "official experiment protocol is not allowlisted"
                )
        for arm in spec.arms:
            implementation = self._implementation(arm.implementation_id, problem.id)
            if (
                arm.role == "target"
                and implementation.candidate_id != spec.candidate_id
            ):
                raise ContractViolation("target arm belongs to another candidate")
        known_insights: set[str] = set()
        for feedback in self.store.records("feedbacks", Feedback):
            self._candidate_owner(feedback.candidate_id, problem.id)
            known_insights.update(insight.id for insight in feedback.insights)
        if not set(spec.rationale_insight_ids) <= known_insights:
            raise ContractViolation("experiment references an unknown problem insight")

    def _run(self, run: ExperimentRun) -> None:
        spec = self.store.get("experiment_specs", run.experiment_id, ExperimentSpec)
        self._problem(spec.problem_id)
        for event_id in run.cost_event_ids:
            self.store.get("cost_events", event_id, CostEvent)
        for other in self.store.records("experiment_runs", ExperimentRun):
            if (
                other.id != run.id
                and other.experiment_id == run.experiment_id
                and other.replicate_index == run.replicate_index
            ):
                raise ContractViolation("experiment attempt already has a receipt")
        implementations = tuple(
            self._implementation(arm.implementation_id, spec.problem_id)
            for arm in spec.arms
        )
        measured: set[str] = set()
        for evaluation_id in run.evaluation_ids:
            evaluation = self._evaluation(evaluation_id, spec.problem_id)
            validate_measurement(evaluation, spec.conditions)
            matches = {
                item.id
                for item in implementations
                if item.candidate_id == evaluation.candidate_id
                and item.artifact.content_digest() == evaluation.artifact_digest
            }
            if not matches:
                raise ContractViolation("evaluation does not measure an experiment arm")
            measured.update(matches)
        if run.status == "completed" and measured != {i.id for i in implementations}:
            raise ContractViolation("completed experiment has unmeasured arms")
        owners = {item.candidate_id for item in implementations}
        failure_traces = {
            failure.trace_ref
            for failure in self.store.records("failures", FailureRecord)
        }
        for trace_id in run.failure_trace_refs:
            trace = self.store.get("traces", trace_id, TraceRecord)
            if trace.candidate_id not in owners or trace_id not in failure_traces:
                raise ContractViolation("failure trace belongs to another experiment")

    def _report(self, report: ExperimentReport) -> None:
        evaluations: set[str] = set()
        official_targets: set[str] = set()
        for run_id in report.experiment_run_ids:
            run = self.store.get("experiment_runs", run_id, ExperimentRun)
            spec = self.store.get("experiment_specs", run.experiment_id, ExperimentSpec)
            if (
                spec.problem_id != report.problem_id
                or spec.candidate_id != report.candidate_id
            ):
                raise ContractViolation("report experiment has a different owner")
            evaluations.update(run.evaluation_ids)
            if spec.authority == "official":
                target = next(arm for arm in spec.arms if arm.role == "target")
                implementation = self._implementation(
                    target.implementation_id, report.problem_id
                )
                for evaluation_id in run.evaluation_ids:
                    ev = self._evaluation(evaluation_id, report.problem_id)
                    if ev.candidate_id == report.candidate_id and (
                        ev.artifact_digest == implementation.artifact.content_digest()
                    ):
                        official_targets.add(ev.id)
        if report.official_evaluation_id is not None:
            if report.official_evaluation_id not in official_targets:
                raise ContractViolation(
                    "primary evaluation must measure official target"
                )
        for finding in report.findings:
            for ref in finding.evidence_refs:
                self._evidence(ref, report.problem_id)
                if ref.kind == "evaluation" and ref.record_id not in evaluations:
                    raise ContractViolation("report cites an experiment it did not run")
