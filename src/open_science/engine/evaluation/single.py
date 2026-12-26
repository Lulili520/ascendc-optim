"""Idea realization, measured verification, and evidence-grounded baseline analysis."""

from __future__ import annotations

import platform

from open_science.core.contracts import (
    ArtifactDraft,
    Attempt,
    CostEvent,
    Evaluation,
    EvidenceRef,
    ExperimentArm,
    ExperimentConditions,
    ExperimentReport,
    ExperimentResult,
    ExperimentRun,
    ExperimentSpec,
    FailureRecord,
    Feedback,
    Finding,
    Implementation,
    Insight,
    InsightRef,
    NextStep,
    OperatorCall,
    TraceRecord,
    digest,
)
from open_science.core.protocols.components import (
    ExecModule,
    OperationContext,
)
from open_science.core.protocols.errors import ComponentError
from open_science.core.rules.invariants import is_valid
from open_science.engine.evaluation.gateway import EvaluationGateway
from open_science.engine.evaluation.resources import ExperimentRuntime
from open_science.engine.rounds.execution_api import ExecInput, implement_artifact
from open_science.engine.storage.research_service import ResearchService


class SingleEvaluationExperiment(ExecModule):
    """Run one implementation and its evaluation as a single experiment."""

    def conduct_experiment(
        self,
        request: ExecInput,
        runtime: ExperimentRuntime,
        *,
        context: OperationContext | None = None,
    ) -> ExperimentResult:
        return conduct_experiment(request, self, runtime, context=context)


def conduct_experiment(
    request: ExecInput,
    component: ExecModule,
    runtime: ExperimentRuntime,
    *,
    context: OperationContext | None,
    attempt: int = 0,
) -> ExperimentResult:
    store, registry, journal = runtime.store, runtime.registry, runtime.journal
    context = context or OperationContext()
    cid, problem, idea = runtime.candidate_id, request.problem, request.idea
    task = registry.get(problem.task_type)
    evaluator = registry.evaluator(problem.task_type)
    store.put("problems", problem.id, problem)
    store.put("ideas", idea.id, idea)
    implementation = None
    evaluations: tuple[Evaluation, ...] = ()
    failure = None
    stage_costs: list[str] = []
    try:
        draft = journal.invoke(
            component,
            context,
            request.model_dump(mode="json"),
            ArtifactDraft,
            lambda: implement_artifact(request, component, context=context),
        )
    except ComponentError as exc:
        if exc.fatal:
            raise
        cost = CostEvent(
            operation_id=context.operation_id,
            stage="execution",
            owner_id=cid,
            producer=component.producer(),
            **exc.usage.model_dump(),
        )
        store.put("cost_events", cost.id, cost)
        stage_costs.append(cost.id)
        trace = TraceRecord(
            operation_id=context.operation_id,
            candidate_id=cid,
            message=str(exc),
            details=exc.details,
            producer=component.producer(),
        )
        store.put("traces", trace.id, trace)
        failure = FailureRecord(
            candidate_id=cid,
            stage="execution",
            reason=str(exc),
            trace_ref=trace.id,
            attempt=attempt,
        )
    else:
        implementation = Implementation(
            candidate_id=cid,
            idea_id=idea.id,
            artifact=draft.artifact,
            operator_trace=(OperatorCall(operator_id="implement"),),
        )
        store.put("implementations", implementation.id, implementation)
        cost = CostEvent(
            operation_id=context.operation_id,
            stage="execution",
            owner_id=cid,
            producer=component.producer(),
            **draft.usage.model_dump(),
        )
        store.put("cost_events", cost.id, cost)
        stage_costs.append(cost.id)
        eval_cost = CostEvent(
            operation_id=runtime.evaluation_context.operation_id,
            stage="evaluator",
            owner_id=cid,
            producer=evaluator.producer(),
            **evaluator.usage_bound.model_dump(),
        )
        try:
            evaluation = EvaluationGateway(registry, store, journal).evaluate(
                problem,
                implementation,
                fidelity=task.terminal_fidelity,
                event=eval_cost,
                context=runtime.evaluation_context,
            )
            evaluations = (evaluation,)
            stage_costs.append(evaluation.cost_event_id)
        except ComponentError as exc:
            if exc.fatal:
                raise
            trace = next(
                t
                for t in store.records("traces", TraceRecord)
                if t.operation_id == eval_cost.operation_id
            )
            recorded = next(
                (
                    event
                    for event in store.cost_events_for(cid)
                    if event.operation_id == eval_cost.operation_id
                ),
                None,
            )
            if recorded is not None:
                stage_costs.append(recorded.id)
            failure = FailureRecord(
                candidate_id=cid,
                stage="evaluator",
                reason=str(exc),
                trace_ref=trace.id,
                attempt=attempt,
            )
    if failure is not None:
        store.put("failures", failure.id, failure)

    experiments: tuple[ExperimentSpec, ...] = ()
    runs: tuple[ExperimentRun, ...] = ()
    report = None
    feedbacks: tuple[Feedback, ...] = ()
    if implementation is not None:
        conditions = ExperimentConditions(
            evaluator_id=task.evaluator_id,
            evaluator_version=task.evaluator_version,
            fidelity=evaluations[0].fidelity_level
            if evaluations
            else task.terminal_fidelity,
            instance_set_digest=evaluations[0].instance_set_digest
            if evaluations
            else "unmeasured",
            split="configured",
            environment_digest=digest(
                {"platform": platform.platform(), "python": platform.python_version()}
            ),
            protocol_digest=digest(task.model_dump(mode="json")),
            seeds=(context.seed,),
        )
        spec = ExperimentSpec(
            problem_id=problem.id,
            candidate_id=cid,
            question="Verify the frozen idea with the registered task evaluator.",
            purpose="verify",
            authority="official"
            if evaluations and evaluations[0].fidelity_level == task.terminal_fidelity
            else "diagnostic",
            conditions=conditions,
            arms=(
                ExperimentArm(
                    name="current", role="target", implementation_id=implementation.id
                ),
            ),
        )
        service = ResearchService(store, registry, official_conditions=(conditions,))
        service.save(spec)
        run = ExperimentRun(
            experiment_id=spec.id,
            replicate_index=attempt,
            status="completed" if evaluations else "infra_error",
            evaluation_ids=tuple(ev.id for ev in evaluations),
            failure_trace_refs=(failure.trace_ref,) if failure else (),
            cost_event_ids=tuple(ev.cost_event_id for ev in evaluations),
        )
        service.save(run)
        experiments, runs = (spec,), (run,)
        if evaluations:
            ev = evaluations[0]
            valid = is_valid(ev, task)
            failed_checks = tuple(
                flag.name for flag in ev.validity_flags if not flag.passed
            )
            measurement = ", ".join(
                f"{metric.name}={metric.value}" for metric in ev.metrics
            )
            summary = f"Evaluator returned {measurement}; validity={valid}."
            if ev.mode == "mock":
                summary += " Mock measurements; no scientific execution is claimed."
            finding = Finding(
                text=summary,
                status="observed",
                evidence_refs=(EvidenceRef(kind="evaluation", record_id=ev.id),),
            )
            report = ExperimentReport(
                problem_id=problem.id,
                candidate_id=cid,
                experiment_run_ids=(run.id,),
                official_evaluation_id=ev.id if spec.authority == "official" else None,
                summary=summary,
                findings=(finding,),
                limitations=(
                    "Single evaluation; comparative and causal effects are unverified.",
                ),
            )
            service.save(report)
            insight = Insight(
                kind="limitation",
                locus="implementation" if not valid else "evaluation",
                target="artifact" if not valid else "validation",
                text=(
                    f"Resolve failed validity checks: {failed_checks}."
                    if not valid
                    else "Comparative benefit and mechanism remain unverified."
                ),
                evidence_refs=(InsightRef(kind="trace", record_id=ev.trace_ref),),
            )
            feedback = Feedback(
                candidate_id=cid,
                attribution=insight.locus,
                insights=(
                    insight,
                    Insight(
                        kind="opportunity",
                        locus=insight.locus,
                        target="validation",
                        text="Use this result to design a controlled experiment.",
                        evidence_refs=(
                            InsightRef(kind="trace", record_id=ev.trace_ref),
                        ),
                    ),
                ),
                next_steps=(
                    NextStep(
                        text="Repair failed checks before further comparison."
                        if not valid
                        else "Design a matched comparison or targeted ablation.",
                        insight_ids=(insight.id,),
                    ),
                ),
                producer=component.producer(),
            )
            store.put("feedbacks", feedback.id, feedback)
            feedbacks = (feedback,)
        elif failure is not None:
            report = ExperimentReport(
                problem_id=problem.id,
                candidate_id=cid,
                experiment_run_ids=(run.id,),
                summary="Evaluation failed; no scientific score was produced.",
                findings=(
                    Finding(
                        text=failure.reason,
                        status="observed",
                        evidence_refs=(
                            EvidenceRef(kind="trace", record_id=failure.trace_ref),
                        ),
                    ),
                ),
                limitations=("The idea's effect has not been measured.",),
            )
            service.save(report)
            insight = Insight(
                kind="limitation",
                locus="evaluation",
                target="execution",
                text="Resolve the execution failure before interpreting the idea.",
                evidence_refs=(InsightRef(kind="trace", record_id=failure.trace_ref),),
            )
            feedback = Feedback(
                candidate_id=cid,
                attribution="evaluation",
                insights=(insight,),
                next_steps=(
                    NextStep(
                        text="Investigate the failure trace and rerun validation.",
                        insight_ids=(insight.id,),
                    ),
                ),
                producer=component.producer(),
            )
            store.put("feedbacks", feedback.id, feedback)
            feedbacks = (feedback,)

    events = store.cost_events_for(cid)
    attempt_record = Attempt(
        candidate_id=cid,
        index=attempt,
        status="failed" if failure is not None else "completed",
        failure=failure,
        implementation_ids=(implementation.id,) if implementation else (),
        evaluation_ids=tuple(item.id for item in evaluations),
        cost_event_ids=tuple(stage_costs),
    )
    result = ExperimentResult(
        problem_id=problem.id,
        candidate_id=cid,
        idea_id=idea.id,
        implementations=(implementation,) if implementation else (),
        final_implementation_id=implementation.id if implementation else None,
        experiments=experiments,
        runs=runs,
        evaluations=evaluations,
        search_evaluation_id=evaluations[0].id if evaluations else None,
        official_evaluation_id=report.official_evaluation_id if report else None,
        analysis=report,
        feedbacks=feedbacks,
        attempts=(attempt_record,),
        cost_event_ids=tuple(sorted(event.id for event in events)),
    )
    return result
