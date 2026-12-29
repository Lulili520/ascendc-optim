"""One metered source scan, followed by a zero-cost handoff of the sealed plan."""

from open_science.ascendc import contract, workspace
from open_science.ascendc.contract import fingerprint
from open_science.ascendc.patches import replay
from open_science.ascendc.performance_context import planning_context
from open_science.cannbot import workflow as cannbot
from open_science.cannbot.stages import agent, generation_hints
from open_science.core.contracts import Contract, IdeaBatch, IdeaDraft, ResourceUsage
from open_science.core.files import read, save
from open_science.core.protocols.components import (
    BaseSearchOperationHandler,
    IdeaModule,
)
from open_science.core.protocols.errors import ComponentError
from open_science.core.schemas.search_control import SearchOperationEffect
from open_science.knowledge.memory import checks

from . import bottleneck, drafts, exploration, reflection, search


class PlanRequest(Contract):
    version: int
    repairs: int
    replans: int


class PlanReceipt(Contract):
    repair: int = 0
    plan_id: str | None
    version: int
    kinds: list[str]
    invalid: bool = False
    proposal_id: str | None = None
    diagnosis_id: str | None = None


class Scan(BaseSearchOperationHandler):
    kind = "ascend.plan"
    version = "1"
    parameter_model = PlanRequest
    result_model = PlanReceipt
    token_usage_bounded = llm_calls_bounded = False

    def __init__(self, backend):
        self.backend = backend
        self.mode = backend.mode

    def execute(self, operation, parameters, request, *, context):
        (parent,) = (
            c
            for c in request.search.candidates
            if c.candidate_id in operation.source_ids
        )
        planner = self.backend.plan if self.mode == "mock" else self.plan
        try:
            plan, usage = planner(parent, parameters, context)
        except Exception as exc:
            if self.mode == "real":
                reflection.record_error(
                    self.backend, context.round_index, "planning", exc
                )
            raise
        return SearchOperationEffect(
            payload=dict(plan, repair=parameters.repairs), usage=usage
        )

    def recover(self, context):
        return self.backend.recover_action(context, SearchOperationEffect)

    def plan(self, parent, parameters, context):
        session = self.backend
        n, v = context.round_index, parameters.version
        folder = session.folder(n)
        contract.write(folder / "hardware" / "device_0.json", session.hardware)
        source = folder / f"{session.name}_{v}"
        previous = session.folder(n - 1)
        invalid = False
        proposal = None
        tried = set()
        used = ResourceUsage()
        plan = dict(
            parent_id=parent.candidate_id,
            version=v,
            repair=parameters.repairs,
            source=parent.evaluation.artifacts["source_fingerprint"],
        )
        if v != parent.evaluation.artifacts["version"]:
            raise ValueError("version and selected parent disagree")
        if session.frozen:
            plan.update(summary="Independent verification of frozen patch", kinds=[])
        else:
            if (
                replay(session.starter, parent.implementation.artifact, source)
                != plan["source"]
            ):
                raise ValueError("cannot reconstruct parent")
            contract.write(source / "cannbench.json", session.meta)
            save(
                source / "workspace.json",
                dict(
                    operator=session.name,
                    version=v,
                    vendor="direct_" + session.row["function"],
                    source_fingerprint=plan["source"],
                    status="PREPARED",
                    source_project=str(session.starter),
                ),
            )
            if parameters.repairs:
                if cannbot.active(session):
                    base = read(previous / "cannbot/baseline.json")
                    if (
                        base["parent"] != plan["source"]
                        or base["operator"] != session.name
                    ):
                        raise ValueError("CANNBot compile repair parent changed")
                    cannbot.Attempt(folder).begin(base)
                old = session.read_plan(read(previous / "action.json")["plan_id"])
                plan["experiment"] = old["experiment"]
                proposal = old.get("proposal")
                if proposal:
                    save(source / "strategy/proposal.json", proposal)
                for key in ("strategy", "planning"):
                    save(source / f"strategy/{key}.json", old[key])
            else:
                # Keep the input contract separate from verified timing facts.
                data = read(session.root / "inputs" / f"{v}.json")
                save(source / "precision/precision.json", data)
                if (contract.load_json(previous / "failure.json") or {}).get(
                    "feedback"
                ):
                    save(
                        folder
                        / "optimization_runs"
                        / f"{session.name}.replan-feedback.json",
                        read(previous / "failure.json")["feedback"],
                    )
                # Give the planner only the designs attempted on this parent.
                attempts = []
                for index in range(n):
                    old = read(session.folder(index) / "action.json")
                    if old["version"] != v or old.get("repair"):
                        continue
                    token = old["plan_id"]
                    past = session.read_plan(token) if token else None
                    if past:
                        tried.add(search.design_key(past))
                    attempts.append(past["summary"][:500] if past else None)
                history = reflection.history(session, n)
                facts = planning_context(session, plan["source"], n)
                if cannbot.active(session):
                    cannbot.Attempt(folder).begin(
                        cannbot.baseline(
                            session.name, plan["source"], facts["current_best"]
                        )
                    )
                report = bottleneck.analyze(
                    session.name, facts, history, session.hardware
                )
                root = (
                    session.agent_state.root if session.agent_state else contract.ROOT
                )
                taxonomy = read(root / "knowledge/optimization/taxonomy.json")
                report["priorities"]["routes"] = [
                    dict(
                        topic=h["topic"],
                        category=category,
                        options=taxonomy["routes"][category],
                    )
                    for h in report["hypotheses"]
                    if (category := taxonomy["signals"].get(h["topic"]))
                ]
                memory = (getattr(session, "inherit", None) or {}).get("memory", [])
                tried.update(
                    r["design"]
                    for r in memory
                    if r["parent"] == plan["source"] and r["confirmed"]
                )
                if memory:
                    report["priorities"]["prior_generations"] = search.prior_notes(
                        memory, plan["source"]
                    )
                exploration.enrich(session, folder, source, v, report, facts, history)
                action = dict(
                    stage="planning",
                    diagnosis=report,
                    agent_state=session.agent_state,
                    family=session.row["family"],
                    reflections=history,
                    previous_designs=attempts,
                    performance_context=facts,
                    project=source,
                    version=v,
                    checks=checks(session.knowledge, plan["source"]),
                )
                if session.agent_state:
                    hints = generation_hints(session.name, action)
                    action["generation_hints"] = hints
                    report["retrieved"] = [r["id"] for r in hints["lessons"]] + [
                        r["key"]
                        for r in hints["observations"]
                        + hints.get("strategy_evidence", [])
                    ]
                save(folder / "bottleneck.json", report)
                plan["diagnosis_id"] = contract.digest(report)
                used = drafts.recover(session, n, source, plan["source"], action)
                if used is None:
                    used = agent(folder, session.name, action)
                if critic := report["priorities"].get("critic"):
                    used = ResourceUsage(
                        tokens=used.tokens + critic["tokens"],
                        llm_calls=used.llm_calls + 1,
                    )
            for retry in range(2):
                if (
                    fingerprint(source) != plan["source"]
                    or contract.digest(contract.read(source / "cannbench.json"))
                    != session.measurement
                ):
                    raise ComponentError("modified parent", usage=used)
                errors = []
                if not parameters.repairs:
                    try:
                        proposal = drafts.project(
                            source,
                            session.panel_cases if session.fixed else [session.case],
                            bool(session.agent_state),
                        )
                        if (
                            session.agent_state
                            and proposal["version"] != 3
                            and not (folder / "recovery.json").exists()
                        ):
                            raise ValueError(
                                "new generation requires proposal version 3"
                            )
                    except (ValueError, TypeError, KeyError) as exc:
                        errors = [f"invalid proposal.json: {exc}"]
                if not errors and not workspace.strategy_ok(source):
                    errors = drafts.diagnostics(source)
                if not errors:
                    strategy = workspace.strategy_value(source)
                    if strategy is None:
                        break
                    candidate = dict(
                        plan,
                        strategy={"strategy": strategy},
                        planning=read(source / "strategy/planning.json"),
                        summary=" ".join(strategy["reasoning"]),
                        kinds=strategy["kinds"],
                    )
                    try:
                        if (
                            proposal
                            and not parameters.repairs
                            and search.design_key(candidate) in tried
                        ):
                            raise ValueError(
                                "same parent and identical implementation already attempted"
                            )
                        layout = candidate["planning"]
                        engine = layout.get("engine")
                        if engine in ("aic", "aiv"):
                            cores = session.hardware.get("compute", {}).get(
                                engine + "_core_count"
                            )
                            if (
                                cores is not None
                                and layout.get("available_cores") != cores
                            ):
                                raise ValueError(
                                    f"{engine} available_cores must match probe {cores}"
                                )
                        if proposal and proposal["version"] == 3:
                            candidate["optimization"] = proposal["design"][
                                "optimization"
                            ]
                        if proposal and "continue_from" in proposal:
                            offer = (
                                old.get("branch")
                                if parameters.repairs
                                else report["priorities"].get("branch")
                            )
                            if (
                                not offer
                                or offer["attempt"] != proposal["continue_from"]
                                or not set(offer["targets"]) <= set(strategy["targets"])
                            ):
                                raise ValueError(
                                    "branch must match the offered patch and cover all inherited targets"
                                )
                            candidate["branch"] = offer
                        if parameters.repairs:
                            if "probe_case" in old:
                                candidate["probe_case"] = old["probe_case"]
                        elif session.fixed and session.agent_state:
                            probe = (
                                exploration.probe_case(report, candidate)
                                if sum(not r.get("repair") for r in history)
                                < getattr(
                                    session.agent_state,
                                    "rounds",
                                    contract.PLANNING_ROUNDS,
                                )
                                - 1
                                else None
                            )
                            if probe is not None:
                                candidate["probe_case"] = probe
                        reflection.design(session, folder, candidate)
                    except (ValueError, KeyError, TypeError, AttributeError) as exc:
                        errors = [f"invalid experiment: {exc}"]
                    else:
                        plan = candidate
                        break
                proposal = None
                archive = folder / "validation" / str(retry)
                save(archive / "errors.json", errors)
                if parameters.repairs or not session.fixed:
                    raise ComponentError(
                        "invalid AscendC strategy: " + " ".join(errors), usage=used
                    )
                if (source / "strategy").exists():
                    (source / "strategy").rename(archive / "strategy")
                log = folder / "optimization_runs/planning.jsonl"
                if log.exists():
                    log.rename(archive / log.name)
                if retry:
                    invalid = True
                    save(
                        folder / "failure.json",
                        dict(
                            failure="planning_invalid",
                            detail=dict(
                                failure_type="validation", reason=" ".join(errors)
                            ),
                            feedback=errors,
                        ),
                    )
                    break
                action["validation_feedback"] = errors
                extra = agent(folder, session.name, action)
                used = ResourceUsage(
                    tokens=used.tokens + extra.tokens,
                    llm_calls=used.llm_calls + extra.llm_calls,
                )
        token = None
        if proposal:
            plan["proposal"] = proposal
            save(folder / "proposal.json", proposal)
        if "summary" in plan:
            token = contract.digest(plan)
            save(session.root / "plans" / (token + ".json"), plan)
        result = dict(
            plan_id=token,
            version=v,
            repair=parameters.repairs,
            kinds=plan.get("kinds", []),
        )
        if "diagnosis_id" in plan:
            result["diagnosis_id"] = plan["diagnosis_id"]
        if proposal:
            result["proposal_id"] = contract.digest(proposal)
        if invalid:
            result["invalid"] = True
        if cannbot.active(session):
            cannbot.Attempt(folder).seal(result)
        save(folder / "action.json", result)
        if token is None:
            reflection.reflect(
                session, n, "planning_invalid" if invalid else "no_strategy"
            )
        save(
            session.cache(context),
            SearchOperationEffect(payload=result, usage=used).model_dump(mode="json"),
        )
        return result, used


class AscendIdea(IdeaModule):
    replay_safe = True

    def __init__(self, backend):
        self.scan = Scan(backend)
        self.mode = backend.mode

    def operation_handlers(self):
        return (self.scan,)

    def generate(self, problem, steering, *, context=None):
        # Scan already consumed the verified context. Pass only the sealed plan ID.
        plan_id = steering.improvement_context.request.goal
        plan = self.scan.backend.read_plan(plan_id)
        return IdeaBatch(
            ideas=(
                IdeaDraft(
                    idea_sketch=plan["summary"][:4096],
                    implementation_instructions=plan_id,
                ),
            ),
            usage=ResourceUsage(),
        )
