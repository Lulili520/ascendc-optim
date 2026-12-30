"""Assemble an OpenRSI experiment with native AscendC components."""

from contextlib import closing
from dataclasses import dataclass

from open_science.ascendc.contract import (
    DEFAULT_EVAL_LIMIT,
    MAX_ATTEMPTS,
    MAX_COMPILE_REPAIRS,
    PLANNING_ROUNDS,
)
from open_science.ascendc.evaluator import DeviceEvaluator
from open_science.cannbot.execute import AscendExec
from open_science.cannbot.idea import AscendIdea
from open_science.core.contracts import Candidate, RunConfig
from open_science.core.protocols.components import (
    BaseInitializer,
    EvolveModule,
    ExecModule,
    IdeaModule,
)
from open_science.core.protocols.workflow import WorkflowBinding
from open_science.core.rules.composition import validate_components
from open_science.core.schemas.search_control import SearchOperationReceipt
from open_science.engine.evaluation.baseline import ensure_seed_baseline
from open_science.engine.evaluation.registry import TaskTypeRegistry
from open_science.engine.orchestrator import create_run, execute
from open_science.engine.storage.result_store import ResultStore
from open_science.operator_rsi.evolve import AscendEvolve, timing
from open_science.reporting.summary import publish

from .workflow import AscendWorkflow


@dataclass(frozen=True)
class Components:
    idea: IdeaModule
    execution: ExecModule
    evolve: EvolveModule
    registry: TaskTypeRegistry
    workflow: WorkflowBinding
    # Explicit host override; ``None`` selects the method's initializer() or the
    # zero-cost DefaultInitializer wrapping evolve.bootstrap_search.
    initializer: BaseInitializer | None = None

    def mode(self, task_type: str) -> str:
        modes = {c.mode for c in (self.idea, self.execution, self.evolve)}
        modes.add(self.registry.evaluator(task_type).mode)
        return next(iter(modes)) if len(modes) == 1 else "mixed"


def assemble(backend, settings):
    """Bind the OpenRSI lifecycle directly to one AscendC experiment."""
    components = Components(
        idea=AscendIdea(backend),
        execution=AscendExec(backend),
        evolve=AscendEvolve(backend),
        registry=TaskTypeRegistry(DeviceEvaluator(backend)),
        workflow=WorkflowBinding(
            name=settings.controller,
            config_digest=settings.content_digest(),
            controller=AscendWorkflow(
                rounds=getattr(
                    getattr(backend, "agent_state", None), "rounds", PLANNING_ROUNDS
                ),
                max_repairs=MAX_COMPILE_REPAIRS,
                verify=getattr(backend, "frozen", None) is not None,
            ),
        ),
    )
    validate_components(components)
    return components


def run(
    backend, *, resume=False, steps=None, baseline=False, eval_limit=DEFAULT_EVAL_LIMIT
):
    if eval_limit < 1 or (steps is not None and steps < 1):
        raise ValueError("evaluation limit and number of steps must be positive")
    root = backend.root
    seed = backend.seed
    config = RunConfig(
        seed=1234,
        problem=backend.problem,
        max_rounds=MAX_ATTEMPTS,
        budget={"eval_units": eval_limit},
        research_inputs={
            "seeds": (
                {
                    "seed_id": "baseline",
                    "artifact": seed,
                    "provenance": {"kind": "benchmark", "locator": seed.repo_ref},
                },
            )
        },
    )
    components = assemble(backend, config.workflow)
    state = root / "rsi"
    if not resume and state.exists():
        raise FileExistsError(f"run exists: {root}")
    handle = (
        ResultStore(state)
        if resume
        else create_run(state, config, components=components)
    )
    with closing(handle) as store:
        if resume:
            if store.config() != config or store.meta("manifest")[
                "task_spec"
            ] != components.registry.get("codebase_extension").model_dump(mode="json"):
                raise ValueError(
                    "resume requires the original task, backend and budget"
                )
        else:
            with store.transaction():
                store.set_meta("launch", {"settings": {"evaluate_seed": True}})
        ensure_seed_baseline(store, components.registry)
        if not baseline:
            execute(store, components=components, steps=steps)
        checkpoint = store.checkpoint()
        candidates = store.records("candidates", Candidate)
        if not candidates:
            raise RuntimeError(checkpoint.stop_reason or "baseline unavailable")
        spec = components.registry.get("codebase_extension")
        durations = {c.candidate_id: timing(c, spec) for c in candidates}
        best = min(
            (c for c in candidates if c.evaluation.artifacts["accepted"]),
            key=lambda c: durations[c.candidate_id],
        )
        operations = store.records("search_operations", SearchOperationReceipt)
    return publish(backend, checkpoint, candidates, best, durations, operations)
