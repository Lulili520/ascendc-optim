"""Materialize one frozen AscendC strategy and evaluate through OpenRSI."""

import shutil
import subprocess
import sys

from open_science.ascendc import contract, workspace
from open_science.ascendc.contract import fingerprint, sources
from open_science.ascendc.patches import diff
from open_science.cannbot.stages import agent
from open_science.core.contracts import ArtifactDraft, ResourceUsage
from open_science.core.files import read, save
from open_science.core.protocols.errors import ComponentError
from open_science.engine.evaluation.single import SingleEvaluationExperiment


def static_failure(parent, child):
    tool = (
        contract.ROOT
        / "skills/kernel-implementation/scripts/validate_implementation.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(tool),
            "--strategy",
            str(parent / "strategy/strategy.json"),
            "--implementation",
            str(child / "strategy/implementation.json"),
            "--parent",
            str(parent),
            "--project-dir",
            str(child),
            "--require-attempts",
        ],
        cwd=contract.ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return result.stdout.strip()[-1000:] if result.returncode else ""


class AscendExec(SingleEvaluationExperiment):
    token_usage_bounded = llm_calls_bounded = False

    def __init__(self, backend):
        self.backend = backend
        self.mode = backend.mode

    def implement(self, request, *, context=None):
        plan = self.backend.read_plan(request.idea.implementation_instructions)
        if (plan["parent_id"],) != request.improvement.parent_candidate_ids:
            raise ValueError("frozen plan is for a different parent")
        implementer = self.backend.implement if self.mode == "mock" else self.realize
        try:
            patch, usage = implementer(plan, context)
        except Exception as exc:
            if self.mode == "real":
                from .reflection import record_error

                record_error(
                    self.backend,
                    context.round_index,
                    "compile_fix" if plan["repair"] else "implementation",
                    exc,
                )
            raise
        return ArtifactDraft(artifact=patch, usage=usage)

    def recover(self, context):
        return self.backend.recover_action(context, ArtifactDraft)

    def realize(self, plan, context):
        session = self.backend
        i, v = context.round_index, plan["version"]
        folder = session.folder(i)
        if session.frozen:
            patch, used = session.frozen, ResourceUsage()
        else:
            parent = folder / f"{session.name}_{v}"
            child = folder / f"{session.name}_{v + 1}"
            sdk = session.device.sdk(
                session.sdk, getattr(session, "sdk_cache", session.root / "sdk")
            )
            sdk_roots = (sdk / "include", sdk / "impl")
            if not all(p.is_dir() for p in sdk_roots):
                raise ValueError("missing AscendC headers")
            if plan["repair"]:
                prev = session.folder(i - 1)
                shutil.copytree(prev / child.name, child, symlinks=True)
                sources(child)
                detail = read(prev / "failure.json")["detail"]
                action = dict(
                    stage="compile_fix", version=v + 1, project=child, parent=parent
                )
            else:
                workspace.prepare_child(parent, child, session.name)
                if "branch" in plan:
                    from .exploration import seed_child

                    seed_child(session, plan, parent, child)
                detail = None
                action = dict(
                    stage="implementation", version=v, project=parent, child=child
                )
            from .reflection import history

            action.update(
                agent_state=session.agent_state,
                family=session.row["family"],
                experiment=plan["experiment"],
                branch=plan.get("branch"),
                reflections=history(session, i),
            )
            before = fingerprint(child)
            used = agent(
                folder, session.name, action, detail=detail, sdk_roots=sdk_roots
            )
            if (
                fingerprint(parent) != plan["source"]
                or any(
                    read(parent / f"strategy/{key}.json") != plan[key]
                    for key in ["planning", "strategy"]
                )
                or contract.digest(contract.read(child / "cannbench.json"))
                != session.measurement
                or read(child / "strategy/strategy.json") != plan["strategy"]
            ):
                raise ComponentError(
                    "modified parent, frozen plan or contract", usage=used
                )
            contract.check_plugin(child, session.meta)
            if fingerprint(child) == before or not workspace.implementation_ok(
                parent, child
            ):
                reason = (
                    static_failure(parent, child)
                    or "unchanged candidate or invalid implementation"
                )
                raise ComponentError(
                    reason, usage=used, category="implementation_invalid"
                )
            if session.agent_state:
                fp = fingerprint(child)
                if (
                    fp == session.seed_fp
                    or any(row.get("source") == fp for row in history(session, i))
                    or any(
                        r["confirmed"]
                        and r["source"] == fp
                        and r["parent"] == plan["source"]
                        for r in (getattr(session, "inherit", None) or {}).get(
                            "memory", []
                        )
                    )
                ):
                    raise ComponentError(
                        "same source was already measured on this panel",
                        usage=used,
                        category="implementation_invalid",
                    )
            implementation = read(child / "strategy/implementation.json")
            if len(implementation["attempts"]) != plan["repair"] + 1:
                raise ComponentError(
                    "missing or duplicate compile fix record",
                    usage=used,
                    category="implementation_invalid",
                )
            patch = session.seed.model_copy(
                update={"diff": diff(session.starter, child)}
            )
            if not patch.diff:
                raise ComponentError(
                    "empty implementation",
                    usage=used,
                    category="implementation_invalid",
                )
        save(
            session.cache(context),
            ArtifactDraft(artifact=patch, usage=used).model_dump(mode="json"),
        )
        return patch, used
