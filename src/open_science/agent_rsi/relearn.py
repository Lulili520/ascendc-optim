"""Migrate a completed first generation without executing a model or a device."""

import shutil
import tempfile
from pathlib import Path

from open_science import PROJECT
from open_science.ascendc import contract as c
from open_science.core.files import read, save
from open_science.model_rsi.schedule import archive_rounds
from open_science.openrsi import design
from open_science.operator_rsi.audit import audit

from .adaptation import recurring
from .controller import finish
from .evolution import examples, validate
from .methods import reviewed_methods
from .state import State


def rebuild(source, dest):
    source, dest = source.resolve(), dest.resolve()
    if dest.exists() or dest.is_relative_to(source):
        raise ValueError("relearn requires a new output outside the source archive")
    old = source / "generation_000"
    manifest = read(source / "manifest.json")
    layout = design(archive_rounds(manifest))
    if (
        manifest["layout"] != layout
        or manifest["worker"] != c.device_version()
        or manifest["sources"] != c.tree_hash(PROJECT / "ports/910b2c")
        or "recovery" in manifest
    ):
        raise ValueError("incompatible generation archive")
    state = State(
        source / "initial",
        manifest["initial"],
        manifest["model"],
        rounds=layout["rounds"],
    )
    state.check()
    decision = read(old / "decision.json")
    candidate = State(old / "candidate", decision["next_candidate"], state.model)
    candidate.check()
    names = list(layout["tasks"])
    if (
        decision["evaluated"] != state.id
        or decision["accept"] is not None
        or set(decision["winners"]) != set(names)
        or read(old / "input.json")
        != dict(state=state.id, operators=names, previous=None)
    ):
        raise ValueError("invalid first generation")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp) / "experiment"
        folder = root / "generation_000"
        shutil.copytree(state.root, root / "initial")
        base = State(root / "initial", state.id, state.model, rounds=state.rounds)
        base.check()
        results = {}
        for name in names:
            src = old / "operators" / name
            result = audit(src, name, state, None, readonly=True)
            saved = read(src / "complete.json")
            result["seconds"] = saved["seconds"]
            winner = read(src / "winner.json")
            if (
                result != saved
                or result["winner"] != decision["winners"][name]
                or c.digest(winner) != result["winner"]
            ):
                raise ValueError(f"inconsistent history: {name}")
            results[name] = result
            out = folder / "operators" / name
            save(out / "complete.json", result)
            save(out / "winner.json", winner)
        rows = [r for result in results.values() for r in result["rows"]]
        proposal = read(old / "proposal.json")
        if (
            proposal["training"] != c.digest(rows)
            or proposal["candidate"] != candidate.id
            or read(old / "analysis.json")["reflections"] != rows
        ):
            raise ValueError("training archive changed")
        archived = read(old / "evolution.json")
        sample = examples(rows, recurring(rows) if "recurring" in archived else ())
        if len(archived["examples"]) != len(sample) or any(
            {k: item[k] for k in expected} != expected
            for item, expected in zip(archived["examples"], sample, strict=True)
        ):
            raise ValueError("invalid archived examples")
        lessons = validate(
            archived["response"], sample, read(state.root / "knowledge/lessons.json")
        )
        if (
            lessons != read(candidate.root / "knowledge/lessons.json")
            or c.digest(lessons) != archived["digest"]
        ):
            raise ValueError("changed archived lessons")
        methods = reviewed_methods(
            PROJECT / "memory/v4_methods.json", proposal["training"], rows
        )
        save(folder / "reviewed_methods.json", methods)
        save(folder / "evolution.json", archived)
        save(folder / "input.json", dict(state=base.id, operators=names, previous=None))
        save(
            folder / "origin.json",
            dict(
                archive=str(old),
                controller=manifest["controller"],
                candidate=candidate.id,
                training=proposal["training"],
            ),
        )
        result = finish(
            folder,
            base,
            names,
            base,
            None,
            None,
            results,
            archived_lessons=methods + lessons,
        )
        save(
            root / "manifest.json",
            dict(manifest, controller=c.tree_hash(PROJECT / "src/open_science")),
        )
        report = read(folder / "candidate/memory/strategy.json")
        root.rename(dest)
    return dict(
        output=str(dest),
        candidate=result["next_candidate"],
        status="pending_next_generation",
        rounds=result["metrics"]["rounds"],
        measured=report["measured"],
        profiles=len(report["profiles"]),
        archived_lessons=len(lessons),
        planning_methods=len(methods),
    )
