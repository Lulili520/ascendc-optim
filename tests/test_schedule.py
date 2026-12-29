"""Offline cadence and recovery tests. No model calls or GPU access."""

import json

import pytest

from open_science.ascendc.contract import digest
from open_science.cli import entrypoint, parse_args
from open_science.core.files import save
from open_science.model_rsi import schedule, state


def test_default_schedule(capsys, monkeypatch):
    monkeypatch.setattr(
        "open_science.harness.runner.default_codex_model", lambda: "test"
    )
    entrypoint(["generations", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert (plan["rounds"], plan["cycles"], plan["model_cycles"]) == (5, 2, 1)
    assert plan["total_planning_rounds"] == 600 and plan["model_after_generations"] == [
        2
    ]
    assert plan["profile"] == "cannbot-claude"
    assert plan["operator_workflow"]["name"] == "cannbot"
    assert set(plan["stage_models"].values()) == {"glm-5.4"}
    entrypoint(["generations", "--profile", "qwen38-planning", "--dry-run"])
    local = json.loads(capsys.readouterr().out)
    assert local["stage_models"]["planning"] == "Qwen3.8-27B"
    assert local["operator_workflow"] == plan["operator_workflow"]
    for count in (5, 10):
        assert (
            schedule.archive_rounds(
                dict(layout=dict(rounds=count, planning_rounds=60 * count))
            )
            == count
        )
    with pytest.raises(ValueError):
        schedule.archive_rounds(dict(layout=dict(rounds=5, planning_rounds=600)))


def test_interrupted_and_published_model(tmp_path, monkeypatch):
    work = schedule.cycle_dir(tmp_path, 2)
    roots = [tmp_path / f"generation_{n:03d}" for n in range(2)]
    for n, root in enumerate(roots):
        save(root / "decision.json", {"n": n})
    with pytest.raises(ValueError):
        schedule.model_step(tmp_path, 1, None)
    calls = []
    base = dict(config="fixture", weights=None)
    monkeypatch.setattr(state, "base_identity", lambda *a, **k: base)

    def interrupted(cmd, **kw):
        args = parse_args(cmd[3:])
        calls.append(args)
        assert (
            args.generations == roots
            and args.work == work
            and args.train
            and args.execute
        )
        if len(calls) == 1:
            assert not args.resume
            save(work / "adapter.checkpoints/latest.json", dict(step=10))
            raise RuntimeError("checkpointed")
        assert args.resume
        save(
            work / "approved/manifest.json",
            dict(
                id="test",
                archives=[
                    dict(path=str(p), decision=digest({"n": i}))
                    for i, p in enumerate(roots)
                ],
            ),
        )
        args.output.mkdir()
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            (args.output / f).write_bytes(b"fixture")
        state.publish(args.output, base=base, dataset="test", parent=None)
        raise RuntimeError("published")

    monkeypatch.setattr(schedule.subprocess, "run", interrupted)
    for message in ("checkpointed", "published"):
        with pytest.raises(RuntimeError, match=message):
            schedule.model_step(tmp_path, 2, None)
    record = schedule.model_step(tmp_path, 2, None)
    assert record["status"] == "candidate" and record == schedule.model_step(
        tmp_path, 2, None
    )
    assert len(calls) == 2
    (work / "adapter/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="incompatible"):
        schedule.model_step(tmp_path, 2, None)
