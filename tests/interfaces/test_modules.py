"""Check the public entry point and module boundaries without an NPU or a model."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from open_science import PROJECT
from open_science.cli import entrypoint
from open_science.core.files import read, save
from open_science.operator_rsi import session


@pytest.mark.parametrize(
    ("imports", "forbidden"),
    [
        (
            ("harness.runner", "harness.claude"),
            {"cannbot", "agent_rsi", "model_rsi", "operator_rsi", "openrsi"},
        ),
        (
            ("cannbot.workflow", "cannbot.stages"),
            {"agent_rsi", "model_rsi", "operator_rsi", "openrsi"},
        ),
        (("operator_rsi.pool",), {"agent_rsi", "model_rsi", "openrsi"}),
        (
            ("engine.orchestrator", "core.contracts"),
            {
                "cannbot",
                "harness",
                "agent_rsi",
                "model_rsi",
                "ascendc",
                "cannbench",
                "operator_rsi",
                "reporting",
                "cli",
            },
        ),
        (
            ("cannbench.catalog", "reporting.knowledge", "reporting.summary"),
            {
                "cannbot",
                "harness",
                "agent_rsi",
                "model_rsi",
                "ascendc",
                "operator_rsi",
                "engine",
                "cli",
            },
        ),
        (
            ("ascendc.live", "ascendc.runtime", "ascendc.evaluator"),
            {"cannbot", "harness", "agent_rsi", "model_rsi", "operator_rsi", "cli"},
        ),
        (
            ("operator_rsi.batch", "operator_rsi.study", "operator_rsi.workflow"),
            {"cannbot", "harness", "agent_rsi", "model_rsi", "ascendc", "cli"},
        ),
    ],
)
def test_independent_imports(imports, forbidden):
    code = """
import importlib, json, sys
sys.path.insert(0, "src")
for name in sys.argv[1:]:
    importlib.import_module("open_science." + name)
print(json.dumps([m.split(".")[1] for m in sys.modules if m.startswith("open_science.")]))
"""
    loaded = subprocess.check_output(
        [sys.executable, "-B", "-c", code, *imports], cwd=PROJECT
    )
    assert not forbidden.intersection(json.loads(loaded))


def test_aliases_order_and_duplicates(capsys):
    entrypoint(["batch", "swi_glu", "EXP", "--dry-run"])
    planned = json.loads(capsys.readouterr().out)
    assert [r["operator"] for r in planned["tasks"]] == ["SwiGlu", "Exp"]
    with pytest.raises(SystemExit, match="重复选择算子 SwiGlu"):
        entrypoint(["plan", "SwiGlu", "swi_glu"])


def test_cli_routing_and_required_options(capsys):
    with pytest.raises(SystemExit) as help_exit:
        entrypoint(["--help"])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert all(s in help_text for s in ("单算子实验", "批量和对照实验", "结果分析"))
    for args in (["plan", "Exp", "--all"], ["batch", "--dry-run"], ["batch", "Exp"]):
        with pytest.raises(SystemExit) as err:
            entrypoint(args)
        assert err.value.code == 2


def test_resume_keeps_frozen_batch_settings(monkeypatch, tmp_path):
    device = SimpleNamespace(host="offline")
    calls = []

    def fake_backend(root, project, name, case, target, **settings):
        assert target is device and project == PROJECT
        calls.append((name, case, settings))

    monkeypatch.setattr(session, "Live", fake_backend)
    monkeypatch.setattr(session, "run", lambda backend, **kwargs: kwargs)
    root = tmp_path / "Exp"
    task = dict(operator="Exp", case=12, provider="aoa")
    bound = session.Session(device, eval_limit=4, steps=1)
    result = bound.batch_task(root, task, False, baseline=True)
    settings = read(root / "task.json")
    assert settings["provider"] == "aoa" and result["baseline"]
    resumed = session.resume_run(device, root, steps=2)
    assert resumed == dict(eval_limit=4, steps=2, resume=True, baseline=True)
    assert calls[-1][2]["provider"] == "aoa"
    with pytest.raises(ValueError, match="changed run settings"):
        bound.batch_task(root, dict(task, case=13), True, baseline=True)
    assert len(calls) == 2 and read(root / "task.json") == settings


def test_failed_save_preserves_previous_checkpoint(tmp_path):
    path = tmp_path / "progress.json"
    save(path, {"value": 1})
    with pytest.raises(ValueError):
        save(path, {"value": float("nan")})
    assert read(path) == {"value": 1}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("baseline", [True, False])
def test_operator_shorthand_uses_openrsi(monkeypatch, baseline):
    from open_science.cli import commands

    calls = []
    monkeypatch.setattr(commands, "single", calls.append)
    monkeypatch.setattr(commands, "batch", calls.append)
    flags = ["--baseline"] if baseline else []
    entrypoint(["Exp", "--case", "12", "--host", "npu", "--source", "aoa", *flags])
    single = calls.pop()
    assert single.command == ("baseline" if baseline else "run")
    assert (single.operator, single.case, single.source, single.host) == (
        "Exp",
        12,
        "aoa",
        "npu",
    )
    entrypoint(["Exp", "SwiGlu", *flags])
    batch = calls.pop()
    assert batch.command == "batch" and batch.baseline == baseline
    assert batch.operators == ["Exp", "SwiGlu"] and batch.case == (
        1 if baseline else None
    )
    assert batch.output.parent == PROJECT / "runs/ascendc"


def test_shell_shorthand_matches_explicit_batch():
    def preview(*args):
        return json.loads(
            subprocess.check_output(
                [str(PROJECT / "cannbench.sh"), *args, "--dry-run"],
                env={**os.environ, "ASCEND_RSI_PYTHON": sys.executable},
            )
        )

    assert preview("Exp", "SwiGlu") == preview("batch", "Exp", "SwiGlu")
