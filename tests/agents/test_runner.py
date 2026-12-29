"""Offline checks for frozen providers and scoped file transfer."""

import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from open_science.agents import runner
from open_science.agents.reflection import record_error
from open_science.core.files import read, save
from open_science.core.protocols.errors import ComponentError
from open_science.generations import evolution
from open_science.generations.state import freeze, with_profile


def test_local_profile_is_frozen_across_generations(tmp_path):
    initial = freeze(tmp_path / "initial", runner.MODEL, profile="qwen38")
    next_state = freeze(tmp_path / "candidate", runner.MODEL, initial)
    for state in (initial, next_state):
        assert runner.profile_for(state) == "qwen38"
        assert read(state.root / "policy.json")["runtime"] == runner.runtime_config()
    config = tomllib.loads(runner.local_config())
    assert config["model_context_window"] == 131072
    provider = config["model_providers"][config["model_provider"]]
    assert provider["base_url"] == "http://127.0.0.1:8000/v1"
    assert provider["http_headers"] == {"x-local-codex": "1"}
    with pytest.raises(ValueError):
        freeze(tmp_path / "wrong", "other", initial)


def test_inherited_candidate_unchanged(tmp_path):
    source = freeze(tmp_path / "src", "original")
    local = with_profile(source, tmp_path / "agent", "qwen38")
    assert source.id != local.id and runner.profile_for(source) is None
    assert local.model == runner.MODEL
    source.check()
    local.check()
    with pytest.raises(ValueError):
        runner.check_profile(None, runner.MODEL)
    with pytest.raises(ValueError):
        runner.check_profile("qwen38", "original")


def test_export_refuses_links_without_partial_writes(tmp_path):
    src = tmp_path / "a"
    src.write_text("update")
    dst = tmp_path / "destination"
    dst.write_text("original")
    bad = tmp_path / "bad"
    bad.symlink_to(dst)
    with pytest.raises(OSError):
        runner._export([(src, dst), (bad, tmp_path / "out")])
    assert dst.read_text() == "original"
    bad.unlink()
    os.link(src, bad)
    with pytest.raises(ValueError):
        runner._export([(src, dst)])
    assert dst.read_text() == "original"


@pytest.mark.parametrize("stage", ["planning", "implementation", "compile_fix"])
def test_stage_files_limits(tmp_path, monkeypatch, stage):
    monkeypatch.setattr(runner, "_writeable", lambda p, user: None)
    state = freeze(tmp_path / "base", "demo")
    parent, child = tmp_path / "Exp_0", tmp_path / "Exp_1"
    for p in (parent, child):
        (p / "op_kernel").mkdir(parents=True)
        (p / "op_kernel/kernel.cpp").write_text("original")
        (p / "op_kernel/helper.py").write_text("original")
        (p / "op_host").mkdir()
        (p / "op_host/host.cpp").write_text("original")
    action = dict(
        stage=stage,
        project=child if stage == "compile_fix" else parent,
        parent=parent,
        child=child,
    )
    path = tmp_path / "input.json"
    root = tmp_path / "worker"
    root.mkdir()
    cwd, message, outputs = runner.stage_files(
        root, None, state, action, {"project": str(action["project"])}, path, str(path)
    )
    assert str(root / "task/input.json") in message
    assert read(root / "task/input.json")["project"] == str(
        root / "task" / action["project"].name
    )
    assert cwd.is_relative_to(root)
    dest = {target for _, target in outputs}
    assert dest == (
        {parent / "strategy/proposal.json", parent / "strategy/planning.json"}
        if stage == "planning"
        else {child / "op_kernel/kernel.cpp", child / "strategy/implementation.json"}
    )


def test_config_error_never_cited(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("bwrap: No permissions to create new namespace")
    with pytest.raises(ComponentError) as error:
        runner.raise_if_config(log, "planning")
    record_error(SimpleNamespace(folder=lambda _: tmp_path), 0, "planning", error.value)
    detail = read(tmp_path / "failure.json")["detail"]
    assert detail["failure_type"] == "agent_config"
    assert evolution.examples([detail]) == []


def test_one_format_repair_and_no_repeated_call(tmp_path, monkeypatch):
    state = freeze(tmp_path / "initial", "test")
    logs = []

    def simulate(state, *, output, log, **kwargs):
        logs.append(Path(log.name).name)
        save(output, {"invalid": True} if len(logs) == 1 else {"lessons": []})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "run", simulate)
    assert evolution.propose(tmp_path, state, []) == []
    assert evolution.propose(tmp_path, state, []) == []
    assert logs == ["evolution.jsonl", "evolution-repair.jsonl"]


def test_codex_runtime_frozen_and_legacy_state_readable(tmp_path):
    state = freeze(tmp_path / "base", "gpt-example")
    policy = state.root / "policy.json"
    data = read(policy)
    assert data["runtime"] == runner.runtime_config(None)
    assert runner.profile_for(state) is None
    data["runtime"]["isolation"] = "disabled"
    save(policy, data)
    with pytest.raises(ValueError, match="冻结"):
        runner.profile_for(state)
    del data["runtime"]
    save(policy, data)
    assert runner.profile_for(state) is None


@pytest.mark.parametrize("local", [False, True])
def test_no_worker_no_fallback(tmp_path, monkeypatch, local):
    state = (
        freeze(tmp_path / "local", runner.MODEL, profile=runner.LOCAL)
        if local
        else None
    )

    def missing():
        raise ValueError("worker unavailable")

    monkeypatch.setattr(runner, "worker_user", missing)
    monkeypatch.setattr(
        runner.subprocess, "Popen", lambda *a, **k: pytest.fail("unsafe fallback")
    )
    with pytest.raises(ComponentError, match="worker unavailable") as err:
        runner.run(
            state, cwd=tmp_path, message="", log=None, output=tmp_path / "answer"
        )
    assert err.value.category == "agent_config"


@pytest.mark.parametrize("local", [False, True])
def test_shared_worker_and_clean_environment(tmp_path, monkeypatch, local):
    from contextlib import nullcontext

    monkeypatch.setenv("OPENAI_API_KEY", "must-not-inherit")
    monkeypatch.setattr(
        runner.provider,
        "relay",
        lambda model: nullcontext(("", {"OPENRSI_SESSION": "short"})),
    )
    monkeypatch.setattr(
        runner,
        "worker_user",
        lambda: SimpleNamespace(pw_uid=998, pw_gid=998, pw_name="test"),
    )
    monkeypatch.setattr(os, "chown", lambda *args: None)
    monkeypatch.setattr(os, "killpg", lambda *args: None)
    state = (
        freeze(tmp_path / "local", runner.MODEL, profile=runner.LOCAL)
        if local
        else None
    )

    class Worker:
        pid = 99
        returncode = 0

        def __init__(self, args, **kw):
            assert kw["user"] == kw["group"] == 998 and kw["extra_groups"] == ()
            assert args[:3] == ["/usr/bin/python3", "-I", "-c"]
            assert args[5] == "response" and "features.shell_tool=false" in args
            assert "OPENAI_API_KEY" not in kw["env"]
            assert ("OPENRSI_SESSION" in kw["env"]) == (not local)
            self.path = Path(args[args.index("--output-last-message") + 1])
            assert self.path.is_relative_to(kw["cwd"])
            assert not (Path(kw["env"]["CODEX_HOME"]) / "auth.json").exists()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, message, timeout):
            self.path.write_text(message)

    monkeypatch.setattr(runner.subprocess, "Popen", Worker)
    result = tmp_path / "answer"
    runner.run(state, cwd=tmp_path, message="ok", log=None, output=result)
    assert result.read_text() == "ok"


def test_relay_limits_requests_and_keeps_account_on_controller(tmp_path, monkeypatch):
    import json
    from email.message import Message
    from http.client import HTTPConnection
    from io import BytesIO
    from urllib.parse import urlsplit

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    save(tmp_path / "auth.json", {"tokens": {"access_token": "test-account-secret"}})
    received = []

    def upstream(request, **kwargs):
        received.append(request)
        response = BytesIO(b"ok")
        response.headers = Message()
        response.status = 200
        return response

    monkeypatch.setattr(
        runner.provider, "build_opener", lambda *a: SimpleNamespace(open=upstream)
    )
    with runner.provider.relay("example") as (config, env):
        assert "test-account-secret" not in config + str(env)
        base = tomllib.loads(config)["model_providers"]["openrsi"]["base_url"]

        def request(path="/responses", model="example", key=env["OPENRSI_SESSION"]):
            conn = HTTPConnection(urlsplit(base).netloc, timeout=3)
            try:
                conn.request(
                    "POST",
                    path,
                    json.dumps(dict(model=model)),
                    {"Authorization": "Bearer " + key},
                )
                res = conn.getresponse()
                return res.status, res.read()
            finally:
                conn.close()

        assert request(key="wrong")[0] == 403
        assert request(path="/anything")[0] == 403
        assert request(model="wrong")[0] == 403
        assert request() == (200, b"ok")
    assert len(received) == 1
    assert received[0].get_header("Authorization") == "Bearer test-account-secret"
    assert received[0].full_url == "https://chatgpt.com/backend-api/codex/responses"


@pytest.mark.parametrize("glm", [False, True])
def test_planning_relay_scopes_tools_and_credentials(monkeypatch, tmp_path, glm):
    import json
    from email.message import Message
    from http.client import HTTPConnection
    from io import BytesIO
    from urllib.parse import urlsplit

    def upstream(request, **kwargs):
        data = json.loads(request.data)
        if glm:
            assert request.full_url == "https://open.bigmodel.cn/api/v1/responses"
            assert request.get_header("Authorization") == "Bearer test-glm-secret"
            assert not request.has_header("X-local-codex")
            assert data["store"] is False
        else:
            assert request.full_url == "http://127.0.0.1:8000/v1/responses"
            assert not request.has_header("Authorization")
            assert request.get_header("X-local-codex") == "1"
            assert data["text"]["format"]["schema"]["required"] == [
                "proposal",
                "planning",
            ]
        assert data["tools"] == [] and data["tool_choice"] == "none"
        assert data["input"] == "test planning"
        response = BytesIO(b"ok")
        response.headers = Message()
        response.status = 200
        return response

    monkeypatch.setattr(
        runner.provider,
        "account",
        lambda: pytest.fail("local request read cloud account"),
    )
    monkeypatch.setattr(
        runner.provider, "build_opener", lambda *a: SimpleNamespace(open=upstream)
    )
    local = runner.runtime_config(runner.PLANNER)["planning"]
    local["schema"] = {"type": "object", "required": ["proposal", "planning"]}
    key = tmp_path / "glm.key"
    key.write_text("test-glm-secret")
    key.chmod(0o600)
    monkeypatch.setattr(runner.provider, "GLM_KEY", key)
    model = runner.provider.GLM_MODEL if glm else runner.MODEL
    with runner.provider.relay(
        model, glm=glm, local_planner=None if glm else local
    ) as (config, env):
        assert "test-glm-secret" not in config + str(env)
        base = tomllib.loads(config)["model_providers"]["openrsi"]["base_url"]
        conn = HTTPConnection(urlsplit(base).netloc, timeout=3)
        try:
            conn.request(
                "POST",
                "/responses",
                json.dumps(
                    dict(
                        model=model,
                        input="test planning",
                        tools=[dict(type="function", name="view_image")],
                    )
                ),
                {"Authorization": "Bearer " + env["OPENRSI_SESSION"]},
            )
            assert conn.getresponse().read() == b"ok"
        finally:
            conn.close()
