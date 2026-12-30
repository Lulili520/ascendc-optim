import json
from email.message import Message
from http.client import HTTPConnection
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from open_science.cli import entrypoint
from open_science.harness import provider, runner


def test_qwen_claude_profiles(capsys, monkeypatch):
    monkeypatch.setattr(
        provider, "glm_key", lambda: pytest.fail("unexpected cloud key")
    )
    entrypoint(["cannbot", "Exp", "--profile", "cannbot-qwen38", "--dry-run"])
    single = json.loads(capsys.readouterr().out)
    entrypoint(["generations", "--profile", "cannbot-qwen38", "--dry-run"])
    full = json.loads(capsys.readouterr().out)
    assert single["runtime"]["runtime"] == "claude-code"
    assert single["operator_workflow"] == full["operator_workflow"]
    assert set(full["stage_models"].values()) == {single["model"]} == {runner.MODEL}
    with pytest.raises(ValueError):
        runner.check_profile(runner.CLAUDE_QWEN, provider.GLM_MODEL)


def test_local_messages_only(monkeypatch):
    def upstream(req, timeout):
        assert req.full_url == "http://127.0.0.1:8000/v1/messages?beta=true"
        assert not req.has_header("Authorization")
        data = json.loads(req.data)
        assert data["output_config"]["format"]["schema"] == {"type": "object"}
        assert data["chat_template_kwargs"]["enable_thinking"] is False
        response = BytesIO(b"ok")
        response.headers = Message()
        response.status = 200
        return response

    monkeypatch.setattr(
        provider, "build_opener", lambda *a: SimpleNamespace(open=upstream)
    )
    monkeypatch.setattr(
        provider, "glm_key", lambda: pytest.fail("unexpected GLM login")
    )
    monkeypatch.setattr(
        provider, "account", lambda: pytest.fail("unexpected cloud login")
    )
    with provider.relay(
        runner.MODEL, claude=True, output_schema={"type": "object"}
    ) as (_, env):
        for model, path, status in [
            (runner.MODEL, "/v1/messages?beta=true", 200),
            (provider.GLM_MODEL, "/v1/messages", 403),
            (runner.MODEL, "/responses", 403),
        ]:
            conn = HTTPConnection(urlsplit(env["ANTHROPIC_BASE_URL"]).netloc, timeout=5)
            try:
                conn.request(
                    "POST",
                    path,
                    json.dumps(dict(model=model)),
                    {"Authorization": "Bearer " + env["ANTHROPIC_AUTH_TOKEN"]},
                )
                assert conn.getresponse().status == status
            finally:
                conn.close()
