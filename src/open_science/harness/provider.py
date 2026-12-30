"""Controller-side Codex authentication. Never stage account credentials."""

import hmac
import json
import os
import secrets
import threading
import tomllib
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

GLM_URL = "https://open.bigmodel.cn/api/v1"
CLAUDE_URL = "https://open.bigmodel.cn/api/anthropic"
QWEN_MODEL = "Qwen3.8-27B"
QWEN_URL = "http://127.0.0.1:8000"
GLM_MODEL = "glm-5.4"
GLM_KEY = Path("/root/autodl-tmp/.config/openrsi/glm.key")


def glm_key():
    with os.fdopen(os.open(GLM_KEY, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        info = os.fstat(f.fileno())
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("GLM 密钥文件须归主控所有，权限设为 600")
        key = f.read().strip()
    if not key or not all(33 <= c <= 126 for c in key):
        raise ValueError("GLM 密钥文件必须只含密钥")
    return key.decode("ascii")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def account():
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    config = home / "config.toml"
    settings = tomllib.loads(config.read_text()) if config.exists() else {}
    if settings.get("model_provider", "openai") != "openai":
        raise ValueError("默认后端只接受 Codex 内置 OpenAI 配置，请显式选择其他后端")
    path = home / "auth.json"
    auth = json.loads(path.read_bytes()) if path.exists() else {}
    tokens = auth.get("tokens") or {}
    if tokens.get("access_token"):
        url = "https://chatgpt.com/backend-api/codex"
        headers = {"Authorization": "Bearer " + tokens["access_token"]}
        if tokens.get("account_id"):
            headers["ChatGPT-Account-Id"] = tokens["account_id"]
    else:
        key = auth.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("主控缺少 Codex 登录信息，请运行 codex login")
        url = "https://api.openai.com/v1"
        headers = {"Authorization": "Bearer " + key}
    return settings, url, headers


@contextmanager
def relay(model, *, local_planner=None, glm=False, claude=False, output_schema=None):
    """One stage, one capability, one model. No arbitrary destinations or headers."""
    local_messages = claude and model == QWEN_MODEL
    if local_messages:
        if glm or local_planner is not None:
            raise ValueError("incompatible local backend")
        settings, url = {}, QWEN_URL
    elif glm or claude:
        if model != GLM_MODEL or local_planner is not None:
            raise ValueError("invalid GLM planner")
        settings, url = {"model_reasoning_effort": "medium"}, GLM_URL
        if claude:
            url = CLAUDE_URL
        token = glm_key()
    elif local_planner is None:
        settings, url, _ = account()
    else:
        settings = {"model_reasoning_effort": local_planner["effort"]}
        url = local_planner["provider"]["base_url"]
        if url != "http://127.0.0.1:8000/v1":
            raise ValueError("expected the local Qwen endpoint")
    selected = model or settings.get("model")
    if not selected:
        raise ValueError("请在 Codex 配置或 --model 中指定模型")
    secret = secrets.token_urlsafe(32)
    client = (
        build_opener(ProxyHandler({}), NoRedirect())
        if local_messages
        else build_opener(NoRedirect())
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            allowed = (
                ("/v1/messages", "/v1/messages/count_tokens")
                if claude
                else ("/responses", "/responses/compact")
            )
            if self.path.partition("?")[0] not in allowed or not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(),
                ("Bearer " + secret).encode(),
            ):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 << 20:
                    return self.send_error(413)
                body = self.rfile.read(size)
                data = json.loads(body)
                if not isinstance(data, dict) or data.get("model") != selected:
                    return self.send_error(403)
                if local_messages:
                    headers = {"anthropic-version": "2023-06-01"}
                    data["chat_template_kwargs"] = {"enable_thinking": False}
                    if self.path.partition("?")[0] == "/v1/messages":
                        data.pop("thinking", None)
                        data.pop("output_config", None)
                        data["temperature"] = 0.1
                        data["max_tokens"] = min(data.get("max_tokens", 8192), 8192)
                        if output_schema:
                            data["output_config"] = {
                                "format": {
                                    "type": "json_schema",
                                    "schema": output_schema,
                                }
                            }
                    body = json.dumps(data, ensure_ascii=False).encode()
                elif claude:
                    headers = {
                        "Authorization": "Bearer " + token,
                        "anthropic-version": self.headers.get(
                            "anthropic-version", "2023-06-01"
                        ),
                    }
                    if self.headers.get("anthropic-beta"):
                        headers["anthropic-beta"] = self.headers["anthropic-beta"]
                elif glm:
                    if self.path != "/responses":
                        return self.send_error(403)
                    headers = {"Authorization": "Bearer " + token}
                    data.update(
                        tools=[],
                        tool_choice="none",
                        parallel_tool_calls=False,
                        store=False,
                    )
                    body = json.dumps(data, ensure_ascii=False).encode()
                elif local_planner is None:
                    _, current, headers = account()
                    if current != url:
                        return self.send_error(401)
                else:
                    if self.path != "/responses":
                        return self.send_error(403)
                    # The packet already includes all sources and references. Codex
                    # advertises other tools even when shell_tool is disabled.
                    headers = {"x-local-codex": "1"}
                    data.update(
                        tools=[],
                        tool_choice="none",
                        parallel_tool_calls=False,
                        chat_template_kwargs={"enable_thinking": False},
                        max_output_tokens=8192,
                        temperature=0.1,
                    )
                    data["text"] = {
                        "format": {
                            "type": "json_schema",
                            "name": "kernel_plan",
                            "schema": local_planner["schema"],
                        }
                    }
                    body = json.dumps(data, ensure_ascii=False).encode()
            except (ValueError, OSError):
                return self.send_error(400)
            for key in (
                "Content-Type",
                "Accept",
                "User-Agent",
                "originator",
                "session_id",
                "OpenAI-Beta",
            ):
                if self.headers.get(key):
                    headers[key] = self.headers[key]
            try:
                response = client.open(
                    Request(url + self.path, body, headers), timeout=180
                )
            except HTTPError as exc:
                exc.close()
                return self.send_error(exc.code)
            except OSError:
                return self.send_error(502)
            with response:
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get_content_type())
                self.end_headers()
                try:
                    while chunk := response.read1(65536):
                        self.wfile.write(chunk)
                except OSError:
                    self.close_connection = True

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            if claude:
                yield (
                    "",
                    {
                        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_port}",
                        "ANTHROPIC_AUTH_TOKEN": secret,
                    },
                )
                return
            yield (
                f"model={json.dumps(selected)}\n"
                f"model_reasoning_effort={json.dumps(settings.get('model_reasoning_effort', 'medium'))}\n"
                'model_provider="openrsi"\nweb_search="disabled"\n'
                "check_for_update_on_startup=false\n"
                "[features]\nplugins=false\napps=false\n"
                '[model_providers.openrsi]\nname="OpenAI"\nwire_api="responses"\n'
                f'base_url="http://127.0.0.1:{server.server_port}"\n'
                'env_key="OPENRSI_SESSION"\n',
                {"OPENRSI_SESSION": secret},
            )
        finally:
            server.shutdown()
            thread.join()
