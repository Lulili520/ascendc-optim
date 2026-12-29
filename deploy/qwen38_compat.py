"""Adapt requests from the opt-in local Codex profile to Qwen's text template."""

import json

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request


def adapt(request):
    # Qwen accepts one leading system message and no developer role.
    items = request.get("input")
    if isinstance(items, list):
        instructions = [request.get("instructions") or ""]
        messages = []
        for item in items:
            if item.get("role") in ("developer", "system"):
                content = item["content"]
                if isinstance(content, str):
                    instructions.append(content)
                else:
                    instructions.extend(part["text"] for part in content)
            else:
                messages.append(item)
        request["input"] = messages
        request["instructions"] = "\n\n".join(filter(None, instructions))
    # Keep local function tools. Hosted tools and namespaces are unsupported.
    request["tools"] = [t for t in request.get("tools", []) if t["type"] == "function"]
    request["store"] = False
    request.pop("include", None)
    request.pop("client_metadata", None)


class CodexCompat:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["path"] != "/v1/responses"
            or Headers(scope=scope).get("x-local-codex") != "1"
        ):
            return await self.app(scope, receive, send)

        body = await Request(scope, receive).body()
        try:
            data = json.loads(body)
            adapt(data)
            body = json.dumps(data).encode()
        except (ValueError, KeyError, AttributeError, TypeError):
            from starlette.responses import JSONResponse

            return await JSONResponse({"error": "Invalid local Codex input"}, 400)(
                scope, receive, send
            )
        MutableHeaders(scope=scope)["content-length"] = str(len(body))
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
