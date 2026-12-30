"""Append public Claude Code messages to the controller archive as they arrive."""

import difflib
import json
import os
import re
import selectors
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

CREDENTIAL = re.compile(
    r"""(?i)((?:api[_-]?key|auth[_-]?token|access[_-]?token|password|authorization|secret|cookie)["']?\s*[:=]\s*["']?(?:bearer\s+)?|\bbearer\s+)[^\s"',;]+"""
)
PRIVATE_KEY = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----", re.S
)


def clean(value, secrets):
    if isinstance(value, dict):
        return {
            clean(k, secrets): "[redacted]"
            if re.search(
                r"(?i)(api[_-]?key|auth[_-]?token|access[_-]?token|password|authorization|secret|cookie)$",
                k,
            )
            else clean(v, secrets)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [clean(x, secrets) for x in value]
    if not isinstance(value, str):
        return value
    for token in secrets:
        if token:
            value = value.replace(token, "[redacted]")
    return PRIVATE_KEY.sub("[redacted]", CREDENTIAL.sub(r"\1[redacted]", value))


def visible(content):
    if isinstance(content, str):
        return content
    fields = {
        "text": ("text",),
        "tool_use": ("id", "name", "input"),
        "tool_result": ("tool_use_id", "content", "is_error"),
    }
    blocks = []
    for block in content or []:
        if not isinstance(block, dict) or block.get("type") not in fields:
            continue
        kind = block["type"]
        item = {k: block[k] for k in fields[kind] if k in block}
        if kind == "tool_result" and isinstance(item.get("content"), list):
            item["content"] = visible(item["content"])
        blocks.append(dict(type=kind, **item))
    return blocks


class Trace:
    def __init__(self, log, model, secrets):
        log = Path(log.name)
        base = (
            log.parent.parent if log.parent.name == "optimization_runs" else log.parent
        )
        self.stage = log.stem.removesuffix("-repair")
        self.path = base / "trajectory" / (self.stage + ".jsonl")
        self.path.parent.mkdir(exist_ok=True, mode=0o700)
        self.secrets = secrets
        self.call = uuid.uuid4().hex
        self.model = model
        self.seq = 0

    def write(self, kind, **data):
        self.seq += 1
        row = dict(
            timestamp=datetime.now(UTC).isoformat(),
            call_id=self.call,
            seq=self.seq,
            stage=self.stage,
            model=self.model,
            type=kind,
            **clean(data, self.secrets),
        )
        line = json.dumps(row, ensure_ascii=False) + "\n"
        fd = os.open(
            self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "a", encoding="utf-8", errors="backslashreplace") as f:
            f.write(line)

    def event(self, line, log, stderr=False):
        if stderr:
            print(clean(line, self.secrets), file=log, flush=True)
            self.write("diagnostic", message=line)
            return
        try:
            obj = json.loads(line)
        except ValueError:
            self.write("invalid_event", bytes=len(line))
            return
        if not isinstance(obj, dict):
            return
        kind = obj.get("type")
        if kind in ("assistant", "user"):
            msg = obj.get("message", {})
            content = visible(msg.get("content"))
            if content:
                self.write(
                    kind,
                    content=content,
                    usage=msg.get("usage"),
                    message_id=msg.get("id"),
                    parent_tool_use_id=obj.get("parent_tool_use_id"),
                )
        elif kind == "result":
            self.write(
                "result",
                **{
                    k: obj.get(k)
                    for k in (
                        "result",
                        "subtype",
                        "usage",
                        "num_turns",
                        "duration_ms",
                        "is_error",
                        "errors",
                    )
                },
            )
            return line
        elif kind == "system" and obj.get("subtype") == "init":
            self.write(
                "session", session_id=obj.get("session_id"), tools=obj.get("tools")
            )

    def edits(self, before):
        for path, old in before.items():
            new = path.read_text(errors="replace")
            if old != new:
                name = "op_kernel/" + str(path).rsplit("/op_kernel/", 1)[-1]
                diff = difflib.unified_diff(
                    old.splitlines(True),
                    new.splitlines(True),
                    fromfile=name,
                    tofile=name,
                )
                self.write("source_diff", path=name, diff="".join(diff))

    def stream(self, proc, message, log, timeout):
        """Drain both pipes while writing large prompts, without blocking on a partial line."""
        deadline = time.monotonic() + timeout
        data = memoryview(message.encode())
        buffers = {proc.stdout: bytearray(), proc.stderr: bytearray()}
        result = None
        self.write("prompt", content=message)
        with selectors.DefaultSelector() as sel:
            for pipe in buffers:
                sel.register(pipe, selectors.EVENT_READ)
            sel.register(proc.stdin, selectors.EVENT_WRITE)
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired("claude", timeout)
                for key, _ in sel.select(remaining):
                    pipe = key.fileobj
                    if pipe == proc.stdin:
                        try:
                            data = data[os.write(key.fd, data[:4096]) :]
                        except BrokenPipeError:
                            data = b""
                        if not data:
                            sel.unregister(pipe)
                            pipe.close()
                        continue
                    chunk = os.read(key.fd, 65536)
                    buf = buffers[pipe]
                    if not chunk:
                        sel.unregister(pipe)
                    buf.extend(chunk)
                    if b"\n" not in chunk and chunk:
                        continue
                    lines = buf.split(b"\n")
                    buffers[pipe] = lines.pop() if chunk else bytearray()
                    for line in lines:
                        if line:
                            result = (
                                self.event(
                                    line.decode(errors="replace"),
                                    log,
                                    pipe == proc.stderr,
                                )
                                or result
                            )
        proc.wait(timeout=max(0, deadline - time.monotonic()))
        return result
