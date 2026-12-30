"""Claude Code in print mode, inside the same restricted staging tree as Codex."""

import json
from pathlib import Path

from open_science.core.files import read

from . import planning_packet, provider


def run(state, model, message, log, output, schema, timeout, stage):
    from .runner import _invoke

    planning = stage and stage[0]["stage"] == "planning"
    if planning:
        _, payload, _ = stage
        output = Path(log.name).parent / "planning.answer.txt"
        message = planning_packet.prompt(state.root, payload, output)
        output.unlink(missing_ok=True)
        stage = None
    if schema:
        message += "\n只返回符合以下 JSON Schema 的 JSON 对象。\n" + json.dumps(
            read(schema), ensure_ascii=False
        )
    args = [
        "--bare",
        "-p",
        "--model",
        model,
        "--effort",
        "medium",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
        "--tools",
        "Read,Edit,Bash,Glob,Grep" if stage else "",
    ]
    if stage:
        args += ["--permission-mode", "bypassPermissions"]
    proc = _invoke(
        state,
        model,
        provider.relay(
            model,
            claude=True,
            output_schema=planning_packet.response_schema(payload)
            if planning and model == provider.QWEN_MODEL
            else None,
        ),
        message,
        log,
        output,
        None,
        timeout,
        stage,
        claude_args=args,
    )
    if planning and not proc.returncode:
        planning_packet.unpack(
            output, Path(payload["project"]), payload["source_fingerprint"]
        )
    return proc


def finish(proc, log, output, outputs, secret, response):
    """Normalize Claude usage to the existing OpenRSI event contract."""
    from .runner import _export

    raw = (response or "").replace(secret, "[session]")
    try:
        result = json.loads(raw)
        if not isinstance(result, dict) or result.get("type") != "result":
            raise ValueError
    except ValueError:
        proc.returncode = proc.returncode or 1
        print(json.dumps(dict(type="error", message=raw[-600:])), file=log)
        return
    text = result.get("result", "")
    usage = result.get("usage") or {}
    if usage:
        total = sum(
            usage.get(k) or 0
            for k in (
                "input_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            )
        )
        print(
            json.dumps(
                dict(
                    type="turn.completed",
                    driver="claude",
                    usage=dict(
                        input_tokens=total,
                        output_tokens=usage.get("output_tokens", 0),
                        cached_input_tokens=usage.get("cache_read_input_tokens", 0),
                    ),
                    turns=result.get("num_turns"),
                )
            ),
            file=log,
        )
    if (
        proc.returncode
        or result.get("is_error")
        or result.get("subtype") != "success"
        or not usage
    ):
        proc.returncode = proc.returncode or 1
        print(json.dumps(dict(type="error", message=str(text)[:600])), file=log)
        return
    if outputs:
        _export(outputs)
    elif isinstance(text, str) and text.strip():
        text = text.strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3].strip()
        output.write_text(text)
    else:
        proc.returncode = 1
