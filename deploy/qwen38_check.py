"""Local preflight and small API checks. No network access beyond the local server."""

import json
import socket
import struct
import sys
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


def check_weights(path, port):
    model = Path(path)
    config = json.loads((model / "config.json").read_text())
    if (
        config["model_type"] != "qwen3_5"
        or config["text_config"]["dtype"] != "bfloat16"
    ):
        raise ValueError("Expected the BF16 Qwen3.8-27B model")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    for name in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        if not (model / name).stat().st_size:
            raise ValueError(f"Empty file: {name}")
    weights = index["weight_map"]
    shards = set(weights.values())
    total = 0
    for shard in sorted(shards):
        file = model / shard
        with file.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            if not 0 < size <= 100_000_000:
                raise ValueError(f"Invalid header: {file}")
            tensors = json.loads(handle.read(size))
        tensors.pop("__metadata__", None)
        if set(tensors) != {k for k, v in weights.items() if v == shard}:
            raise ValueError(f"Incorrect tensor index: {file}")
        end = max(t["data_offsets"][1] for t in tensors.values())
        if file.stat().st_size != 8 + size + end:
            raise ValueError(f"Invalid size or incomplete download: {file}")
        total += end
    if total != index["metadata"]["total_size"]:
        raise ValueError("Unexpected weight size")
    print(
        f"Checked {len(shards)} shards, {len(weights)} tensors, {total / 2**30:.2f} GiB"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", int(port)))


def check_api(url, name):
    opener = build_opener(ProxyHandler({}))

    def post(path, **args):
        data = json.dumps(dict(model=name, **args)).encode()
        request = Request(
            url + "/v1/" + path, data, {"Content-Type": "application/json"}
        )
        with opener.open(request, timeout=180) as response:
            return json.load(response)

    question = "Reply with only the word READY."
    chat = post(
        "chat/completions",
        messages=[dict(role="user", content=question)],
        max_tokens=256,
        temperature=0,
        chat_template_kwargs={"enable_thinking": False},
    )
    if "READY" not in (chat["choices"][0]["message"].get("content") or ""):
        raise ValueError("Chat completion did not return READY")
    print("Chat Completions OK", flush=True)
    result = post(
        "responses", input=question, max_output_tokens=512, temperature=0, store=False
    )
    if not any(
        "READY" in part.get("text", "")
        for item in result["output"]
        if item["type"] == "message"
        for part in item["content"]
    ):
        raise ValueError("Responses did not return READY")
    print("Responses OK", flush=True)
    tool = dict(
        type="function",
        name="read_metric",
        description="Return a performance metric",
        parameters=dict(
            type="object",
            properties={"operator": {"type": "string"}},
            required=["operator"],
            additionalProperties=False,
        ),
    )
    result = post(
        "responses",
        input="Call read_metric for operator Exp. Do not guess the result.",
        tools=[tool],
        tool_choice="auto",
        max_output_tokens=768,
        temperature=0,
        store=False,
    )
    if not any(
        item["type"] == "function_call"
        and item["name"] == "read_metric"
        and json.loads(item["arguments"]) == {"operator": "Exp"}
        for item in result["output"]
    ):
        raise ValueError("Responses function call did not match read_metric(Exp)")
    print("Responses function calling OK")


def codex(port, context, *prompt):
    from tempfile import TemporaryDirectory

    from open_science.harness.runner import local_chat

    with TemporaryDirectory() as folder:
        output = Path(folder) / "answer"
        with (Path(folder) / "log").open("w") as log:
            proc = local_chat(
                " ".join(prompt) or sys.stdin.read(),
                log,
                output,
                int(port),
                int(context),
            )
        if proc.returncode or not output.is_file():
            raise SystemExit((Path(folder) / "log").read_text()[-1000:])
        print(output.read_text().strip())


if __name__ == "__main__":
    {"weights": check_weights, "api": check_api, "codex": codex}[sys.argv[1]](
        *sys.argv[2:]
    )
