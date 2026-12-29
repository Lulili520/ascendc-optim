"""Opt-in local Qwen capacity check and four-request verification."""

import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import ProxyHandler, Request, build_opener

WINDOW = 131072
MODEL = "Qwen3.8-27B"
HOME = Path(
    os.environ.get("QWEN_HOME", Path(__file__).resolve().parents[2] / "services/qwen38")
)


def request(port, path, body=None):
    data = json.dumps(body).encode() if body else None
    req = Request(
        f"http://127.0.0.1:{port}/{path}", data, {"Content-Type": "application/json"}
    )
    return build_opener(ProxyHandler({})).open(req, timeout=1800)


def capacity(port, slots):
    with request(port, "v1/models") as response:
        model = next(m for m in json.load(response)["data"] if m["id"] == MODEL)
    log = (HOME / "logs" / f"server-{port}.log").read_text(errors="replace")
    counts = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
    tokens = int(counts[-1].replace(",", "")) if counts else 0
    print(f"Port {port}: KV cache {tokens:,} tokens, target {slots * WINDOW:,}")
    if model["max_model_len"] != WINDOW or tokens < slots * WINDOW:
        raise SystemExit(
            "Full 128K concurrency is not confirmed. Check the running configuration."
        )


def preemptions(port):
    with request(port, "metrics") as response:
        return sum(
            float(line.split()[1])
            for line in response.read().decode().splitlines()
            if line.startswith("vllm:num_preemptions_total{")
        )


def verify(mode, ports):
    if mode != "smoke":
        for port in ports:
            capacity(port, 4 // len(ports))
    if mode == "capacity":
        return
    before = [preemptions(port) for port in ports]
    barrier = Barrier(4)
    size, output = (WINDOW, 2048) if mode == "stress" else (256, 32)

    def run(index):
        port = ports[index % len(ports)]
        # Independent token IDs prevent shared prompt prefixes inflating capacity.
        prompt = random.Random(os.urandom(16)).choices(
            range(1000, 30000), k=size - output
        )
        body = dict(
            model=MODEL,
            prompt=prompt,
            max_tokens=output,
            ignore_eos=True,
            stream=True,
            stream_options={"include_usage": True},
            add_special_tokens=False,
        )
        first = last = usage = None
        barrier.wait(timeout=30)
        with request(port, "v1/completions", body) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("choices") and event["choices"][0].get("text"):
                    last = time.monotonic()
                    first = first or last
                if event.get("usage"):
                    usage = event["usage"]
        if (
            not first
            or not usage
            or usage["prompt_tokens"] != size - output
            or usage["completion_tokens"] != output
        ):
            raise RuntimeError(
                f"Request {index} did not complete the requested token budget"
            )
        return first, last

    with ThreadPoolExecutor(4) as workers:
        spans = list(workers.map(run, range(4)))
    if mode == "stress":
        if max(a for a, _ in spans) >= min(b for _, b in spans):
            raise SystemExit(
                "All requests finished but four simultaneous decodes were not observed."
            )
        if before != [preemptions(port) for port in ports]:
            raise SystemExit("KV cache preemption detected during the test.")
    print(f"{mode} OK: 4 requests, each {size - output} input + {output} output tokens")


if __name__ == "__main__":
    verify(sys.argv[1], sys.argv[2:])
