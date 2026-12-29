"""Read-only OpenRSI live dashboard and portable HTML snapshot."""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

TEMPLATE = Path(__file__).with_suffix(".html")
if __name__ == "__main__":
    sys.path.insert(0, str(TEMPLATE.resolve().parents[1] / "src"))


@lru_cache(maxsize=128)
def cached(path, stamp):
    return json.loads(path.read_text(encoding="utf-8"))


def read(path):
    if path.name not in ("baseline-panel.json", "manifest.json"):
        return json.loads(path.read_bytes())
    s = path.stat()
    return cached(path, (s.st_ino, s.st_mtime_ns, s.st_size))


def active(path):
    # Check the controller's exclusive flock without ever competing for it.
    try:
        s = path.stat()
        key = f"{os.major(s.st_dev):02x}:{os.minor(s.st_dev):02x}:{s.st_ino}"
        return any(
            "FLOCK" in line and "WRITE" in line and key in line.split()
            for line in Path("/proc/locks").read_text().splitlines()
        )
    except OSError:
        return None


def times(response, name, source, ids):
    sample = {}
    for r in response:
        t, p = r["latency"], r["precision"]
        case = t["case_id"]
        if (
            case in sample
            or p["status"] != "PASS"
            or not math.isfinite(t["elapsed_us"])
            or t["elapsed_us"] <= 0
            or any(
                x["case_id"] != case
                or x["operator"] != name
                or x["source_fingerprint"] != source
                or x["measurement_id"] != ids[case]
                for x in (p, t)
            )
        ):
            raise ValueError("invalid timing")
        sample[case] = t["elapsed_us"]
    if sample.keys() != ids.keys():
        raise ValueError("incomplete timing")
    return sample


def history(d, name, rows):
    base = read(d / "baseline-panel.json")["cases"]
    best = {i["case_id"]: i["elapsed_us"] for i in base}
    ids = {i["case_id"]: i["measurement_id"] for i in base}
    if (
        len(base) != 5
        or len(best) != 5
        or not all(math.isfinite(x) and x > 0 for x in best.values())
    ):
        raise ValueError("invalid baseline")
    if not rows:
        rows.append(dict(round=0, outcome="baseline", best=best, measured=best))
    number = rows[-1]["round"]
    best = rows[-1]["best"]
    for index in range(len(rows) - 1, 1000):
        path = d / "attempts" / str(index) / "reflection.json"
        if not path.exists():
            break
        a = read(path)
        if a["operator"] != name or a["attempt"] != index:
            raise ValueError("mixed operator")
        number += int(not a["repair"])
        sample = {}
        repeat = {}
        if a["cases"]:
            if not re.fullmatch("[a-f0-9]{64}", a["operation"]):
                raise ValueError("operation")
            response = read(d / "evidence" / (a["operation"] + ".json"))
            sample = times(response["results"], name, a["source"], ids)
            if "confirmation" in response:
                repeat = times(response["confirmation"], name, a["source"], ids)
            if {i["case"] for i in a["cases"]} != best.keys() or any(
                not math.isclose(
                    best[i["case"]] / sample[i["case"]], i["speedup"], rel_tol=1e-5
                )
                for i in a["cases"]
            ):
                raise ValueError("mismatched timing")
        if a["outcome"] == "accept":
            if not sample:
                raise ValueError("missing timing")
            best = sample
        rows.append(
            dict(
                round=number,
                repair=a["repair"],
                outcome=a["outcome"],
                best=best,
                measured=sample,
                repeat=repeat,
                regressions=a["regressions"],
                note=str(
                    a.get("diagnostic")
                    or a.get("hypothesis")
                    or a.get("next_check")
                    or ""
                )[:400],
            )
        )


@lru_cache(maxsize=2)
def initial_times(registry):
    # The archived V0 is a valid starting point only in generation zero.
    path = TEMPLATE.resolve().parents[1] / "ports/910b2c/v0.json.gz"
    if not registry or not path.is_file():
        return {}
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != registry:
        return {}
    return {
        name: {
            c["meta"]["case_id"]: c["receipt"]["latency"]["elapsed_us"]
            for c in record["cases"]
        }
        for name, record in json.loads(gzip.decompress(raw)).items()
    }


def stage(d, name, rows):
    if not (d / "rsi/state.sqlite").exists():
        return "准备环境"
    attempt = d / "attempts" / str(max(0, len(rows) - 1))
    logs = attempt / "optimization_runs"
    if (attempt / "failure.json").exists():
        return "失败复核"
    if any(attempt.glob(f"{name}_*/strategy/implementation.json")):
        return "实施校验与评测"
    if (logs / "compile_fix.jsonl").exists():
        return "编译修复"
    if (logs / "implementation.jsonl").exists():
        return "实施优化"
    if (logs / "planning.jsonl").exists():
        return "生成策略"
    return "准备下一步"


@lru_cache(maxsize=4)
def generation_rates(path, stamp):
    # Older complete generations predate scorecard.json. Reuse the same calculation.
    from open_science.generations.scorecard import archived_rates

    return archived_rates(read(path))


def collect(root, cache=None):
    operators = root / "operators"
    progress = read(operators / "progress.json")
    layout = (
        read(root.parent / "manifest.json")["layout"]
        if (root.parent / "manifest.json").exists()
        else {}
    )
    initial = (
        initial_times(layout.get("registry")) if root.name == "generation_000" else {}
    )
    running = active(root.parent / "generation.lock")
    data = []
    for name, status in progress.items():
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError("invalid operator")
        d = operators / name
        state = status["status"]
        if state == "running" and not running:
            state = "paused" if running is False else "unknown"
        rows = []
        if (d / "baseline-panel.json").exists():
            try:
                # Completed attempts are immutable during a run. Periodic full
                # reads also catch manual corrections and restored checkpoints.
                baseline = read(d / "baseline-panel.json")
                key = (
                    d,
                    (d / "attempts").stat().st_ino
                    if (d / "attempts").exists()
                    else None,
                )
                if cache is not None and key in cache and cache[key][0] is baseline:
                    rows = list(cache[key][1])
                history(d, name, rows)
                if cache is not None:
                    cache[key] = (baseline, rows)
            except (OSError, ValueError, TypeError, KeyError):
                state = "invalid"
        elif name in initial and set(initial[name]) == {
            s["case"] for s in layout["tasks"].get(name, [])
        }:
            rows.append(
                dict(
                    round=0,
                    outcome="baseline",
                    best=initial[name],
                    measured=initial[name],
                )
            )
        data.append(
            dict(
                name=name,
                rows=rows,
                rounds=rows[-1]["round"] if rows else 0,
                status=state,
                stage=stage(d, name, rows) if state == "running" else None,
                card=status.get("card"),
            )
        )
    rates = None
    analysis = root / "analysis.json"
    complete = (root / "decision.json").exists()
    if complete and analysis.exists():
        rates = generation_rates(analysis, analysis.stat().st_mtime_ns)
    return dict(
        rates=rates,
        ops=data,
        run=root.parent.name,
        generation=root.name,
        limit=layout.get("rounds", 10),
        running=running,
        complete=complete,
    )


def snapshot(root, cache=None):
    if (root / "operators").is_dir() or re.fullmatch("generation_[0-9]+", root.name):
        generation = root
    else:
        generations = [
            d
            for d in root.glob("generation_*")
            if re.fullmatch("generation_[0-9]+", d.name)
            and (d / "operators/progress.json").is_file()
        ]
        generation = max(
            generations,
            key=lambda d: int(d.name.split("_")[1]),
            default=root / "generation_000",
        )
    if not (generation / "operators/progress.json").exists():
        return dict(
            ops=[],
            run=generation.parent.name,
            generation=generation.name,
            limit=10,
            running=None,
            complete=False,
        )
    return collect(generation, cache)


def public_view(data):
    """Explicit allowlist. Never forward free-form diagnostic or planning text."""
    ops = []
    for op in data["ops"]:
        rows = [
            {
                k: row[k]
                for k in (
                    "round",
                    "repair",
                    "outcome",
                    "best",
                    "measured",
                    "repeat",
                    "regressions",
                )
                if k in row
            }
            for row in op["rows"]
        ]
        ops.append(
            dict(name=op["name"], status=op["status"], rounds=op["rounds"], rows=rows)
        )
    rates = data.get("rates")
    if rates:

        def numeric(obj, keys):
            return {
                k: obj[k] if type(obj.get(k)) in (int, float) else None for k in keys
            }

        rates = {
            key: numeric(rates[key], ("n", "total", "value"))
            for key in (
                "compile_success_rate",
                "precision_success_rate",
                "optimization_success_rate",
                "token_efficiency",
            )
        }
    return dict(
        rates=rates,
        ops=ops,
        run="OpenRSI",
        generation=data["generation"],
        limit=data["limit"],
        running=data["running"],
        complete=data["complete"],
    )


def render(data, public=False):
    content = json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = TEMPLATE.read_text(encoding="utf-8")
    if public:
        template = template.replace("展开结果查看假设或失败信息", "公开只读").replace(
            "ASCEND 910B2C", "公开只读"
        )
    return template.replace("__DATA__", content)


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()


def delta(old, new):
    if (
        old is None
        or old["generation"] != new["generation"]
        or [o["name"] for o in old["ops"]] != [o["name"] for o in new["ops"]]
    ):
        return None
    changes = []
    for before, after in zip(old["ops"], new["ops"], strict=True):
        if before == after:
            continue
        count = len(before["rows"])
        if after["rows"][:count] != before["rows"]:
            count = 0
        changes.append(dict(after, offset=count, rows=after["rows"][count:]))
    return dict(new, ops=changes)


class Updates:
    """One collector per service. Slow subscribers can resume from a bounded journal."""

    def __init__(self, root, public):
        self.root = root
        self.public = public
        self.condition = threading.Condition()
        self.journal = deque(maxlen=128)
        self.current = None
        self.cache = {}
        self.next_check = 0
        self.publish()

    def publish(self):
        if time.monotonic() >= self.next_check:
            self.cache.clear()
            self.next_check = time.monotonic() + 30
        data = snapshot(self.root, self.cache)
        if self.public:
            data = public_view(data)
        if self.current and data == self.current[1]:
            return
        body = encode(data)
        token = uuid4().hex
        patch = delta(self.current[1], data) if self.current else None
        with self.condition:
            if patch is None:
                self.journal.clear()
            else:
                self.journal.append((self.current[0], token, encode(patch)))
            self.current = (token, data, body)
            self.condition.notify_all()

    def run(self):
        while True:
            time.sleep(1)
            try:
                self.publish()
            except (KeyError, ValueError, OSError, TypeError):
                self.cache.clear()

    def next_event(self, cursor, timeout=15):
        with self.condition:
            if not self.condition.wait_for(lambda: self.current[0] != cursor, timeout):
                return None
            for previous, token, body in self.journal:
                if previous == cursor:
                    return token, "delta", body
            token, _, body = self.current
            return token, "snapshot", body


def serve(root, port, public=False, expose=False):
    if expose and not public:
        raise ValueError("external binding requires --public-view")
    updates = Updates(root, public)
    slots = threading.BoundedSemaphore(96)

    class Handler(BaseHTTPRequestHandler):
        server_version = "OpenRSI"
        sys_version = ""

        def end_headers(self):
            self.send_header("X-Robots-Tag", "noindex, nofollow, noarchive")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
            )
            super().end_headers()

        def stream(self):
            if not slots.acquire(blocking=False):
                self.send_error(503)
                return
            try:
                self.connection.settimeout(30)
                cursor = (
                    self.headers.get("Last-Event-ID")
                    or parse_qs(urlsplit(self.path).query).get("since", [""])[0]
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-transform")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                self.wfile.write(b"retry: 2500\nevent: ready\ndata: 1\n\n")
                self.wfile.flush()
                while True:
                    item = updates.next_event(cursor)
                    if item:
                        cursor, kind, body = item
                        self.wfile.write(
                            f"id: {cursor}\nevent: {kind}\ndata: ".encode()
                            + body
                            + b"\n\n"
                        )
                    else:
                        self.wfile.write(b"event: heartbeat\ndata: 1\n\n")
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                slots.release()

        def do_GET(self):
            if self.path.partition("?")[0] == "/api/events":
                return self.stream()
            token, data, raw = updates.current
            if self.path == "/":
                body = render(dict(data, cursor=token), public).encode()
                kind = "text/html"
            elif self.path == "/api/status":
                body, tag = raw, '"' + hashlib.sha256(raw).hexdigest() + '"'
                if self.headers.get("If-None-Match") == tag:
                    self.send_response(304)
                    self.end_headers()
                    return
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            if kind == "application/json":
                self.send_header("ETag", tag)
                self.send_header("X-Event-Cursor", token)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Accept-Encoding")
            if "gzip" in self.headers.get("Accept-Encoding", "").split(", "):
                self.send_header("Content-Encoding", "gzip")
                body = gzip.compress(body, compresslevel=5, mtime=0)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(
        ("0.0.0.0" if expose else "127.0.0.1", port), Handler
    ) as server:
        threading.Thread(target=updates.run, daemon=True).start()
        print(f"http://127.0.0.1:{server.server_port}/  {root}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("generation", type=Path)
    cli.add_argument("output", type=Path, nargs="?")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument(
        "--public-view",
        action="store_true",
        help="仅展示公开进度和时延，不含诊断、假设和设备编号",
    )
    cli.add_argument(
        "--expose",
        action="store_true",
        help="在实例映射端口提供脱敏看板，要求 --public-view",
    )
    args = cli.parse_args()
    if args.expose and not args.public_view:
        cli.error("--expose 要求同时使用 --public-view")
    if args.output:
        if args.output.suffix.lower() != ".html":
            cli.error("快照须使用 .html 扩展名")
        data = snapshot(args.generation.resolve())
        args.output.write_text(
            render(
                dict(
                    public_view(data) if args.public_view else data,
                    time=datetime.now(ZoneInfo("Asia/Shanghai")).strftime(
                        "%Y-%m-%d %H:%M 北京时间"
                    ),
                ),
                public=args.public_view,
            ),
            encoding="utf-8",
        )
    else:
        serve(args.generation.resolve(), args.port, args.public_view, args.expose)
