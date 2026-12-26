"""Small terminal presentation helpers; no rendering dependency or research policy."""

from __future__ import annotations

import os
import sys
import textwrap
from datetime import datetime
from typing import Any

WIDTH = 96
_COLORS = {"info": "36", "success": "32", "warning": "33", "error": "31"}


def write(text: str = "", *, style: str = "") -> None:
    if style in _COLORS and sys.stderr.isatty() and "NO_COLOR" not in os.environ:
        text = f"\033[{_COLORS[style]}m{text}\033[0m"
    print(text, file=sys.stderr, flush=True)


def heading(title: str) -> None:
    write()
    write(f"-- {title} " + "-" * max(0, WIDTH - len(title) - 4), style="info")


def detail(label: str, value: object) -> None:
    prefix = f"  {label:<20} "
    lines = textwrap.wrap(" ".join(str(value).split()), width=WIDTH - len(prefix)) or [
        ""
    ]
    write(prefix + lines[0])
    for line in lines[1:]:
        write(" " * len(prefix) + line)


def progress_bar(completed: int, total: int, width: int = 20) -> str:
    fraction = min(1.0, max(0.0, completed / total)) if total else 0.0
    count = int(fraction * width)
    return "[" + "#" * count + "." * (width - count) + "]"


def budget_table(
    usage: Any,
    budget: Any,
    elapsed_s: float,
    *,
    previous: Any = None,
    previous_elapsed: float = 0.0,
) -> None:
    write(f"  {'Budget':<16} {'Used / limit':>26} {'Change':>16}")
    for name, label in (
        ("operation_units", "Operations"),
        ("eval_units", "Evaluations"),
        ("tokens", "API tokens"),
        ("llm_calls", "LLM calls"),
    ):
        value, limit = getattr(usage, name), getattr(budget, name)
        total = (
            f"{value:,} / {limit:,}" if limit is not None else f"{value:,} / unlimited"
        )
        delta = f"+{value - getattr(previous, name):,}" if previous is not None else "-"
        write(f"  {label:<16} {total:>26} {delta:>16}")
    delta_s = f"+{elapsed_s - previous_elapsed:.1f}s" if previous is not None else "-"
    total_s = f"{elapsed_s:.1f}s / {budget.wall_clock_s:g}s"
    write(f"  {'Elapsed':<16} {total_s:>26} {delta_s:>16}")


def render_event(row: dict[str, Any]) -> None:
    """Compact terminal view. Full records, IDs and debug events stay on disk."""
    event = row["event"]
    physical = "/llm/" in row["operation_id"]
    if event in {"usage_recorded", "receipt_reused", "execution_started"}:
        return
    if physical and event in {"started", "completed", "failed", "interrupted"}:
        return
    stage = {
        "idea": "IDEA",
        "execution": "EXEC",
        "evolve": "EVOLVE",
        "evaluator": "EVAL",
    }.get(row["stage"], row["stage"])
    if row["operation_id"].endswith("/implement") and row["stage"] == "execution":
        stage = "M2.impl"
    elapsed = row.get("elapsed_s", 0.0)
    style = "info"
    if event == "started":
        status, message = "START", "Running"
    elif event == "completed":
        status, message, style = "DONE", f"{elapsed:.2f}s", "success"
    elif event == "waiting":
        status, message = "WAIT", f"{elapsed:.1f}s elapsed"
        if physical:
            message += " | API usage pending"
    elif event == "llm_usage":
        status, message = (
            "LLM",
            (f"{row['api_tokens']:,} API tokens | {row['llm_calls']} call(s)"),
        )
    elif event == "retry_scheduled":
        status, style = "RETRY", "warning"
        message = (
            f"{row['category']} | attempt {row['next_attempt']} "
            f"in {row['delay_s']:.1f}s"
        )
    elif event == "execution_finished":
        if not row.get("timed_out") and not row.get("capture_failed"):
            return
        status, style = "WARN", "warning"
        message = "Evaluation timeout" if row.get("timed_out") else "Log capture failed"
        message += f" | logs: {row['log_dir']}"
    elif event == "module_progress":
        if row.get("level") == "debug":
            return
        style = row.get("level", "info")
        status = {"warning": "WARN", "error": "ERROR"}.get(style, "NOTE")
        message = row.get("message", "")
        if row.get("completed") is not None and row.get("total") is not None:
            done, total = row["completed"], row["total"]
            message = f"{progress_bar(done, total, 12)} {done}/{total} {message}"
        metrics = row.get("metrics", {})
        if metrics:
            message += " | " + ", ".join(f"{k}={v}" for k, v in metrics.items())
    else:
        status = "ERROR" if event in {"failed", "interrupted"} else "WARN"
        style = "error" if status == "ERROR" else "warning"
        message = row.get("category", event)
    timestamp = (
        datetime.fromisoformat(row["timestamp"]).astimezone().strftime("%H:%M:%S")
    )
    unit = "C" if ":module" in row["operation_id"] else "R"
    prefix = f"  {timestamp}  {unit}{row['round'] + 1:02d}  {stage:<7} {status:<5}  "
    lines = textwrap.wrap(" ".join(message.split()), width=max(20, WIDTH - len(prefix)))
    for index, line in enumerate(lines or [""]):
        write((prefix if index == 0 else " " * len(prefix)) + line, style=style)
