"""Best-effort runtime observations, independent of scientific transactions.

No prompts, generated code, provider exception text or credentials are logged.
These files are diagnostic views; operation journals remain authoritative.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

from open_science.core.protocols.components import (
    OperationContext,
    ProgressEvent,
)
from open_science.core.protocols.errors import ComponentError
from open_science.engine.runtime.console import render_event

_context: ContextVar[OperationContext | None] = ContextVar("operation", default=None)
_console: ContextVar[bool] = ContextVar("console", default=False)
_deadline: ContextVar[float | None] = ContextVar("deadline", default=None)
_interval: ContextVar[float] = ContextVar("heartbeat_interval", default=10.0)
_write_lock = threading.Lock()
_warned: set[str] = set()
_child_spans: ContextVar[threading.Event | None] = ContextVar(
    "child_spans", default=None
)


def bind_reporter(context: OperationContext) -> OperationContext:
    """Inject a sink without changing serialized inputs or component identity."""
    if context.reporter is not None:
        return context
    return context.model_copy(update={"reporter": _report_module})


def _report_module(context: OperationContext, event: ProgressEvent) -> None:
    emit(context, "module_progress", **event.model_dump(mode="json"))


def _stage(operation_id: str) -> str:
    if operation_id.split("/llm/", 1)[0].endswith("/evaluator"):
        return "evaluator"
    match = re.search(
        r"(?:^|[:/])(idea|execution|evolve|evaluator)(?:[:/]|$)", operation_id
    )
    return match.group(1) if match else operation_id.rsplit("/", 1)[-1]


def current_operation() -> OperationContext | None:
    return _context.get()


def remaining_seconds() -> float | None:
    deadline = _deadline.get()
    return max(0.0, deadline - monotonic()) if deadline is not None else None


@contextmanager
def runtime_observation(
    *, console: bool = False, deadline: float | None = None, heartbeat_s: float = 10.0
) -> Iterator[None]:
    if heartbeat_s <= 0:
        raise ValueError("heartbeat_s must be positive")
    tokens = (
        _console.set(console),
        _deadline.set(deadline),
        _interval.set(heartbeat_s),
    )
    try:
        yield
    finally:
        _console.reset(tokens[0])
        _deadline.reset(tokens[1])
        _interval.reset(tokens[2])


def emit(
    context: OperationContext, event: str, *, console: bool | None = None, **data: Any
) -> None:
    """Append a bounded factual event. Observers must never fail the operation."""
    if context.run_dir is None:
        return
    row = {
        "timestamp": datetime.now(UTC).isoformat(),
        "run_id": context.run_id,
        "round": context.round_index,
        "operation_id": context.operation_id,
        "stage": _stage(context.operation_id),
        "event": event,
        **data,
    }
    try:
        rendered = json.dumps(row, ensure_ascii=True, allow_nan=False)
        fields = " ".join(f"{key}={value}" for key, value in data.items())
        suffix = context.operation_id.partition("/llm/")[2]
        label = str(row["stage"]) + (f"/llm/{suffix}" if suffix else "")
        line = f"[round {context.round_index}][{label}] {event} {fields}"
        with _write_lock:
            root = Path(context.run_dir)
            root.mkdir(parents=True, exist_ok=True)
            with (root / "runtime_events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(rendered + "\n")
            with (root / "runtime.log").open("a", encoding="utf-8") as handle:
                handle.write(f"{row['timestamp']} {line}\n")
            if _console.get() if console is None else console:
                render_event(row)
    except Exception:
        # Logging failure must not replace an evaluation error or trigger a retry.
        key = str(context.run_dir)
        if key not in _warned:
            _warned.add(key)
            try:
                logging.getLogger(__name__).warning("Runtime diagnostic output failed")
            except Exception:
                pass


@contextmanager
def operation_span(context: OperationContext, **data: Any) -> Iterator[None]:
    token = _context.set(context)
    parent = _child_spans.get()
    child = threading.Event()
    child_token = _child_spans.set(child)
    if parent is not None:
        parent.set()
    started = monotonic()
    console = _console.get()
    stop = threading.Event()
    event_lock = threading.Lock()
    interval = _interval.get()

    def heartbeat() -> None:
        while not stop.wait(interval):
            with event_lock:
                if stop.is_set() or child.is_set():
                    continue
                emit(
                    context,
                    "waiting",
                    console=console,
                    elapsed_s=round(monotonic() - started, 3),
                    api_tokens="unknown",
                )

    emit(context, "started", **data)
    thread = threading.Thread(target=heartbeat, daemon=True, name="runtime-heartbeat")
    thread.start()
    try:
        yield
    except BaseException as exc:
        with event_lock:
            stop.set()
            emit(
                context,
                "failed" if isinstance(exc, ComponentError) else "interrupted",
                elapsed_s=round(monotonic() - started, 3),
                category=exc.category
                if isinstance(exc, ComponentError)
                else type(exc).__name__,
            )
        raise
    else:
        with event_lock:
            stop.set()
            emit(context, "completed", elapsed_s=round(monotonic() - started, 3))
    finally:
        stop.set()
        thread.join(timeout=1.0)
        _context.reset(token)
        _child_spans.reset(child_token)
        if parent is not None:
            parent.clear()
