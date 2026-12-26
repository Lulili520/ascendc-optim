"""Durable call outcomes independent of the round transaction."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol, TypeVar

from open_science.core.contracts import Contract, ResourceUsage, digest
from open_science.core.protocols.components import (
    BaseComponent,
    OperationContext,
)
from open_science.core.protocols.errors import (
    ComponentError,
    RecoveredFailure,
    UncertainOperationError,
)
from open_science.core.rules.invariants import ContractViolation
from open_science.engine.runtime.telemetry import (
    current_operation,
    emit,
    operation_span,
)

T = TypeVar("T", bound=Contract)


class UsageBound(Protocol):
    """A component or client that declares its projected resource bound."""

    usage_bound: ResourceUsage


def recorded_usage(result: object) -> ResourceUsage | None:
    """Only drafts and receipts report usage; aggregates own stored CostEvents."""
    value = getattr(result, "usage", None)
    return value if isinstance(value, ResourceUsage) else None


def add_usage(items: Iterable[ResourceUsage]) -> ResourceUsage:
    totals = {name: 0 for name in ResourceUsage.model_fields}
    for item in items:
        for name in totals:
            totals[name] += int(getattr(item, name))
    return ResourceUsage(**totals)


class OperationJournal:
    """Durable receipts safe to use from parallel round branches.

    Each thread gets its own SQLite connection. WAL lets branch receipts be
    written concurrently while the main thread reads committed facts.
    """

    def __init__(self, root: Path) -> None:
        self.path = root / "operations.sqlite"
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        db = self._connect()
        self._local.db = db
        db.execute("""CREATE TABLE IF NOT EXISTS operations (
            id TEXT PRIMARY KEY, signature TEXT NOT NULL,
            status TEXT NOT NULL, body TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS branch_order (
            batch TEXT NOT NULL, position INTEGER NOT NULL,
            PRIMARY KEY(batch,position))""")
        db.commit()

    def branch_order(self, batch: str) -> tuple[int, ...]:
        return tuple(
            row[0]
            for row in self.db.execute(
                "SELECT position FROM branch_order WHERE batch=? ORDER BY rowid",
                (batch,),
            )
        )

    def record_branch(self, batch: str, position: int) -> None:
        with self.db:
            self.db.execute("INSERT INTO branch_order VALUES (?,?)", (batch, position))

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0, check_same_thread=False)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA busy_timeout=5000")
        with self._lock:
            self._connections.append(db)
        return db

    @property
    def db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            db = self._connect()
            self._local.db = db
        return db

    @db.setter
    def db(self, value: sqlite3.Connection) -> None:
        # Tests and recovery tools may substitute a database handle.
        self._local.db = value

    def close(self) -> None:
        with self._lock:
            connections, self._connections = self._connections, []
        for db in connections:
            db.close()
        self._local = threading.local()

    def entry(self, operation_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT body, status, signature FROM operations WHERE id=?", (operation_id,)
        ).fetchone()
        if row is None:
            return None
        body: dict[str, Any] = json.loads(row[0])
        body.update(status=row[1], signature=row[2])
        return body

    def entries(self) -> dict[str, dict[str, Any]]:
        return {
            row[0]: self.entry(row[0]) or {}
            for row in self.db.execute("SELECT id FROM operations ORDER BY rowid")
        }

    def record_usage(self, operation_id: str, usage: ResourceUsage) -> None:
        """Attach measured usage to a completed entry that reported only receipts.

        Aggregates such as ``ExperimentResult`` no longer embed usage; their
        receipts are stored facts, so the caller resolves the totals and the
        journal keeps the same recovery and budget bookkeeping as other outputs.
        """
        previous = self.entry(operation_id)
        if previous is None or previous["status"] != "completed":
            raise ContractViolation("usage recorded before the operation completed")
        body = {
            key: value
            for key, value in previous.items()
            if key not in ("status", "signature")
        }
        body["usage"] = usage.model_dump(mode="json")
        self._save(operation_id, previous["signature"], "completed", body)

    def _save(
        self, operation_id: str, signature: str, status: str, body: dict[str, Any]
    ) -> None:
        values = (operation_id, signature, status, json.dumps(body, allow_nan=False))
        for attempt in range(3):
            try:
                self.db.execute(
                    "INSERT OR REPLACE INTO operations VALUES (?, ?, ?, ?)", values
                )
                self.db.commit()
                return
            except sqlite3.OperationalError as exc:
                self.db.rollback()
                code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
                if (
                    code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                    or attempt == 2
                ):
                    raise
                context = current_operation()
                if context is not None:
                    emit(
                        context.model_copy(update={"operation_id": operation_id}),
                        "persistence_retry",
                        attempt=attempt + 1,
                        category="sqlite_busy",
                    )
                # Retry only this exact receipt write, never the external call.
                time.sleep(0.05 * (attempt + 1))

    def invoke(
        self,
        component: BaseComponent,
        context: OperationContext,
        inputs: object,
        model: type[T],
        call: Callable[[], T],
    ) -> T:
        """Persist validated API outcomes; revalidate persisted/recovered data.

        The callback owns live input/output validation. This layer only checks
        the live result type, avoiding a second serialization/validation pass.
        """
        descriptor = component.describe()
        signature = digest(
            {
                "component": descriptor.model_dump(mode="json"),
                "context": context.model_dump(mode="json"),
                "inputs": inputs,
            }
        )
        previous = self.entry(context.operation_id)
        if previous is not None:
            if previous["signature"] != signature:
                raise ContractViolation("journal inputs or component version changed")
            if previous["status"] == "completed":
                emit(context, "receipt_reused")
                return model.model_validate_json(json.dumps(previous["result"]))
            if previous["status"] == "failed":
                raise ComponentError(
                    previous["error"],
                    details=previous["details"],
                    usage=ResourceUsage.model_validate(previous["usage"]),
                    **previous.get("error_metadata", {}),
                )
            if not descriptor.replay_safe:
                try:
                    recovered = component.recover(context)
                except RecoveredFailure as exc:
                    self._save(
                        context.operation_id,
                        signature,
                        "failed",
                        {
                            "component": descriptor.model_dump(mode="json"),
                            "usage_bound": descriptor.usage_bound.model_dump(
                                mode="json"
                            ),
                            "error": str(exc),
                            "details": exc.details,
                            "error_metadata": exc.metadata(),
                            "usage": exc.usage.model_dump(mode="json"),
                        },
                    )
                    raise
                except Exception as exc:
                    raise UncertainOperationError(
                        f"Receipt lookup failed for {context.operation_id}; "
                        "the original operation still has an unknown outcome."
                    ) from exc
                if recovered is not None:
                    result = model.model_validate_json(recovered.model_dump_json())
                    body: dict[str, Any] = {
                        "component": descriptor.model_dump(mode="json"),
                        "usage_bound": descriptor.usage_bound.model_dump(mode="json"),
                        "result": result.model_dump(mode="json"),
                    }
                    usage = recorded_usage(result)
                    if usage is not None:
                        body["usage"] = usage.model_dump(mode="json")
                    self._save(
                        context.operation_id,
                        signature,
                        "completed",
                        body,
                    )
                    return result
                raise UncertainOperationError(
                    f"Outcome unknown for {context.operation_id}; "
                    "automatic replay blocked. "
                    "Reconcile the external operation before starting another run."
                )
        body = {
            "component": descriptor.model_dump(mode="json"),
            "usage_bound": descriptor.usage_bound.model_dump(mode="json"),
        }
        self._save(context.operation_id, signature, "started", body)
        try:
            with operation_span(context, component=descriptor.name):
                result = call()
            if not isinstance(result, model):
                raise ContractViolation(
                    "operation callback returned the wrong result type"
                )
        except ComponentError as exc:
            self._save(
                context.operation_id,
                signature,
                "failed",
                {
                    **body,
                    "error": str(exc),
                    "details": exc.details,
                    "error_metadata": exc.metadata(),
                    "usage": exc.usage.model_dump(mode="json"),
                },
            )
            raise
        usage = recorded_usage(result)
        completed: dict[str, Any] = {
            **body,
            "result": result.model_dump(mode="json"),
        }
        if usage is not None:
            completed["usage"] = usage.model_dump(mode="json")
            emit(context, "usage_recorded", **usage.model_dump())
        self._save(context.operation_id, signature, "completed", completed)
        return result

    def record_failure(
        self,
        component: BaseComponent,
        context: OperationContext,
        inputs: object,
        error: ComponentError,
    ) -> None:
        """Persist a failed stage that ended before any inner operation started.

        An existing entry (started or failed) is left untouched: it already
        records the attempt that failed. Otherwise the stage itself becomes the
        durable failure the host's cost reconciliation expects.
        """

        if self.entry(context.operation_id) is not None:
            return
        descriptor = component.describe()
        signature = digest(
            {
                "component": descriptor.model_dump(mode="json"),
                "context": context.model_dump(mode="json"),
                "inputs": inputs,
            }
        )
        self._save(
            context.operation_id,
            signature,
            "failed",
            {
                "component": descriptor.model_dump(mode="json"),
                "usage_bound": descriptor.usage_bound.model_dump(mode="json"),
                "error": str(error),
                "details": error.details,
                "error_metadata": error.metadata(),
                "usage": error.usage.model_dump(mode="json"),
            },
        )

    def projected_usage(self, calls: Iterable[tuple[str, UsageBound]]) -> ResourceUsage:
        items = []
        for operation_id, component in calls:
            previous = self.entry(operation_id)
            items.append(
                ResourceUsage.model_validate(previous["usage"])
                if previous and "usage" in previous
                else component.usage_bound
            )
        return add_usage(items)

    def exceeded_bounds(self) -> bool:
        return any(
            any(
                entry["usage"][name] > entry["usage_bound"][name]
                for name in ResourceUsage.model_fields
                if (
                    name != "tokens"
                    or entry["component"].get("token_usage_bounded", True)
                )
                and (
                    name != "llm_calls"
                    or entry["component"].get("llm_calls_bounded", True)
                )
            )
            for entry in self.entries().values()
            if "usage" in entry
        )
