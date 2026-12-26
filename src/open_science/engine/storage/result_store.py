"""SQLite-backed result store and atomic JSON sidecars."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar, cast

from open_science.core.contracts import (
    SCHEMA_VERSION,
    Checkpoint,
    Contract,
    CostEvent,
    RoundModuleInput,
    RunConfig,
    canonical_json,
    digest,
)
from open_science.core.rules.invariants import ContractViolation
from open_science.engine.storage.flow_inputs import (
    RoundModuleInputRefs,
    freeze_input,
    hydrate_input,
)
from open_science.engine.storage.references import check_embedded

from . import state_payloads

T = TypeVar("T", bound=Contract)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical_json(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class ResultStore:
    """SQLite is authoritative. JSON files are reproducible projections."""

    def __init__(self, root: Path, *, create: bool = False) -> None:
        self.root = root.resolve()
        if create:
            if self.root.exists() and any(self.root.iterdir()):
                raise FileExistsError("output directory must be empty for a new run")
            self.root.mkdir(parents=True, exist_ok=True)
            # Exclusive creation prevents an accidental overwrite of an existing run.
            marker = self.root / "state.sqlite"
            marker.open("xb").close()
        elif not (self.root / "state.sqlite").is_file():
            raise ValueError("run database does not exist")
        self.db = sqlite3.connect(self.root / "state.sqlite", timeout=0.2)
        if not create:
            try:
                row = self.db.execute(
                    "SELECT body FROM meta WHERE key='config'"
                ).fetchone()
                version = json.loads(row[0]).get("schema_version") if row else None
                if version != SCHEMA_VERSION:
                    raise ValueError(
                        f"Unsupported run schema {version!r}; expected "
                        f"{SCHEMA_VERSION}. Start a new run."
                    )
            except BaseException:
                self.db.close()
                raise
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        if create:
            self.db.executescript("""
                CREATE TABLE records (
                    kind TEXT NOT NULL, id TEXT NOT NULL, body TEXT NOT NULL,
                    PRIMARY KEY(kind, id));
                CREATE INDEX records_candidate ON records
                    (kind, json_extract(body, '$.candidate_id'));
                CREATE INDEX records_owner ON records
                    (kind, json_extract(body, '$.owner_id'));
                CREATE TABLE meta (key TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE checkpoints (
                    revision INTEGER PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE logs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT NOT NULL);
            """)
            self.db.commit()
        self._in_transaction = False
        self._snapshot_cursors: tuple[int, int] | None = None

    def close(self) -> None:
        self.db.close()

    def checkpoint_revision(self) -> int:
        row = self.db.execute("SELECT MAX(revision) FROM checkpoints").fetchone()
        return -1 if row[0] is None else int(row[0])

    @contextmanager
    def transaction(self, *, expected_revision: int | None = None) -> Iterator[None]:
        if self._in_transaction:
            raise RuntimeError("nested transactions are not supported")
        self.db.execute("BEGIN IMMEDIATE")
        self._in_transaction = True
        try:
            if (
                expected_revision is not None
                and self.checkpoint_revision() != expected_revision
            ):
                raise ContractViolation("checkpoint revision changed before commit")
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self._in_transaction = False

    def snapshot(self, *, allow_open_transaction: bool = False) -> ResultStore:
        """Copy facts to a private SQLite database for outside-I/O work.

        Batch branches start from the same round state while the round
        transaction is open.  SQLite's backup API waits on that write
        transaction, so the open-transaction path copies tables inside the
        connection instead.  Branch writes stay private until the ordered
        merge.
        """
        if self._in_transaction and not allow_open_transaction:
            raise RuntimeError("cannot snapshot an open transaction")
        staged = object.__new__(ResultStore)
        staged.root = self.root
        # Private snapshots may be handed to a worker thread (ordered parallel
        # commits); the connection itself is never used by two threads at once.
        staged.db = sqlite3.connect(":memory:", check_same_thread=False)
        if self._in_transaction:
            self._copy_tables(staged.db)
        else:
            self.db.backup(staged.db)
        staged._in_transaction = False
        staged._snapshot_cursors = (
            int(
                staged.db.execute(
                    "SELECT COALESCE(MAX(rowid), 0) FROM records"
                ).fetchone()[0]
            ),
            int(
                staged.db.execute("SELECT COALESCE(MAX(seq), 0) FROM logs").fetchone()[
                    0
                ]
            ),
        )
        return staged

    def _copy_tables(self, destination: sqlite3.Connection) -> None:
        """Clone the visible database state without the backup API.

        Called while this connection holds the round's write transaction.
        All tables, indexes and rows are copied; AUTOINCREMENT bookkeeping is
        preserved by copying ``logs.seq`` explicitly.
        """
        objects = list(
            self.db.execute(
                "SELECT type, name, sql FROM sqlite_master "
                "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
                "ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END"
            )
        )
        for kind, name, sql in objects:
            if kind != "table":
                continue
            destination.execute(sql)
            columns = [row[1] for row in self.db.execute(f"PRAGMA table_info({name})")]
            column_list = ", ".join(columns)
            placeholders = ", ".join("?" for _ in columns)
            rows = self.db.execute(f"SELECT {column_list} FROM {name}").fetchall()
            destination.executemany(
                f"INSERT INTO {name} ({column_list}) VALUES ({placeholders})", rows
            )
        for kind, _name, sql in objects:
            if kind == "index":
                destination.execute(sql)
        destination.commit()

    def apply_snapshot(self, staged: ResultStore, *, expected_revision: int) -> None:
        """Seal validated staged writes under a checkpoint compare-and-swap."""
        self._require_transaction()
        if self.checkpoint_revision() != expected_revision:
            raise ContractViolation("checkpoint revision changed before commit")
        cursors = staged._snapshot_cursors
        if cursors is None:
            raise ValueError("source is not a staged snapshot")
        record_cursor, log_cursor = cursors
        current_records = self.db.execute(
            "SELECT COALESCE(MAX(rowid), 0) FROM records"
        ).fetchone()[0]
        if current_records != record_cursor:
            raise ContractViolation("run records changed before staged commit")
        for kind, record_id, body in staged.db.execute(
            "SELECT kind, id, body FROM records WHERE rowid > ? ORDER BY rowid",
            (record_cursor,),
        ):
            self.db.execute(
                "INSERT INTO records(kind, id, body) VALUES (?, ?, ?)",
                (kind, record_id, body),
            )
        current_logs = self.db.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM logs"
        ).fetchone()[0]
        if current_logs != log_cursor:
            raise ContractViolation("run logs changed before staged commit")
        for (body,) in staged.db.execute(
            "SELECT body FROM logs WHERE seq > ? ORDER BY seq", (log_cursor,)
        ):
            self.db.execute("INSERT INTO logs(body) VALUES (?)", (body,))

    def merge_snapshot(self, staged: ResultStore) -> None:
        """Append a private snapshot's new facts without a cursor compare-and-swap.

        ``apply_snapshot`` seals one canonical round and therefore demands that
        the run did not move meanwhile.  Parallel work runs against private
        snapshots and commits in request order; the run may have advanced since
        each snapshot was taken.  Records stay immutable and content-addressed:
        re-inserting an identical row is a no-op, while the same key with a
        different body is a contract violation.  Logs are append-only.
        """
        self._require_transaction()
        cursors = staged._snapshot_cursors
        if cursors is None:
            raise ValueError("source is not a staged snapshot")
        record_cursor, log_cursor = cursors
        for kind, record_id, body in staged.db.execute(
            "SELECT kind, id, body FROM records WHERE rowid > ? ORDER BY rowid",
            (record_cursor,),
        ):
            existing = self.db.execute(
                "SELECT body FROM records WHERE kind=? AND id=?",
                (kind, record_id),
            ).fetchone()
            if existing is not None:
                if existing[0] != body:
                    raise ContractViolation(
                        f"conflicting parallel write for {kind}/{record_id}"
                    )
                continue
            self.db.execute(
                "INSERT INTO records(kind, id, body) VALUES (?, ?, ?)",
                (kind, record_id, body),
            )
        for (body,) in staged.db.execute(
            "SELECT body FROM logs WHERE seq > ? ORDER BY seq", (log_cursor,)
        ):
            self.db.execute("INSERT INTO logs(body) VALUES (?)", (body,))

    def _require_transaction(self) -> None:
        if not self._in_transaction:
            raise RuntimeError("writes require an explicit transaction")

    @property
    def in_transaction(self) -> bool:
        return self._in_transaction

    def put(self, kind: str, record_id: str, value: Contract) -> None:
        self._require_transaction()
        value = type(value).model_validate_json(value.model_dump_json())
        check_embedded(self, kind, value)
        if kind == "module_inputs" and isinstance(value, RoundModuleInput):
            value = freeze_input(self, value)
        body = canonical_json(value.model_dump(mode="json"))
        body = state_payloads.encode(self, kind, body)
        existing = self.db.execute(
            "SELECT body FROM records WHERE kind=? AND id=?", (kind, record_id)
        ).fetchone()
        if existing is not None:
            if existing[0] != body:
                raise ContractViolation(
                    f"cannot overwrite immutable {kind}/{record_id}"
                )
            return
        self.db.execute("INSERT INTO records VALUES (?, ?, ?)", (kind, record_id, body))

    def get(self, kind: str, record_id: str, model: type[T]) -> T:
        row = self.db.execute(
            "SELECT body FROM records WHERE kind=? AND id=?", (kind, record_id)
        ).fetchone()
        if row is None:
            raise ContractViolation(f"missing reference: {kind}/{record_id}")
        return self._decode(kind, row[0], model)

    def _decode(self, kind: str, body: str, model: type[T]) -> T:
        if kind == "module_inputs" and model is RoundModuleInput:
            raw = json.loads(body)
            if raw.get("storage_format") == "module-input-refs-v1":
                return cast(
                    T,
                    hydrate_input(self, RoundModuleInputRefs.model_validate_json(body)),
                )
        return model.model_validate_json(state_payloads.decode(self, kind, body))

    def contains(self, kind: str, record_id: str) -> bool:
        return (
            self.db.execute(
                "SELECT 1 FROM records WHERE kind=? AND id=?", (kind, record_id)
            ).fetchone()
            is not None
        )

    def record_count(self, kind: str) -> int:
        """Count rows in this snapshot without decoding every historical payload."""
        row = self.db.execute(
            "SELECT COUNT(*) FROM records WHERE kind=?", (kind,)
        ).fetchone()
        return int(row[0])

    def records(self, kind: str, model: type[T]) -> tuple[T, ...]:
        return tuple(self.iter_records(kind, model))

    def iter_records(self, kind: str, model: type[T]) -> Iterator[T]:
        """Hydrate large histories one record at a time, including module inputs."""
        for row in self.db.execute(
            "SELECT body FROM records WHERE kind=? ORDER BY rowid", (kind,)
        ):
            yield self._decode(kind, row[0], model)

    def records_for_candidate(
        self, kind: str, candidate_id: str, model: type[T]
    ) -> tuple[T, ...]:
        """Decode only this candidate's facts, preserving insertion order."""
        return tuple(
            self._decode(kind, row[0], model)
            for row in self.db.execute(
                "SELECT body FROM records WHERE kind=? "
                "AND json_extract(body, '$.candidate_id')=? ORDER BY rowid",
                (kind, candidate_id),
            )
        )

    def latest(self, kind: str, model: type[T]) -> T | None:
        """Read the most recently inserted fact without decoding its history."""
        row = self.db.execute(
            "SELECT body FROM records WHERE kind=? ORDER BY rowid DESC LIMIT 1",
            (kind,),
        ).fetchone()
        return self._decode(kind, row[0], model) if row is not None else None

    def cost_events_for(self, owner_id: str) -> tuple[CostEvent, ...]:
        """Resolve one experiment's receipts without decoding unrelated history."""
        return tuple(
            CostEvent.model_validate_json(row[0])
            for row in self.db.execute(
                "SELECT body FROM records WHERE kind='cost_events' "
                "AND json_extract(body, '$.owner_id')=? ORDER BY rowid",
                (owner_id,),
            )
        )

    def set_meta(self, key: str, value: Contract | dict[str, Any]) -> None:
        self._require_transaction()
        body = value.model_dump(mode="json") if isinstance(value, Contract) else value
        self.db.execute("INSERT INTO meta VALUES (?, ?)", (key, canonical_json(body)))

    def config(self) -> RunConfig:
        row = self.db.execute("SELECT body FROM meta WHERE key='config'").fetchone()
        if row is None:
            raise ContractViolation("run has no config")
        return RunConfig.model_validate_json(row[0])

    def meta(self, key: str) -> dict[str, Any]:
        row = self.db.execute("SELECT body FROM meta WHERE key=?", (key,)).fetchone()
        if row is None:
            raise ContractViolation(f"missing metadata: {key}")
        value: dict[str, Any] = json.loads(row[0])
        return value

    def checkpoint(self) -> Checkpoint:
        row = self.db.execute(
            "SELECT body FROM checkpoints ORDER BY revision DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise ContractViolation("run has no committed checkpoint")
        return Checkpoint.model_validate_json(
            state_payloads.decode(self, "checkpoint", row[0])
        )

    def save_checkpoint(self, state: Checkpoint) -> None:
        self._require_transaction()
        previous = self.db.execute("SELECT MAX(revision) FROM checkpoints").fetchone()[
            0
        ]
        self.db.execute(
            "INSERT INTO checkpoints VALUES (?, ?)",
            (
                0 if previous is None else previous + 1,
                state_payloads.encode(self, "checkpoint", state.model_dump_json()),
            ),
        )

    def log(self, event: dict[str, Any]) -> None:
        self._require_transaction()
        self.db.execute("INSERT INTO logs(body) VALUES (?)", (canonical_json(event),))

    def export(self) -> dict[str, Any]:
        state = self.checkpoint()
        config = self.config()
        if config.content_digest() != state.config_digest:
            raise ContractViolation("stored config/checkpoint digest mismatch")
        rows = self.db.execute("SELECT body FROM meta WHERE key='manifest'").fetchone()
        if rows is None:
            raise ContractViolation("run has no manifest")
        atomic_json(self.root / "manifest.json", json.loads(rows[0]))
        atomic_json(self.root / "resolved_config.json", config.model_dump(mode="json"))
        atomic_json(
            self.root / "checkpoints/latest.json", state.model_dump(mode="json")
        )
        kinds = self.db.execute("SELECT DISTINCT kind FROM records").fetchall()
        for (kind,) in kinds:
            if kind == "state_payloads":
                continue
            path = self.root / "exports" / f"{kind}.jsonl"
            path.parent.mkdir(exist_ok=True)
            lines = self.db.execute(
                "SELECT body FROM records WHERE kind=? ORDER BY rowid", (kind,)
            ).fetchall()
            path.write_text(
                "".join(
                    state_payloads.decode(self, kind, row[0]) + "\n" for row in lines
                ),
                encoding="utf-8",
            )
        atomic_json(
            self.root / "exports/archive.json", state.archive.model_dump(mode="json")
        )
        log_path = self.root / "logs/events.jsonl"
        log_path.parent.mkdir(exist_ok=True)
        log_path.write_text(
            "".join(
                row[0] + "\n"
                for row in self.db.execute("SELECT body FROM logs ORDER BY seq")
            ),
            encoding="utf-8",
        )
        candidates_with_failures = [
            row[0]
            for row in self.db.execute(
                "SELECT json_extract(body, '$.candidate_id') AS candidate_id "
                "FROM records WHERE kind='failures' "
                "GROUP BY candidate_id ORDER BY MIN(rowid)"
            )
        ]
        completed_ids: set[str] = set()
        failed_ids: set[str] = set()
        recovered_ids: set[str] = set()
        failed_attempts = 0
        for cid, final, last_status, termination, attempt_failures in self.db.execute(
            "SELECT json_extract(body, '$.candidate_id'), "
            "json_extract(body, '$.final_implementation_id'), "
            "json_extract(body, '$.attempts[#-1].status'), "
            "json_extract(body, '$.termination_reason'), "
            "(SELECT COUNT(*) FROM json_each(records.body, '$.attempts') "
            "WHERE json_extract(value, '$.status')='failed') "
            "FROM records WHERE kind='experiment_results' ORDER BY rowid"
        ):
            failed_attempts += attempt_failures
            if final is not None and last_status == "completed" and termination is None:
                completed_ids.add(cid)
                if attempt_failures:
                    recovered_ids.add(cid)
            else:
                failed_ids.add(cid)
        failed_ids.update(set(candidates_with_failures) - completed_ids)
        summary: dict[str, Any] = {
            "run_id": state.run_id,
            "schema_version": state.schema_version,
            "mode": json.loads(rows[0])["mode"],
            "status": state.status,
            "stop_reason": state.stop_reason,
            "completed_rounds": state.next_round,
            "candidates": len(state.candidate_ids),
            "failures": len(state.failure_ids),
            "failure_records": len(state.failure_ids),
            "failed_attempts": failed_attempts,
            "failed_candidates": len(failed_ids),
            "failed_candidate_ids": sorted(failed_ids),
            "recovered_candidates": len(recovered_ids),
            "recovered_candidate_ids": sorted(recovered_ids),
            "archive_entries": len(state.archive.entries),
            "archived_candidates": sum(
                len(e.candidate_ids) for e in state.archive.entries
            ),
            "cost_ledger": state.cost_ledger.model_dump(mode="json"),
            "elapsed_s": state.elapsed_s,
            "config_digest": digest(config.model_dump(mode="json")),
        }
        if (self.root / "operations.sqlite").exists():
            from open_science.engine.runtime.operation_journal import (
                OperationJournal,
                add_usage,
            )

            journal = OperationJournal(self.root)
            try:
                operations = journal.entries()
                committed = {
                    json.loads(row[0])["operation_id"]
                    for row in self.db.execute(
                        "SELECT body FROM records WHERE kind='cost_events'"
                    )
                }
                pending = {
                    key: item
                    for key, item in operations.items()
                    if key not in committed
                }
                from open_science.core.contracts import ResourceUsage

                summary["uncommitted_usage"] = add_usage(
                    ResourceUsage.model_validate(item["usage"])
                    for item in pending.values()
                    if "usage" in item
                ).model_dump(mode="json")
                summary["uncertain_operations"] = [
                    key for key, item in pending.items() if item["status"] == "started"
                ]
                summary["unresolved_usage_bounds"] = add_usage(
                    ResourceUsage.model_validate(item["usage_bound"])
                    for item in pending.values()
                    if item["status"] == "started"
                ).model_dump(mode="json")
            finally:
                journal.close()
            # An outer module may crash between two LLM repairs. Paid child
            # receipts are known usage even when the outer operation is started.
            services = self.root / "services"
            if (services / "operations.sqlite").is_file():
                service_journal = OperationJournal(services)
                try:
                    by_parent: dict[str, list[ResourceUsage]] = {}
                    for operation_id, item in service_journal.entries().items():
                        parent_id = operation_id.rsplit("/llm/", 1)[0]
                        if parent_id not in committed and "usage" in item:
                            by_parent.setdefault(parent_id, []).append(
                                ResourceUsage.model_validate(item["usage"])
                            )
                finally:
                    service_journal.close()
                for parent_id, receipts in by_parent.items():
                    actual = add_usage(receipts)
                    known = operations.get(parent_id, {}).get("usage", {})
                    for key in ("tokens", "llm_calls"):
                        summary["uncommitted_usage"][key] += max(
                            0, getattr(actual, key) - known.get(key, 0)
                        )
        atomic_json(self.root / "summary.json", summary)
        return summary
