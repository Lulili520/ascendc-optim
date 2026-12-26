"""One writer for run state. Other processes only publish immutable inbox files."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue

from open_science.core.protocols.workflow import Delivery, Message
from open_science.core.schemas.common import Contract
from open_science.engine.storage.result_store import ResultStore, atomic_json


class InboxEntry(Contract):
    message: Message
    command: Literal["pause", "stop"] | None = None


class WorkflowProgress(Contract):
    round_index: int
    state: dict[str, JsonValue] = Field(default_factory=dict)
    question: str | None = None
    question_id: str | None = None
    finish: str | None = None


def submit(
    root: Path,
    kind: str,
    text: str = "",
    *,
    target: str = "all",
    reply_to: str | None = None,
) -> str:
    if not (root / "state.sqlite").is_file():
        raise ValueError("Expected an existing run directory")
    if kind not in {"pause", "stop", "message", "reply"}:
        raise ValueError("Unknown interaction")
    if (kind == "reply") != bool(reply_to):
        raise ValueError("Only replies require a question ID")
    status = question(root)
    if status["status"] in ("completed", "stopped"):
        raise ValueError("Run has already ended")
    ident = uuid.uuid4().hex
    if reply_to:
        progress = status["progress"]
        if not isinstance(progress, dict) or progress.get("question_id") != reply_to:
            raise ValueError("No matching question")
        if target not in ("workflow", "all"):
            raise ValueError("Replies must address the workflow or all modules")
        ident = uuid.uuid5(uuid.NAMESPACE_URL, reply_to).hex
    entry = InboxEntry.model_validate(
        {
            "command": kind if kind in {"pause", "stop"} else None,
            "message": {
                "id": ident,
                "text": kind if kind in {"pause", "stop"} else text.strip(),
                "target": target,
                "reply_to": reply_to,
            },
        }
    )
    directory = root / "inbox"
    directory.mkdir(exist_ok=True)
    path = directory / f"{ident}.json"
    if reply_to:
        # Publish the complete reply exclusively, even with concurrent writers.
        temporary = directory / f"{uuid.uuid4().hex}.pending"
        atomic_json(temporary, entry.model_dump(mode="json"))
        try:
            path.hardlink_to(temporary)
        except FileExistsError as exc:
            raise ValueError("Question already answered") from exc
        finally:
            temporary.unlink(missing_ok=True)
    else:
        atomic_json(path, entry.model_dump(mode="json"))
    return ident


def pending(store: ResultStore) -> tuple[InboxEntry, ...]:
    entries = []
    for path in sorted((store.root / "inbox").glob("*.json")):
        if store.contains("inbox_consumed", path.stem):
            continue
        entry = InboxEntry.model_validate_json(path.read_bytes())
        if entry.message.id != path.stem:
            raise ValueError("Inbox ID mismatch")
        entries.append(entry)
    return tuple(entries)


def boundary(
    store: ResultStore, index: int, entries: tuple[InboxEntry, ...]
) -> tuple[str | None, Delivery]:
    """Freeze advice once per intent. Commands never alter a frozen request."""
    commands = [e for e in entries if e.command]
    if commands:
        return (
            "user_stop" if any(e.command == "stop" for e in commands) else "user_pause"
        ), Delivery(round_index=index, messages=())
    key = str(index)
    if store.contains("workflow_inputs", key):
        return None, store.get("workflow_inputs", key, Delivery)
    if store.contains("round_intents", f"{store.checkpoint().run_id}/{index}"):
        return None, Delivery(round_index=index, messages=())
    prior = store.latest("workflow_progress", WorkflowProgress)
    question = prior.question_id if prior and prior.round_index == index - 1 else None
    replies = [e for e in entries if e.message.reply_to == question and question]
    if question and not replies:
        return "waiting_for_reply", Delivery(round_index=index, messages=())
    accepted = [e.message for e in entries if not e.message.reply_to][:64]
    if replies:
        accepted.append(replies[0].message)
    return None, Delivery(round_index=index, messages=tuple(accepted))


def freeze(store: ResultStore, delivery: Delivery) -> None:
    if delivery.messages:
        store.put("workflow_inputs", str(delivery.round_index), delivery)
        for message in delivery.messages:
            store.put("inbox_consumed", message.id, InboxEntry(message=message))


def question(root: Path) -> dict[str, object]:
    import sqlite3
    from contextlib import closing

    path = (root / "state.sqlite").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        row = db.execute(
            "SELECT body FROM records WHERE kind='workflow_progress' "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        current = db.execute(
            "SELECT body FROM checkpoints ORDER BY revision DESC LIMIT 1"
        ).fetchone()
    checkpoint = json.loads(current[0]) if current else {}
    return {
        "progress": json.loads(row[0]) if row else None,
        "status": checkpoint.get("status"),
        "stop_reason": checkpoint.get("stop_reason"),
        "completed_rounds": checkpoint.get("next_round"),
    }
