"""Execute branches on private snapshots.

The default path merges in submission order. The rolling window merges on
completion and reuses the journaled order when replaying an interrupted batch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Generic, TypeVar

from open_science.engine.storage.result_store import ResultStore

T = TypeVar("T")


@dataclass(frozen=True)
class ParallelTaskOutcome(Generic[T]):
    """Outcome of one submitted task, indexed by submission position."""

    index: int
    value: T | None = None
    error: Exception | None = None
    committed: bool = False

    @property
    def succeeded(self) -> bool:
        return self.error is None


class OrderedParallelExecutor(Generic[T]):
    """Parallelize independent store tasks with an ordered atomic commit.

    A task that raises leaves no trace: its snapshot is discarded.  Successful
    snapshots are merged inside one transaction, so a conflicting write rolls
    back the whole batch rather than committing a partial order.
    """

    def __init__(self, store: ResultStore, *, workers: int = 4) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.store = store
        self.workers = workers

    @staticmethod
    def _run_one(
        task: Callable[[ResultStore], T],
        staged: ResultStore,
        auto_transaction: bool,
    ) -> tuple[T | None, Exception | None]:
        try:
            if auto_transaction:
                # Branch writes need the same explicit transaction discipline
                # as the authoritative store; a failed branch rolls its private
                # copy back and contributes nothing to the ordered merge.
                with staged.transaction():
                    return task(staged), None
            # Legacy tasks manage their own transactions on the snapshot.
            return task(staged), None
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            return None, exc

    def run_window(
        self,
        count: int,
        prepare: Callable[[int], Callable[[ResultStore], T]],
        admit: Callable[[int, T], None],
        *,
        replay: tuple[int, ...] = (),
        record: Callable[[int], None],
    ) -> None:
        """Merge one result before taking the next snapshot. Replay sealed order."""
        if not self.store.in_transaction or not 1 <= count <= 512:
            raise ValueError("window requires a transaction and 1..512 tasks")
        if len(set(replay)) != len(replay) or any(i < 0 or i >= count for i in replay):
            raise ValueError("invalid branch replay order")
        from concurrent.futures import Future
        from queue import SimpleQueue

        pending: dict[int, Future[T]] = {}
        snapshots: dict[int, ResultStore] = {}
        ready: SimpleQueue[int] = SimpleQueue()

        def notify(position: int) -> Callable[[Future[T]], None]:
            return lambda _: ready.put(position)

        def run(task: Callable[[ResultStore], T], snapshot: ResultStore) -> T:
            with snapshot.transaction():
                return task(snapshot)

        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                submitted = 0
                for index in range(count):
                    while submitted < count and len(pending) < self.workers:
                        pos = submitted
                        snapshot = self.store.snapshot(allow_open_transaction=True)
                        snapshots[pos] = snapshot
                        pending[pos] = pool.submit(run, prepare(pos), snapshot)
                        pending[pos].add_done_callback(notify(pos))
                        submitted += 1
                    if index < len(replay):
                        position = replay[index]
                        if position not in pending:
                            raise ValueError("replay exceeds the configured window")
                    else:
                        position = ready.get()
                        while position not in pending:
                            position = ready.get()
                    result = pending.pop(position).result()
                    if index >= len(replay):
                        record(position)
                    self.store.merge_snapshot(snapshots[position])
                    snapshots.pop(position).close()
                    admit(position, result)
        finally:
            for snapshot in snapshots.values():
                snapshot.close()

    def run_in_transaction(
        self,
        tasks: Sequence[Callable[[ResultStore], T]],
    ) -> tuple[ParallelTaskOutcome[T], ...]:
        """Run branch tasks and merge successful snapshots into the caller's
        open transaction, preserving submission order.

        The caller already holds the round transaction; a failed branch simply
        contributes nothing.  Branch record IDs must be disjoint.
        """
        if not self.store.in_transaction:
            raise RuntimeError("run_in_transaction requires an open transaction")
        return self._run(tasks, expected_revision=None, in_transaction=True)

    def run(
        self,
        tasks: Sequence[Callable[[ResultStore], T]],
        *,
        expected_revision: int | None = None,
    ) -> tuple[ParallelTaskOutcome[T], ...]:
        return self._run(
            tasks, expected_revision=expected_revision, in_transaction=False
        )

    def _run(
        self,
        tasks: Sequence[Callable[[ResultStore], T]],
        *,
        expected_revision: int | None,
        in_transaction: bool,
    ) -> tuple[ParallelTaskOutcome[T], ...]:
        if self.store.in_transaction and not in_transaction:
            raise RuntimeError("cannot parallelize work inside an open transaction")
        if len(tasks) > 512:
            raise ValueError("too many parallel tasks")
        if not tasks:
            return ()
        staged = [
            self.store.snapshot(allow_open_transaction=in_transaction) for _ in tasks
        ]
        outcomes: list[ParallelTaskOutcome[T]] = [
            ParallelTaskOutcome(index=index) for index in range(len(tasks))
        ]
        try:
            with ThreadPoolExecutor(max_workers=min(self.workers, len(tasks))) as pool:
                futures = {
                    pool.submit(self._run_one, task, snapshot, in_transaction): index
                    for index, (task, snapshot) in enumerate(
                        zip(tasks, staged, strict=True)
                    )
                }
                for future in as_completed(futures):
                    index = futures[future]
                    value, error = future.result()
                    outcomes[index] = ParallelTaskOutcome(
                        index=index, value=value, error=error
                    )
            if in_transaction:
                for snapshot, outcome in zip(staged, outcomes, strict=True):
                    if outcome.error is None:
                        self.store.merge_snapshot(snapshot)
            else:
                with self.store.transaction(expected_revision=expected_revision):
                    for snapshot, outcome in zip(staged, outcomes, strict=True):
                        if outcome.error is None:
                            self.store.merge_snapshot(snapshot)
            outcomes = [
                ParallelTaskOutcome(
                    index=item.index,
                    value=item.value,
                    error=item.error,
                    committed=item.succeeded,
                )
                for item in outcomes
            ]
            return tuple(outcomes)
        finally:
            for snapshot in staged:
                snapshot.close()
