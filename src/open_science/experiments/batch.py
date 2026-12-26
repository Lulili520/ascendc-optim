"""Serial per-operator OpenRSI runs with a frozen queue and resumable progress."""

import fcntl
import subprocess
from collections import Counter

from open_science.core.files import now, read, save

FINISHED = {
    "no_strategy",
    "no_improvement",
    "four_accepted",
    "fixed_rounds",
    "budget_exhausted",
}


def queue(rows, case, baseline, limit):
    if limit < 1:
        raise ValueError("评测预算必须为正整数")
    tasks = []
    for row in rows:
        selected = case if case is not None else row["pilot"] or 1
        if not row["source"] or selected not in {
            item["case_id"] for item in row["cases"]
        }:
            raise ValueError(f"{row['operator']} 缺少基线源码或用例 {selected}")
        tasks.append(
            dict(
                operator=row["operator"],
                case=selected,
                provider=row["provider"],
                source=row["source"],
                revision=row["revision"],
            )
        )
    if not tasks or len(tasks) != len({t["operator"] for t in tasks}):
        raise ValueError("请选择一组不重复的算子")
    return dict(baseline=baseline, eval_limit=limit, tasks=tasks)


def conduct(root, plan, launch):
    """Only explicit restarts revisit an interrupted task. Never replan a terminal failure."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "batch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec, log = root / "queue.json", root / "progress.json"
        if spec.exists():
            if read(spec) != plan:
                raise ValueError("批次的源码、用例、设备或预算变化，请使用新的输出目录")
        else:
            if any(p.name != "batch.lock" for p in root.iterdir()):
                raise ValueError("请指定独立的批次目录")
            save(spec, plan)
        progress = read(log) if log.exists() else {}
        for task in plan["tasks"]:
            name = task["operator"]
            if progress.get(name, {}).get("state") in ("done", "failed"):
                continue
            output = root / name
            record = dict(task, state="running", started_at=now())
            progress[name] = record
            save(log, progress)
            try:
                resume = (output / "rsi/state.sqlite").is_file()
                result = launch(output, task, resume)
                if result["mode"] != "real" or any(
                    result[k] != task[k]
                    for k in ("operator", "case", "provider", "revision")
                ):
                    raise ValueError("实验结果与批次不一致")
                reason = result["reason"]
                if reason in FINISHED or (plan["baseline"] and reason is None):
                    state = "done"
                else:
                    state = "paused" if reason is None else "failed"
                record.update(
                    state=state,
                    reason=reason,
                    **{
                        k: result[k]
                        for k in ("baseline_us", "best_us", "version", "cost")
                    },
                )
            except (
                ValueError,
                OSError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as exc:
                record.update(state="failed", reason=str(exc))
            record["updated_at"] = now()
            save(log, progress)
        return dict(
            output=str(root),
            counts=dict(Counter(r["state"] for r in progress.values())),
        )
