"""Accumulate measured cases only. Rebuild JSON and CSV tables atomically."""

import collections
import csv
import datetime as dt
import hashlib
import statistics
import sys
import time
from pathlib import Path

from dispatch import assign, check_origin

from open_science.ascendc import contract as c

sys.path.insert(0, str(c.BENCH / "src"))
from kernel_eval.report.scoring import ScoringCalculator, per_case_sol_score
from kernel_eval.utils.baseline_resolver import resolve_hardware
from kernel_eval.utils.baseline_store import BaselineStore

from open_science.ascendc.npu.failure import category
from open_science.ascendc.npu.scoring import score_operator

root = Path(__file__).resolve().parent
q = c.read(root / "queue.json")
assert q["worker"] == c.device_version()
assert resolve_hardware("Ascend910B2C") == "910b2"
assert (
    hashlib.sha256((c.BENCH / "tasks/metadata/910b2.json").read_bytes()).hexdigest()
    == q["metadata_sha256"]
)
bs = BaselineStore(c.BENCH / "tasks", hardware="910b2")
bs.load()
calculator = ScoringCalculator(weights="2")
assert q["precision_protocol"] == c.PRECISION


def table(name, rows):
    p = root / (name + ".csv")
    tmp = p.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        out.writeheader()
        out.writerows(rows)
    tmp.replace(p)


def snapshot():
    ops = collections.defaultdict(list)
    cards = {int(i): [] for i in q["devices"]}
    states = [c.read(root / f"status-{card}.json")["state"] for card in cards]
    terminal = all(s in {"finished", "stopped", "incomplete"} for s in states)
    ready = {p.name for p in (root / "results").glob("*.json")}
    owners = c.read(root / "assignments.json")
    rows = []
    for task in q["tasks"]:
        t = assign(task, owners, q["devices"])
        k = f"{t['operator']}-{t['case']:02d}.json"
        r = dict(t, state="queued", elapsed_us=None, score_i=None, seconds=None)
        rows.append(r)
        ops[t["operator"]].append(r)
        if t["physical"] is not None:
            cards[t["physical"]].append(r)
        path = root / "results" / k
        if k in ready:
            assert t["physical"] is not None
            packet = c.read(path)
            assert packet["task"] == t
            check_origin(q, k, packet)
            r["worker"] = packet["worker"]
            a = packet["receipt"]
            r.update(
                seconds=round(packet["seconds"], 2),
                finished=packet["finished"],
                measurement_id=packet["measurement_id"],
                source_fingerprint=packet["fingerprint"],
            )
        else:
            continue
        if a.get("failure"):
            r.update(state=category(a), failure_type=a["detail"].get("failure_type"))
            continue
        assert (
            a["precision"]["precision_protocol"] == c.PRECISION
            and a["precision"]["checker_passed"] is True
        )
        lat = a["latency"]
        us = lat["elapsed_us"]
        assert (
            c.valid_samples(lat["step_kernel_us"], us)
            and lat["case_id"] == t["case"]
            and lat["operator"] == t["operator"]
        )
        assert (
            lat["soc"] == "Ascend910B2C"
            and lat["measurement_id"] == r["measurement_id"]
            and lat["source_fingerprint"] == r["source_fingerprint"]
        )
        b, h = bs.get_perf(t["rel"], t["case"]), bs.get_t_hw(t["rel"], t["case"])
        assert b == (t["baseline_perf_us"] or 0) and h == (t["t_hw_us"] or 0)
        s = per_case_sol_score(b, us, h, rel_path=t["rel"], metric="eq3")
        r.update(
            state="measured" if s is not None else "missing_anchor",
            elapsed_us=us,
            score_i=s,
            step_kernel_us=lat["step_kernel_us"],
            evidence_sha256=lat["evidence_sha256"],
            checker_metrics=a["precision"]["checker_metrics"],
            case_seed=a["precision"]["case_seed"],
        )
    totals = []
    scores = []
    for name, rr in ops.items():
        done = [x for x in rr if x["state"] != "queued"]
        item = dict(
            operator=name,
            physical=rr[0]["physical"],
            completed=len(done),
            measured=sum(x["elapsed_us"] is not None for x in rr),
            scored=sum(x["score_i"] is not None for x in rr),
            total_score=None,
        )
        if len(done) == 20 and all(
            x["state"]
            in {"measured", "missing_anchor", "precision_failed", "build_failed"}
            for x in rr
        ):
            score = score_operator(rr, calculator)
            scores.append(score)
            ag = vars(score)
            item.update(
                {
                    k: ag[k]
                    for k in (
                        "total_score",
                        "compilation_score",
                        "function_score",
                        "bonus_score",
                        "performance_score",
                    )
                }
            )
        totals.append(item)
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    devices = {}
    for card, rr in cards.items():
        times = [x["seconds"] for x in rr if x["seconds"] and x["seconds"] > 1]
        n = sum(x["state"] == "queued" for x in rr)
        avg = statistics.mean(times) if times else None
        devices[card] = dict(
            total=len(rr),
            completed=len(rr) - n,
            remaining=n,
            mean_seconds=avg,
            estimated_assigned_finish_beijing=(
                now + dt.timedelta(seconds=n * avg)
            ).isoformat(timespec="minutes")
            if avg and n
            else None,
        )
    stopped = all(s == "stopped" for s in states)
    remaining = sum(r["state"] == "queued" for r in rows)
    active = sum(s in {"running", "probe"} for s in states)
    elapsed = [r["seconds"] for r in rows if r["seconds"] and r["elapsed_us"]]
    eta = None
    if active and len(elapsed) >= 20 and remaining:
        eta = (
            now + dt.timedelta(seconds=statistics.mean(elapsed) * remaining / active)
        ).isoformat(timespec="minutes")
    if stopped:
        for item in devices.values():
            item["estimated_assigned_finish_beijing"] = None
    info = dict(
        state="stopped"
        if stopped
        else "finished"
        if not remaining
        else "incomplete"
        if terminal
        else "running",
        estimated_finish_beijing=eta,
        beijing=now.isoformat(timespec="seconds"),
        cases=len(rows),
        unassigned_cases=sum(r["physical"] is None for r in rows),
        counts=collections.Counter(r["state"] for r in rows),
        cards=devices,
        overall_score=calculator.calculate_overall_score(scores)
        if all(x["total_score"] is not None for x in totals)
        else None,
    )
    table("cases", rows)
    table("operators", totals)
    c.write(root / "progress.json", info)
    c.write(root / "inputs.json", dict(summary=info, cases=rows, operators=totals))
    print(info, flush=True)
    return terminal


while True:
    if snapshot() or "--once" in sys.argv:
        break
    time.sleep(45)
