"""Explore promising measured siblings without changing the incumbent or its evidence."""

import json
import subprocess
import tempfile
from pathlib import Path

from open_science.ascendc import contract as c
from open_science.ascendc.patches import diff
from open_science.core.files import read


def opportunities(facts, history):
    """Require paired five-case evidence on this exact incumbent, never inferred forecasts."""
    parent = facts["current_best"]["source_fingerprint"]
    used = {row["continued_from"] for row in history if "continued_from" in row}
    offered = {r.get("offered_branch") for r in history}
    trials = []
    for t in facts["history"]:
        if t["outcome"] == "faster":
            trials.clear()
        elif t.get("cases") and len(t["cases"]) == 5:
            trials.append(t)
    by_id = {r["attempt"]: r for r in history}
    eligible = []
    for t in trials:
        r = by_id.get(t["attempt"], {})
        if (
            r.get("outcome") != "no_improvement"
            or r.get("source") != t["source_fingerprint"]
            or r.get("review", {}).get("unconfirmed")
            or "continued_from" in r
            or t["attempt"] in offered
            or t["attempt"] in used
        ):
            continue
        # Keep mixed outcomes with meaningful local gains and bounded aggregate loss.
        ratios = [x["elapsed_us"] / x["parent_us"] for x in t["cases"]]
        if min(ratios) >= 0.95 or max(ratios) <= 1 or t["speedup"] < 0.9:
            continue
        eligible.append((t["speedup"], t["attempt"], t))
    return parent, trials, max(eligible)[2] if eligible and len(used) < 2 else None


def branch_offer(session, source, v, trial):
    idx = trial["attempt"]
    folder = session.folder(idx)
    action = read(folder / "action.json")
    old = session.read_plan(action["plan_id"])
    tree = folder / f"{session.name}_{v + 1}"
    if (
        old["source"] != c.fingerprint(source)
        or old["version"] != v
        or c.fingerprint(tree) != trial["source_fingerprint"]
    ):
        raise ValueError("branch source mismatch")
    patch = diff(source, tree)
    if not patch or len(patch) > 24000:
        return None
    return dict(
        attempt=idx,
        source=trial["source_fingerprint"],
        targets=old["strategy"]["strategy"]["targets"],
        delta_pct={str(x["case"]): round(x["delta_pct"], 3) for x in trial["cases"]},
        patch=patch,
    )


def seed_child(session, plan, parent, child):
    branch = plan["branch"]
    src = session.folder(branch["attempt"]) / child.name
    if c.fingerprint(src) != branch["source"] or diff(parent, src) != branch["patch"]:
        raise ValueError("changed exploration patch")
    prior = c.sources(parent)
    for key, data in c.sources(src).items():
        if data != prior[key]:
            (child / key).write_bytes(data)
    if c.fingerprint(child) != branch["source"]:
        raise ValueError("invalid exploration seed")


def critique(folder, state, report, trials):
    """One bounded, read-only challenge. Failure leaves the normal planner available."""
    data = dict(
        operator=report["operator"],
        observations=report["hypotheses"][:3],
        trials=[
            dict(
                attempt=t["attempt"],
                changes=t["changes"],
                deltas={str(x["case"]): round(x["delta_pct"], 3) for x in t["cases"]},
            )
            for t in trials[-2:]
        ],
        alternatives=report["priorities"]["deferred"],
    )
    message = (
        (state.root / "prompts/critic.md").read_text()
        + "\n"
        + json.dumps(data, ensure_ascii=False)
    )
    log = folder / "critic.jsonl"
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "answer"
        with log.open("w") as out:
            try:
                proc = subprocess.run(
                    [
                        "codex",
                        "exec",
                        "--ephemeral",
                        "--model",
                        state.model,
                        "--sandbox",
                        "read-only",
                        "--skip-git-repo-check",
                        "--json",
                        "--output-last-message",
                        str(output),
                        "-",
                    ],
                    input=message,
                    cwd=temp,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=120,
                )
                answer = (
                    output.read_text().strip()[:600]
                    if not proc.returncode and output.exists()
                    else ""
                )
            except (OSError, subprocess.TimeoutExpired):
                answer = ""
    tokens = 0
    for line in log.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "turn.completed":
            usage = event.get("usage", {})
            tokens += sum(usage.get(k, 0) for k in ("input_tokens", "output_tokens"))
    return dict(
        attempts=[t["attempt"] for t in trials[-2:]],
        advice=answer or None,
        tokens=tokens,
    )


def enrich(session, folder, source, v, report, facts, rows):
    if not session.agent_state or not session.fixed:
        return
    parent, trials, trial = opportunities(facts, rows)
    priorities = report["priorities"]
    if trial:
        offer = branch_offer(session, source, v, trial)
        if offer:
            priorities["branch"] = offer
    if len(trials) < 2 or any(r.get("critic_parent") == parent for r in rows):
        return
    if not rows or rows[-1]["attempt"] != trials[-1]["attempt"]:
        return
    pair = {t["attempt"] for t in trials[-2:]}
    if not any(
        (r.get("mismatches") or r.get("regressions"))
        and not r.get("review", {}).get("unconfirmed")
        for r in rows
        if r["attempt"] in pair
    ):
        return
    priorities["critic"] = critique(folder, session.agent_state, report, trials)


def probe_case(report, plan):
    priorities = report["priorities"]
    opt = plan.get("optimization", {})
    bottleneck = opt.get("bottleneck", {})
    if (
        priorities["rounds_since_accept"] < 2
        or not priorities["measured_combinations"]
        or bottleneck.get("confidence") == "high"
        or bottleneck.get("category")
        not in {
            "dependency",
            "vector_utilization",
            "cube_utilization",
            "scalar_control",
            "dma_fragmentation",
            "memory_traffic",
        }
        or any(h["topic"] == "核内流水依赖" for h in report["hypotheses"])
    ):
        return None
    return priorities["priority_cases"][0]["case"]
