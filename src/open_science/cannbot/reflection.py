"""One falsifiable prediction per plan and evidence-only feedback per attempt."""

import re

from open_science.ascendc.contract import digest
from open_science.core.files import read, save

from . import exposure
from .search import signature as signature_type


def design(session, folder, plan):
    path = folder / "experiment.json"
    if plan["repair"]:
        experiment = plan["experiment"]
    else:
        strategy = plan["strategy"]["strategy"]
        # Generation runs require explicit per-case predictions before implementation.
        cases = session.panel_cases if session.fixed else [session.case]
        prediction = (
            folder / f"{session.name}_{plan['version']}" / "strategy/prediction.json"
        )
        if prediction.exists():
            pred = read(prediction)
            if (
                not all(
                    isinstance(pred.get(k), str) and pred[k].strip()
                    for k in ("hypothesis", "bottleneck", "risk", "validation")
                )
                or set(pred["effects"]) != {str(i) for i in cases}
                or not set(pred["effects"].values()) <= {"faster", "slower", "tie"}
            ):
                raise ValueError("invalid experiment prediction")
        elif session.agent_state:
            raise ValueError("missing prediction.json")
        else:
            pred = dict(
                hypothesis=plan["summary"],
                bottleneck=plan["kinds"],
                risk=strategy.get("guards", []),
                validation="paired latency",
                effects={str(i): "unregistered" for i in cases},
                inferred=True,
            )
        experiment = dict(
            prediction=pred,
            parent=plan["source"],
            kinds=plan["kinds"],
            pattern=plan["planning"].get("pattern"),
            evidence=strategy.get("evidence", []),
            changes=strategy.get("changes", []),
            work=plan["planning"].get("work"),
        )
    if plan.get("optimization"):
        experiment["optimization"] = plan["optimization"]
    save(path, experiment)
    plan["experiment"] = experiment


def reflect(session, index, outcome, artifacts=None):
    folder = session.folder(index)
    a = read(folder / "action.json")
    exp = read(folder / "experiment.json") if a["plan_id"] else None
    if exp and exp != session.read_plan(a["plan_id"])["experiment"]:
        raise ValueError("changed experiment design")
    row = summarize(session.name, index, a, exp, outcome, artifacts, folder)
    from open_science.cannbot import workflow as cannbot

    if cannbot.active(session):
        cannbot.Attempt(folder).finish(row)
    save(folder / "reflection.json", row)
    return row


def summarize(name, index, a, exp, outcome, artifacts, folder):
    row = dict(
        operator=name,
        attempt=index,
        repair=a["repair"],
        plan_id=a["plan_id"],
        outcome=outcome,
        kinds=a["kinds"],
        pattern=exp and exp["pattern"],
        cases=[],
        prediction_hits=0,
    )
    if exp:
        row["hypothesis"] = exp["prediction"]["hypothesis"]
        row["changes"] = exp["changes"]
    if artifacts:
        row.update(
            operation=artifacts["operation_id"], source=artifacts["source_fingerprint"]
        )
        for item in artifacts.get("panel", []):
            case = str(item["case"])
            actual = (
                "faster"
                if item["elapsed_us"] < item["parent_us"]
                else "slower"
                if item["elapsed_us"] > item["parent_us"]
                else "tie"
            )
            expected = exp["prediction"]["effects"][case]
            row["prediction_hits"] += int(expected == actual)
            row["cases"].append(
                dict(
                    case=item["case"],
                    parent_us=item["parent_us"],
                    elapsed_us=item["elapsed_us"],
                    predicted=expected,
                    actual=actual,
                    delta_pct=item["delta_pct"],
                    regression=item["regression"],
                    speedup=item["speedup"],
                    **(
                        {
                            "confirmation_us": item["confirmation_us"],
                            "initial_us": item["initial_us"],
                        }
                        if "initial_us" in item
                        else {}
                    ),
                )
            )
    if (folder / "failure.json").exists():
        f = read(folder / "failure.json")
        detail = f.get("detail") or {}
        evidence = next(
            (s for s in detail.get("log_tail", []) if "error:" in s.lower()),
            detail.get("reason") or detail.get("message") or outcome,
        )
        signature = re.sub(r"\s+", " ", str(evidence).split("error:")[-1]).strip()[:320]
        row["error_signature"] = signature_type(signature)
        row.update(
            failed_case=f.get("failed_case"),
            failure_type=detail.get("failure_type"),
            diagnostic=signature,
        )
    regressions = [x["case"] for x in row["cases"] if x["regression"]]
    row["regressions"] = regressions
    row["prediction_status"] = (
        "untested"
        if not row["cases"] or exp["prediction"].get("inferred")
        else "matched"
        if row["prediction_hits"] == len(row["cases"])
        else "partial"
        if row["prediction_hits"]
        else "contradicted"
    )
    row["mismatches"] = [
        r["case"]
        for r in row["cases"]
        if r["predicted"] not in ("unregistered", r["actual"])
    ]
    row["next_check"] = (
        "比较回退形状的任务分配、尾块和额外搬运"
        if regressions
        else "按编译器证据核对 SDK 签名与类型"
        if outcome == "build_failed"
        else "核查失败输入的边界、精度与同步"
        if outcome == "precision_failed"
        else "检查重叠收益和实际新增开销"
        if outcome == "no_improvement"
        else "重新扫描父版本并核实未解决约束"
        if outcome == "no_strategy"
        else "从已接受源码重新核算剩余开销"
        if outcome == "accept"
        else "依据静态校验错误重查方案能否实施"
        if outcome == "implementation_invalid"
        else "检查本阶段失败记录"
    )
    if traces := exposure.load(folder, name):
        row["agent_inputs"] = traces
        if exp:
            row["experiment_digest"] = digest(exp)
        if "compile_fix" in traces and row["cases"]:
            file = (
                folder / f"{name}_{a['version'] + 1}" / "strategy/implementation.json"
            )
            if file.is_file():
                attempts = read(file).get("attempts", [])
                if attempts and attempts[-1].get("kind") == "repair":
                    row["repair_summary"] = attempts[-1]["summary"][:240]
    if a.get("diagnosis_id"):
        report = read(folder / "bottleneck.json")
        if digest(report) != a["diagnosis_id"] or report["operator"] != name:
            raise ValueError("changed bottleneck report")
        row["diagnosis_id"] = a["diagnosis_id"]
        if report.get("retrieved"):
            row["retrieved"] = report["retrieved"]
        if branch := report.get("priorities", {}).get("branch"):
            row["offered_branch"] = branch["attempt"]
        if critic := report.get("priorities", {}).get("critic"):
            row.update(
                critic_parent=report["source_fingerprint"],
                critic_used=bool(critic["advice"]),
                critic_tokens=critic["tokens"],
            )
        row["diagnosis_topics"] = [h["topic"] for h in report["hypotheses"]]
    if a.get("proposal_id"):
        doc = read(folder / "proposal.json")
        if digest(doc) != a["proposal_id"]:
            raise ValueError("changed proposal")
        row.update(
            selection=doc["reason"],
            alternatives=doc["alternatives"],
            planned_check=doc["next_check"],
        )
        if "continue_from" in doc:
            row["continued_from"] = doc["continue_from"]
        if doc["choice"] is not None:
            row["mechanism"] = doc["alternatives"][doc["choice"]]["mechanism"]
            if doc["version"] == 3:
                row["optimization"] = doc["design"]["optimization"]
            row["falsifier"] = doc["experiment"]["falsifier"]
        if outcome in ("no_strategy", "no_improvement"):
            row["next_check"] = row["planned_check"]
    if row["cases"]:
        measured = row["cases"]
        worst = max(measured, key=lambda x: x["delta_pct"])
        repeated = any(c.get("confirmation_us") is not None for c in measured)
        unconfirmed = repeated and outcome != "accept"
        row["review"] = dict(
            improved_cases=[c["case"] for c in measured if c["actual"] == "faster"],
            slower_cases=[c["case"] for c in measured if c["actual"] == "slower"],
            worst_case=worst["case"],
            worst_delta_pct=round(worst["delta_pct"], 3),
            retested=repeated,
            unconfirmed=unconfirmed,
            risk_to_check=exp["prediction"].get("risk"),
        )
        if unconfirmed:
            row["next_check"] = (
                "微小收益未通过复测，检查波动与最差用例，暂不归纳为提速经验"
            )
        elif regressions:
            row["next_check"] = (
                f"对照父版和 V0 复核超限用例 {regressions} 的边界与额外代价"
            )
    return row


def history(session, index):
    rows = []
    for i in range(index):
        file = session.folder(i) / "reflection.json"
        if file.exists():
            rows.append(read(file))
    return rows


def record_error(session, index, stage, error):
    """Keep controller and model errors separate from device precision failures."""
    save(
        session.folder(index) / "failure.json",
        dict(
            failure="implementation_invalid"
            if getattr(error, "category", None) == "implementation_invalid"
            and session.fixed
            else "planning_failed"
            if stage == "planning"
            else "implementation_failed",
            detail=dict(
                stage=stage,
                failure_type="agent_config"
                if getattr(error, "category", None) == "agent_config"
                else type(error).__name__,
                reason=str(error)[:1000],
            ),
        ),
    )
