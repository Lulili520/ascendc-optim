"""Classify device failures before asking an agent for another attempt."""

import json
from pathlib import Path

from ..contract import load_json

ENVIRONMENT_FAILURE_TOKENS = (
    "no space left on device",
    "not enough space left",
    "device or resource busy",
    "resource temporarily unavailable",
    "npu-smi: command not found",
    "msprof: command not found",
    "no npu device",
    # Legacy precision runs treated best-effort reference-cache write failures
    # as numerical failures.  Keep these exact serialization signatures
    # recoverable so their real comparison can be rerun with the fixed writer.
    "basic_ios::clear: iostream error",
    "unexpected pos ",
)


def failure(project: Path) -> dict:
    report = load_json(project / "precision/precision.json") or {}
    state = load_json(project / "workspace.json") or {}
    if state.get("status") == "PERFORMANCE_FAILED":
        report = dict(
            state.get("performance") or {},
            stage="performance",
            log="performance/msprof.log",
        )
    result = {
        key: report.get(key)
        for key in (
            "failure_type",
            "failure_stage",
            "stage",
            "reason",
            "message",
            "exit_code",
        )
    }
    log = report.get("log_path") or report.get("log")
    if isinstance(log, str):
        path = Path(log) if Path(log).is_absolute() else project / log
        try:
            result["log_tail"] = path.read_text(errors="replace").splitlines()[-60:]
        except OSError:
            pass
    return {key: value for key, value in result.items() if value not in (None, "", [])}


def replan_request(project: Path) -> dict | None:
    value = load_json(project / "strategy/replan.json")
    if not value or set(value) != {"reason", "evidence", "required_design_changes"}:
        return None
    if (
        not isinstance(value["reason"], str)
        or not value["reason"].strip()
        or not all(
            isinstance(value.get(field), list)
            and value[field]
            and all(isinstance(item, str) and item.strip() for item in value[field])
            for field in ("evidence", "required_design_changes")
        )
    ):
        return None
    return value


def write_failure_replan(project: Path) -> None:
    if replan_request(project) is not None:
        return
    detail = failure(project)
    lines = detail.get("log_tail") if isinstance(detail.get("log_tail"), list) else []
    tokens = (
        "error",
        "failed",
        "invalid",
        "unalign",
        "mismatch",
        "exception",
        "precision",
    )
    evidence = []
    for line in lines:
        value = str(line).strip()
        if (
            value
            and any(token in value.lower() for token in tokens)
            and value not in evidence
        ):
            evidence.append(value[:500])
        if len(evidence) == 8:
            break
    if not evidence:
        evidence = [
            str(
                detail.get("reason")
                or detail.get("message")
                or "child构建或精度门禁失败"
            )[:500]
        ]
    joined = "\n".join(evidence).lower()
    strategy = load_json(project / "strategy/strategy.json") or {}
    strategy_value = strategy.get("strategy")
    kinds = (
        set(strategy_value.get("kinds", []))
        if isinstance(strategy_value, dict)
        else set()
    )
    required = []
    if any(
        token in joined
        for token in ("binarygetfunctionbyentry", "rtsfuncgetbyentry", "funcentry=0")
    ):
        mechanism = "kernel entry/tiling key/code channel/vendor metadata 未生成一致的可部署二进制入口"
    elif "精度不通过" in joined:
        if kinds & {"parallelize", "cube", "parallelization", "cube_optimization"}:
            mechanism = (
                "核到独立输出tile的所有权、blockIdx解码或A/B/C offset与原数学索引不等价"
            )
            required.append(
                "重新方案必须从shape推导独立输出tile数，逐个闭合blockIdx到输出区间、A/B/C offset和tail；禁止只修改SetDim/SetBlockDim"
            )
        else:
            mechanism = "数学索引、padding、tail、mask 或布局与 reference 语义不等价"
            required.append(
                "重新方案必须指出失败输出对应的索引、padding、tail、mask或布局机制，并用有效范围公式替代该机制"
            )
    elif any(
        token in joined for token in ("aivec", "mte", "507034", "507035", "507015")
    ):
        mechanism = "GM/UB 地址、容量、对齐、搬运参数或跨流水生命周期非法"
    else:
        mechanism = "直接失败证据指向的已实施源码机制"
    path = project / "strategy/replan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "reason": f"冻结策略实施后的{detail.get('failure_stage') or detail.get('stage') or 'validation'}门禁失败",
                "evidence": evidence,
                "required_design_changes": required
                + [
                    f"已证伪机制：{mechanism}",
                    "仅禁止直接证据已否定的机制；其他优化方向仍按父源码全量扫描并闭合任务、容量、地址、dtype、对齐、tail、同步和ABI",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


def environment_failure(project: Path) -> bool:
    report = load_json(project / "precision/precision.json") or {}
    values = [
        report.get(key) for key in ("reason", "message", "stage", "failure_stage")
    ]
    log_names = {"precision/precision.log", "precision/precision_run.log"}
    reported_log = report.get("log")
    if isinstance(reported_log, str) and reported_log:
        log_names.add(reported_log)
    for name in sorted(log_names):
        path = project / name
        if path.is_file():
            values.append(path.read_text(encoding="utf-8", errors="replace"))
    text = "\n".join(str(value).lower() for value in values if value is not None)
    return any(token in text for token in ENVIRONMENT_FAILURE_TOKENS)


def category(receipt):
    """Keep adapter failures separate from verified numerical mismatches."""
    stage = receipt.get("failure")
    if stage != "precision_failed":
        return stage
    detail = receipt.get("detail") or {}
    reason = detail.get("reason", "")
    if detail.get("failure_type") == "precision_mismatch":
        return "precision_failed"
    if reason.startswith(("Cache v1 ", "Unsupported cache value type:")):
        return "cache_failed"
    if "Expected a value of type" in reason or "positional argument(s)" in reason:
        return "argument_binding_failed"
    if detail.get("failure_type") == "reference_invalid":
        return "reference_invalid"
    return "execution_failed"
