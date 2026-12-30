"""Command registration and help. Parsing never starts a session."""

import argparse
import os
import sys
from pathlib import Path

from open_science.ascendc.contract import DEFAULT_EVAL_LIMIT
from open_science.cannbench.providers import PROVIDERS

from . import commands


def add_device(p):
    p.add_argument(
        "--host", default=os.environ.get("ASCEND_HOST"), help="SSH config alias"
    )
    p.add_argument(
        "--remote-root",
        default=os.environ.get("ASCEND_REMOTE_ROOT", "/data/lu/ascendc-optim/device"),
    )


def add_source(p):
    p.add_argument(
        "--source",
        choices=PROVIDERS,
        default="auto",
        help="auto 优先采用 jiaqian，缺少对应实现时选择 aoa",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="./cannbench.sh",
        description="AscendC Optim · OpenRSI 算子实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="命令", required=True)
    sections = {}

    def command(group, name, description, handler):
        sections.setdefault(group, []).append(f"  {name:<10} {description}")
        p = sub.add_parser(name, description=description)
        p.set_defaults(handler=handler)
        return p

    p = command(
        "三层 RSI",
        "cannbot",
        "OpenRSI 单题调优，使用 CANNBot 与 Claude Code",
        commands.cannbot,
    )
    add_device(p)
    p.add_argument("operator")
    p.add_argument(
        "--profile",
        choices=["cannbot-claude", "cannbot-qwen38"],
        default="cannbot-claude",
    )
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p = command(
        "三层 RSI",
        "iterate",
        "使用已冻结候选和最佳源码执行独立短批次",
        commands.iterate,
    )
    add_device(p)
    p.add_argument("generation", type=Path)
    p.add_argument(
        "--profile",
        choices=[
            "cannbot-claude",
            "cannbot-qwen38",
            "glm54-planning",
            "qwen38-planning",
            "qwen38",
        ],
        help="cannbot-qwen38 使用 Claude Code + 本地 Qwen，cannbot-claude 使用 Claude Code + GLM-5.4，glm54-planning 和 qwen38-planning 仅用于规划，qwen38 全阶段本地",
    )
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p = command(
        "三层 RSI",
        "generations",
        "每题 5 轮后更新 Agent，每两代自动审核样本并按条件训练 LoRA",
        commands.generations,
    )
    add_device(p)
    p.add_argument("--output", type=Path)
    p.add_argument("--model", help="冻结 Codex 使用的模型名")
    p.add_argument(
        "--profile",
        choices=[
            "cannbot-claude",
            "cannbot-qwen38",
            "glm54-planning",
            "qwen38-planning",
            "qwen38",
        ],
        help="cannbot-qwen38 使用 Claude Code + 本地 Qwen，cannbot-claude 使用 Claude Code + GLM-5.4，glm54-planning 和 qwen38-planning 仅用于规划，qwen38 全阶段本地",
    )
    p.add_argument(
        "--recover-from", type=Path, help="复用兼容实验中因 SDK 中断的初始规划"
    )
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="每个算子首个完成计时的候选另采最慢父例的流水数据",
    )
    p.add_argument(
        "--cycles",
        default=2,
        type=int,
        help="累计 Agent 代数，默认 2 代触发 1 次 Model RSI",
    )
    p.add_argument("--dry-run", action="store_true", help="只预览任务规模和设备绑定")
    p = command(
        "三层 RSI",
        "agent-check",
        "核验模型配置和统一低权限执行环境，不启动优化",
        commands.agent_check,
    )
    p.add_argument(
        "--profile",
        choices=[
            "codex",
            "cannbot-claude",
            "cannbot-qwen38",
            "glm54-planning",
            "qwen38-planning",
            "qwen38",
        ],
        default="codex",
    )
    p = command(
        "Model RSI",
        "model-data",
        "从完整真机代次构建策略 SFT 样本",
        commands.model_data,
    )
    p.add_argument("generations", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--per-operator", type=int, default=6, help="每题最多采用的训练案例数"
    )
    from open_science.model_rsi.state import BASE

    p = command(
        "Model RSI",
        "model-review",
        "预览教师纠错和独立审核，--execute 才调用 Codex",
        commands.model_review,
    )
    p.add_argument("dataset", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--limit", type=int)
    for name, description, handler in [
        (
            "model-sft",
            "检查策略训练数据和分词，显式 --train 才训练 LoRA",
            commands.model_sft,
        ),
        (
            "model-cycle",
            "汇总完整代次并按新增样本量调度审核和训练",
            commands.model_cycle,
        ),
    ]:
        p = command("Model RSI", name, description, handler)
        if name == "model-cycle":
            p.add_argument("generations", type=Path, nargs="+")
            p.add_argument("--work", type=Path, required=True)
            p.add_argument(
                "--execute", action="store_true", help="显式允许 Codex 纠错和审核"
            )
            p.add_argument("--limit", type=int, help="本次最多新增审核条数")
            p.add_argument("--per-operator", type=int, default=6)
        else:
            p.add_argument("dataset", type=Path)
        p.add_argument(
            "--min-new", type=int, default=32 if name == "model-cycle" else 1
        )
        p.add_argument("--save-every", type=int, default=10)
        p.add_argument("--resume", action="store_true")
        p.add_argument("--base", type=Path, default=BASE)
        p.add_argument("--parent", type=Path, help="从已冻结的 LoRA 候选继续学习")
        p.add_argument("--output", type=Path)
        p.add_argument("--epochs", type=int, default=1)
        p.add_argument("--max-length", type=int, default=32768)
        p.add_argument("--lr", type=float, default=5e-5)
        p.add_argument("--accumulate", type=int, default=8)
        p.add_argument("--seed", type=int, default=42)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--train", action="store_true")
        mode.add_argument("--dry-run", action="store_true")
    p = command(
        "RSI 评估",
        "rsi-eval",
        "核验完整归档，生成 Agent 报告与模型盲测集",
        commands.rsi_eval,
    )
    p.add_argument("generation", type=Path)
    p.add_argument("--output", type=Path, required=True)
    for name, desc, handler in [
        (
            "model-predict",
            "使用本地 Qwen 对固定题集作答，可断点续跑",
            commands.model_predict,
        ),
        ("model-score", "独立评分，可与同题基线比较", commands.model_score),
    ]:
        p = command("RSI 评估", name, desc, handler)
        p.add_argument("benchmark", type=Path)
        p.add_argument("--split", choices=["validation", "test"], default="validation")
        p.add_argument("--output", type=Path, required=True)
        if name == "model-predict":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--limit", type=int, help="本次最多新增的答案数")
        else:
            p.add_argument("--answers", type=Path, required=True)
            p.add_argument("--reference", type=Path, help="同题参考模型的答案文件")
    offline = "题库与离线检查"
    p = command(
        offline, "relearn", "离线核验完整首代并在新目录重建候选 Agent", commands.relearn
    )
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    command(offline, "doctor", "校验题库、四个技能和设备运行包", commands.doctor)
    add_source(
        command(offline, "list", "列出算子、基线和待核查问题", commands.list_operators)
    )
    p = command(offline, "sources", "查看指定算子的源码和上游提交号", commands.sources)
    p.add_argument("operator")
    add_source(p)
    p = command(offline, "replay", "离线回放 Exp 基线和模拟空策略", commands.single)
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", type=Path)

    for name, description in (
        ("deploy", "首次安装设备运行包"),
        ("check", "检查运行包与 NPU 列表"),
    ):
        add_device(command("设备管理", name, description, commands.device_action))

    p = command(
        "单算子实验",
        "verify-all",
        "复用代表例并复核代末源码的其余公开用例",
        commands.verify_all,
    )
    add_device(p)
    p.add_argument("generation", type=Path)
    p.add_argument("--operator")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")

    for name, description in (
        ("baseline", "只跑设备基线"),
        ("run", "优化单个算子"),
        ("resume", "继续中断的实验"),
        ("verify", "用独立用例复核固定补丁"),
    ):
        p = command("单算子实验", name, description, commands.single)
        add_device(p)
        if name == "resume":
            p.add_argument("folder", type=Path)
        else:
            add_source(p)
            p.add_argument("operator")
            p.add_argument("--case", type=int, default=None if name == "run" else 1)
            p.add_argument("--output", type=Path)
            p.add_argument("--eval-limit", type=int, default=DEFAULT_EVAL_LIMIT)
        if name == "verify":
            p.add_argument("--patch", required=True, type=Path, help="best.json")
        if name in ("run", "resume"):
            p.add_argument("--steps", type=int)

    for name, description, handler in (
        ("plan", "离线生成跨用例研究计划", commands.plan),
        ("batch", "逐算子运行或恢复，--dry-run 仅预览", commands.batch),
        ("study", "执行多组真机对照实验", commands.study),
    ):
        p = command("批量和对照实验", name, description, handler)
        p.add_argument("operators", nargs="*")
        add_source(p)
        if name in ("plan", "batch"):
            p.add_argument("--all", action="store_true", help="选择全部算子")
        if name == "batch":
            p.add_argument(
                "--dry-run", action="store_true", help="仅打印任务，不调用设备或模型"
            )
            p.add_argument("--baseline", action="store_true", help="只验证各个基线")
            p.add_argument("--steps", type=int, help="本次每个算子最多推进的轮数")
            p.add_argument(
                "--case", type=int, help="指定单例，默认优化使用 910B2C 固定五例"
            )
        else:
            p.add_argument("--targets", type=int, default=2)
        p.add_argument("--output", type=Path, required=name == "study")
        if name in ("study", "batch"):
            add_device(p)
            p.add_argument("--eval-limit", type=int, default=DEFAULT_EVAL_LIMIT)

    p = command("结果分析", "learn", "复核实验经验，默认预览", commands.learn)
    p.add_argument("directory", type=Path, nargs="?")
    options = p.add_mutually_exclusive_group()
    options.add_argument(
        "--publish", action="store_true", help="合并证据并发布知识快照"
    )
    options.add_argument("--activate", metavar="VERSION", help="切换到指定知识快照")
    options.add_argument(
        "--retest", metavar="ID", help="归档争议条目的当前证据并开始新一轮复核"
    )
    p = command("结果分析", "report", "汇总真机实验和优化证据", commands.report)
    p.add_argument("directory", type=Path)
    parser.epilog = "\n\n".join(
        "\n".join([title, *lines]) for title, lines in sections.items()
    )
    parser.epilog += (
        "\n\nOpenRSI 简写  ./cannbench.sh 算子名 [其他算子名 ...] [--case 编号] [--baseline]"
        "\n单题调用 run 或 baseline，多题调用 batch。默认优化使用固定五例。"
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    shorthand = bool(
        argv and not argv[0].startswith("-") and argv[0] not in sub.choices
    )
    args = parser.parse_args(["batch", *argv] if shorthand else argv)
    if args.command == "learn" and bool(args.directory) == bool(
        args.activate or args.retest
    ):
        parser.error("请指定实验目录、--activate VERSION 或 --retest ID 其中一项")
    if shorthand:
        if args.case is None and (args.baseline or args.source != "auto"):
            args.case = 1
        if len(args.operators) == 1 and not args.dry_run and not args.all:
            args.command = "baseline" if args.baseline else "run"
            args.operator = args.operators[0]
            args.handler = commands.single
        elif not args.dry_run and not args.output:
            args.output = commands.default_output()
    if getattr(args, "all", False) and args.operators:
        parser.error("--all 不能与指定算子同时使用")
    if args.command == "batch":
        if not args.all and not args.operators:
            parser.error("请指定算子名或 --all")
        if not args.dry_run and (
            not args.output or (args.steps is not None and args.steps < 1)
        ):
            parser.error("真机批次需要 --output 目录，--steps 必须为正整数")
    return args
