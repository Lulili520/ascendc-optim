#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""初始化工作流状态。

python3 init_status.py --yaml <workflow.yaml> --work-dir <work directory> --prompt <prompt>

在 $WORK_DIR/.workflow/ 下创建：
- status.json    任务状态表（契约：workflow/work_dir/user_prompt/seq/rollbacks_used/tasks；
                  只记 normal 任务 id，subgraph 节点不注册——分组不是任务，
                  状态由调度脚本从子任务实时聚合；任务定义由调度脚本从 yaml 读取；
                  subgraph_members 保存子图直接成员关系（不保存子图节点状态）；
                  user_prompt 指向 user_prompt.md 的绝对路径）
- user_prompt.md 本次开发任务的 prompt 原文
- log.jsonl      事件日志（首条 init 记录）
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone

import yaml

# G.PSL.02：now() 须显式传 tz；统一用 now(timezone.utc).astimezone() 按系统默认时区记录


def _persist_initial_status(wf_dir, status_path, args, config, entries):
    """构建并落盘初始状态：status.json + user_prompt.md + log.jsonl（首条 init 事件）。

    entries = {任务 id: entry}；entry 恒含 status/retries，gated 任务另含
    require_approval: true（验证通过后须人工审批才能 pass）。
    """
    os.makedirs(wf_dir, exist_ok=True)
    status = {
        "workflow": os.path.abspath(args.yaml),
        "work_dir": os.path.abspath(args.work_dir),
        "user_prompt": os.path.abspath(os.path.join(wf_dir, "user_prompt.md")),
        "seq": 0,
        "rollbacks_used": 0,
        "tasks": entries,
        "subgraph_members": {},
    }
    tmp = status_path + ".tmp"  # 原子写：写半截崩溃不会留下半截 status.json
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, status_path)
    with open(os.path.join(wf_dir, "user_prompt.md"), "w", encoding="utf-8") as f:
        f.write(args.prompt + "\n")
    with open(os.path.join(wf_dir, "log.jsonl"), "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc)
                    .astimezone()
                    .strftime("%Y-%m-%d %H:%M:%S"),
                    "event": "init",
                    "workflow": config.get("workflow", ""),
                    "tasks": len(entries),
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def _parse_args(argv):
    p = argparse.ArgumentParser(description="Initialize workflow status")
    p.add_argument("--yaml", required=True, help="path to the workflow definition file")
    p.add_argument(
        "--work-dir",
        help="work directory (without it, --check skips relative subgraph paths)",
    )
    p.add_argument("--prompt", help="development task prompt")
    p.add_argument(
        "--check", action="store_true", help="validate workflow yaml read-only"
    )
    p.add_argument(
        "--json", action="store_true", help="output JSON report (requires --check)"
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="treat warnings as errors (requires --check)",
    )
    args = p.parse_args(argv)

    if args.check:
        return args
    if args.json or args.strict:
        p.error("--json and --strict require --check")
    missing = [
        f
        for f, v in (("--work-dir", args.work_dir), ("--prompt", args.prompt))
        if v is None
    ]
    if missing:
        p.error("the following arguments are required: %s" % ", ".join(missing))
    return args


def _emit(msg, err=False):
    logger = logging.getLogger("init_status.cli")
    handler = logging.StreamHandler(sys.stderr if err else sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.info("%s", msg)


def main(argv=None):
    args = _parse_args(argv)
    if args.check:
        import validate_workflow

        return validate_workflow.run_check(
            args.yaml, args.work_dir, args.json, args.strict
        )

    wf_dir = os.path.join(args.work_dir, ".workflow")
    status_path = os.path.join(wf_dir, "status.json")

    if not os.path.isfile(args.yaml):
        _emit("[init_status] 错误: workflow yaml 不存在: %s" % args.yaml, err=True)
        return 1
    if os.path.exists(status_path):
        _emit(
            "[init_status] 错误: 工作流已初始化(%s 存在)，拒绝覆盖" % status_path,
            err=True,
        )
        return 1

    try:
        with open(args.yaml, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        _emit("[init_status] 错误: workflow yaml 解析失败: %s" % e, err=True)
        return 1

    nodes = config.get("nodes") or []
    entries = {}
    for n in nodes:
        if not (
            isinstance(n, dict) and n.get("id") and n.get("task_type") != "subgraph"
        ):
            continue
        e = {"status": "pending", "retries": 0}
        if n.get("require_approval"):
            e["require_approval"] = True
        entries[n["id"]] = e
    if not entries and not any(
        isinstance(n, dict) and n.get("task_type") == "subgraph" for n in nodes
    ):
        _emit("[init_status] 错误: workflow yaml 中没有任务节点(nodes 为空)", err=True)
        return 1

    _persist_initial_status(wf_dir, status_path, args, config, entries)

    _emit("[init_status] 已初始化 %d 个任务 → %s" % (len(entries), status_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
