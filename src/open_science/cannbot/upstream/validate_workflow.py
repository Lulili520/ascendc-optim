#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Static workflow YAML validation with aggregated diagnostics.

Topology and cycle detection take O(V+E) per graph. Each indirect rollback
target can require a separate O(V+E) upstream traversal.
"""

import argparse
from collections import deque
import json
import logging
import os
import sys

import yaml

import get_task

VALID_ON_EXHAUST = ("continue", "exit", "rollback")
MAX_CYCLES = 32
HINTS = {
    "E_FILE": "确认文件路径存在、可读且为 UTF-8 编码",
    "E_YAML_PARSE": "检查 YAML 语法、标量值和嵌套深度",
    "E_SCHEMA": "对照契约补齐必填字段并移除未知字段",
    "E_FIELD_TYPE": "修正字段类型与非空约束",
    "E_INT_RANGE": "填写满足下限要求的整数（拒绝 true/false 布尔值）",
    "E_LIST_FIELD": "填写至少包含一条非空字符串的列表",
    "E_ON_EXHAUST": "on_exhaust 仅允许 continue/exit/rollback",
    "E_NODE_ID": "节点 id 必须是非空字符串且不能包含 '/'",
    "E_DUPLICATE_ID": "同一节点集合内每个节点 id 必须唯一",
    "E_SELF_DEP": "从 depends_on 中移除节点自身 id",
    "E_MISSING_DEP": "检查拼写或在同级 nodes 中定义缺失的依赖节点",
    "E_CYCLE": "打破依赖环中的任意一条 depends_on 边",
    "E_ROLLBACK_TARGET": "rollback_to 须指向同级传递上游 normal 节点",
    "E_SUBGRAPH_CYCLE": "消除子图文件间的循环引用（含符号链接）",
    "W_DUPLICATE_DEP": "删除 depends_on 中重复列出的节点 id",
    "W_ISOLATED_NODE": "如非刻意独立并行，请通过 depends_on 接入主流程",
    "W_UNUSED_ROLLBACK_TO": "on_exhaust 非 rollback 时 rollback_to 不生效",
    "W_ROLLBACK_BUDGET_ZERO": "调大 max_rollbacks 或修改节点 on_exhaust",
    "W_SUBGRAPH_FILE_MISSING": "无前置任务可生成该子图文件，运行前请确保就绪",
}


class _Collector:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, code, path, msg):
        d = {"severity": "error", "code": code, "path": path, "message": msg}
        self.errors.append({**d, "hint": HINTS.get(code, "")})

    def warn(self, code, path, msg):
        d = {"severity": "warning", "code": code, "path": path, "message": msg}
        self.warnings.append({**d, "hint": HINTS.get(code, "")})


def _summary(n=0, edges=0, entry=(), exits=(), iso=(), depth=0):
    return dict(
        nodes=n,
        normal_nodes=0,
        subgraph_nodes=0,
        edges=edges,
        entry_nodes=list(entry),
        exit_nodes=list(exits),
        isolated_nodes=list(iso),
        critical_path_depth=depth,
        subgraphs_checked=0,
        subgraphs_skipped=0,
    )


def _check_keys(mapping, req, allowed, prefix, scope, col):
    for k in sorted(set(req) - set(mapping)):
        col.err("E_SCHEMA", prefix + k, "%s缺少必填字段: %s" % (scope, k))
    extra = (x for x in mapping if x not in allowed)
    for k in sorted(extra, key=lambda x: x if isinstance(x, str) else repr(x)):
        lbl = k if isinstance(k, str) else repr(k)
        col.err("E_SCHEMA", prefix + lbl, "%s存在未知字段: %s" % (scope, lbl))


def _check_int(col, val, path, minimum, name):
    if not get_task.is_int(val) or val < minimum:
        col.err("E_INT_RANGE", path, "%s 须为 >= %d 整数: %r" % (name, minimum, val))


def _check_top_level(cfg, col):
    allowed = set(get_task.TOP_KEYS) | set(get_task.OPTIONAL_TOP_KEYS)
    _check_keys(cfg, get_task.TOP_KEYS, allowed, "", "顶层", col)
    for k in ("workflow", "system_prompt"):
        if k in cfg and not get_task.is_str(cfg[k]):
            col.err("E_FIELD_TYPE", k, "%s 必须是非空字符串" % k)
    for k, lo in (("max_parallel", 1), ("max_rollbacks", 0)):
        if k in cfg:
            _check_int(col, cfg[k], k, lo, k)


def _check_normal(node, w, col):
    for k in get_task.STR_KEYS:
        if k != "id" and k in node and not get_task.is_str(node[k]):
            col.err("E_FIELD_TYPE", "%s.%s" % (w, k), "%s 须为非空 str" % k)
    for k in get_task.LIST_KEYS + ("procedure",):
        if k in node:
            v = node[k]
            if not (isinstance(v, list) and v and all(get_task.is_str(s) for s in v)):
                col.err("E_LIST_FIELD", "%s.%s" % (w, k), "%s 须非空 list[str]" % k)
    if "max_retries" in node:
        _check_int(col, node["max_retries"], "%s.max_retries" % w, 0, "max_retries")
    if "on_exhaust" in node and node["on_exhaust"] not in VALID_ON_EXHAUST:
        col.err("E_ON_EXHAUST", "%s.on_exhaust" % w, "on_exhaust 非法")
    if "require_approval" in node:
        ra = node["require_approval"]
        ok = isinstance(ra, bool) or (
            isinstance(ra, list) and bool(ra) and all(get_task.is_str(s) for s in ra)
        )
        if not ok:
            col.err("E_FIELD_TYPE", "%s.require_approval" % w, "require_approval 非法")


def _check_node_fields(node, tt, w, col):
    if tt not in get_task.TASK_TYPES:
        col.err("E_SCHEMA", "%s.task_type" % w, "task_type 非法: %r" % (tt,))
        return None
    is_n = tt == "normal"
    req = get_task.NORMAL_KEYS if is_n else get_task.SUBGRAPH_KEYS
    opt = get_task.OPTIONAL_NORMAL_KEYS if is_n else ()
    _check_keys(node, req, set(req) | set(opt), w + ".", tt + " 节点", col)
    if is_n:
        _check_normal(node, w, col)
        return None
    fspec = node.get("file")
    if "file" in node and (not get_task.is_str(fspec) or "\0" in fspec):
        col.err("E_FIELD_TYPE", w + ".file", "file 须为不含 NUL 的非空字符串")
        return None
    return fspec


def _check_dependencies(node, w, col):
    raw_d, dp = node.get("depends_on"), "%s.depends_on" % w
    if not isinstance(raw_d, list):
        if "depends_on" in node:
            col.err("E_FIELD_TYPE", dp, "depends_on 须为 list[str]")
        return [], True
    vdeps = [s for s in raw_d if get_task.is_str(s)]
    derr = len(vdeps) != len(raw_d)
    if derr:
        col.err("E_FIELD_TYPE", dp, "depends_on 含非法项")
    return vdeps, derr


def _check_nodes_list(cfg, prefix, col):
    if "nodes" not in cfg:
        return None
    nodes = cfg["nodes"]
    if not isinstance(nodes, list) or not nodes:
        col.err("E_SCHEMA", prefix + "nodes", "nodes 必须是非空列表")
        return None

    by_id, where, deps, broken = {}, {}, {}, set()
    ncnt, scnt, srefs, rbs = 0, 0, [], []
    for idx, node in enumerate(nodes):
        w = "%snodes[%d]" % (prefix, idx)
        if not isinstance(node, dict):
            col.err("E_SCHEMA", w, "节点须为 mapping: %s" % type(node).__name__)
            continue
        tt = node.get("task_type")
        fspec = _check_node_fields(node, tt, w, col)
        vdeps, derr = _check_dependencies(node, w, col)

        nid = node.get("id")
        if not get_task.is_str(nid):
            if "id" in node:
                col.err("E_NODE_ID", "%s.id" % w, "id 必须是非空字符串")
            continue
        if "/" in nid:
            col.err("E_NODE_ID", "%s.id" % w, "节点 id 不能含 '/': %s" % nid)
        if nid in by_id:
            col.err("E_DUPLICATE_ID", "%s.id" % w, "节点 id 重复: %s" % nid)
            continue

        by_id[nid], where[nid], deps[nid] = node, w, vdeps
        if derr:
            broken.add(nid)
        if tt == "normal":
            ncnt += 1
            if node.get("on_exhaust") == "rollback":
                rbs.append(prefix + nid)
        elif tt == "subgraph":
            scnt += 1
            if fspec is not None:
                srefs.append((prefix + nid, w, fspec, bool(vdeps)))

    parents, stats = _analyze_graph(deps, where, broken, prefix, col)
    _check_rollbacks(by_id, where, parents, col)
    stats.update(normal_nodes=ncnt, subgraph_nodes=scnt)
    return stats, srefs, rbs


def _check_edges(deps, where, broken, col):
    loops = set()
    children, parents = {n: [] for n in deps}, {n: [] for n in deps}
    for nid, dependencies in deps.items():
        path, seen = "%s.depends_on" % where[nid], set()
        for dep in dependencies:
            if dep in seen:
                col.warn("W_DUPLICATE_DEP", path, "%s 重复依赖: %s" % (nid, dep))
                continue
            seen.add(dep)
            if dep == nid:
                loops.add(nid)
                broken.add(nid)
                col.err("E_SELF_DEP", path, "%s 不能依赖自身" % nid)
            elif dep not in deps:
                broken.add(nid)
                col.err("E_MISSING_DEP", path, "%s 依赖不存在: %s" % (nid, dep))
            else:
                children[dep].append(nid)
                parents[nid].append(dep)
    return children, parents, loops


def _critical_path_depth(children, parents, loops, prefix, col):
    """Compute depth with Kahn's algorithm and report dependency cycles."""
    rem_in = {n: len(p) for n, p in parents.items()}
    q = deque(n for n in parents if not rem_in[n])
    depth, visited = {n: 1 for n in q}, 0
    while q:
        u = q.popleft()
        visited += 1
        nd = depth[u] + 1
        for v in children[u]:
            if nd > depth.get(v, 0):
                depth[v] = nd
            rem_in[v] -= 1
            if rem_in[v] == 0:
                q.append(v)

    cyclic = visited < len(parents)
    if cyclic:
        for i, cycle in enumerate(get_task.iter_dependency_cycles(parents)):
            if i == MAX_CYCLES:
                col.errors[-1]["message"] += f"（仅显示前 {MAX_CYCLES} 个环，已截断）"
                break
            col.err("E_CYCLE", prefix + "nodes", "依赖环: " + " -> ".join(cycle))
    return None if loops or cyclic else max(depth.values(), default=0)


def _analyze_graph(deps, where, broken, prefix, col):
    children, parents, loops = _check_edges(deps, where, broken, col)
    crit = _critical_path_depth(children, parents, loops, prefix, col)
    iso = []
    if not prefix and len(deps) > 1:
        iso = [
            n for n in deps if not parents[n] and not children[n] and n not in broken
        ]
        for n in iso:
            col.warn("W_ISOLATED_NODE", where[n], "孤立节点: %s" % n)
    entry = [n for n in deps if not parents[n] and n not in loops]
    exits = [n for n in deps if not children[n] and n not in loops]
    return parents, _summary(
        len(deps),
        edges=sum(map(len, parents.values())),
        entry=entry,
        exits=exits,
        iso=iso,
        depth=crit,
    )


def _check_rollbacks(by_id, where, parents, col):
    for nid, node in by_id.items():
        if node.get("task_type") != "normal":
            continue
        path, on_ex = "%s.rollback_to" % where[nid], node.get("on_exhaust")
        if on_ex != "rollback":
            if "rollback_to" in node and on_ex in ("exit", "continue"):
                col.warn("W_UNUSED_ROLLBACK_TO", path, "%s rollback_to 未生效" % nid)
            continue
        rt = node.get("rollback_to")
        if not get_task.is_str(rt):
            msg = "%s 缺少非空 rollback_to" % nid
        elif rt == nid:
            msg = "%s rollback_to 指向自身" % nid
        elif rt not in by_id:
            msg = "%s rollback_to 不存在: %s" % (nid, rt)
        elif by_id[rt].get("task_type") != "normal":
            msg = "%s rollback_to 指向子图: %s" % (nid, rt)
        elif rt not in parents[nid] and rt not in get_task.ancestors(parents, nid):
            msg = "%s rollback_to 非上游: %s" % (nid, rt)
        else:
            continue
        col.err("E_ROLLBACK_TARGET", path, msg)


def _load_yaml(path, col, loc):
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f), True
    except (OSError, UnicodeDecodeError) as e:
        col.err("E_FILE", loc, "无法读取 %s: %s" % (path, e))
    except (yaml.YAMLError, ValueError, RecursionError) as e:
        mk = getattr(e, "problem_mark", None)
        pos = " (line %d, col %d)" % (mk.line + 1, mk.column + 1) if mk else ""
        col.err("E_YAML_PARSE", loc, "YAML 解析失败%s: %s" % (pos, e))
    return None, False


def _validate_subgraphs(refs, work_dir, root_chain, col):
    checked, skipped, rollbacks = 0, 0, []
    stack = [(ref, root_chain, False) for ref in reversed(refs)]
    while stack:
        (sg_id, w, fspec, local_has_deps), chain, ancestor_has_deps = stack.pop()
        has_deps = ancestor_has_deps or local_has_deps
        if not os.path.isabs(fspec) and work_dir is None:
            skipped += 1
            continue
        fpath = os.path.join(work_dir, fspec) if work_dir is not None else fspec
        real, loc = os.path.realpath(fpath), "%s.file" % w
        if real in chain:
            cyc = " -> ".join(chain + (real,))
            col.err("E_SUBGRAPH_CYCLE", loc, "%s 循环引用: %s" % (sg_id, cyc))
            continue
        if not os.path.isfile(fpath):
            if not has_deps:
                col.warn("W_SUBGRAPH_FILE_MISSING", loc, "%s 缺失: %s" % (sg_id, fpath))
            continue
        checked += 1
        cfg, ok = _load_yaml(fpath, col, loc)
        if not ok:
            continue
        prefix = sg_id + "/"
        if not isinstance(cfg, dict):
            col.err("E_SCHEMA", prefix + "<root>", "子图顶层须为 mapping")
            continue
        _check_keys(cfg, ("nodes",), {"nodes"}, prefix, "子图顶层", col)
        res = _check_nodes_list(cfg, prefix, col)
        if res is not None:
            _, children, rollback_nodes = res
            rollbacks.extend(rollback_nodes)
            stack.extend((ref, chain + (real,), has_deps) for ref in reversed(children))
    return checked, skipped, rollbacks


def _report(col, wf_name, yaml_path, stats=None):
    return {
        "valid": not col.errors,
        "workflow": wf_name,
        "yaml_path": os.path.abspath(yaml_path) if yaml_path else None,
        "errors": col.errors,
        "warnings": col.warnings,
        "summary": stats or _summary(),
    }


def validate_workflow_dict(config, work_dir=None, yaml_path=None, subgraph_only=False):
    """Validate a parsed workflow or subgraph mapping; never raises on bad input."""
    col, stats, wf_name = _Collector(), None, None
    if not isinstance(config, dict):
        col.err("E_SCHEMA", "<root>", "YAML 顶层须为 mapping")
        return _report(col, None, yaml_path)
    if subgraph_only:
        _check_keys(config, ("nodes",), {"nodes"}, "", "子图顶层", col)
    else:
        _check_top_level(config, col)
        if get_task.is_str(config.get("workflow")):
            wf_name = config["workflow"]
    res = _check_nodes_list(config, "", col)
    if res is not None:
        stats, refs, rbs = res
        chain = (os.path.realpath(yaml_path),) if yaml_path else ()
        checked, skipped, sub_rbs = _validate_subgraphs(refs, work_dir, chain, col)
        stats.update(subgraphs_checked=checked, subgraphs_skipped=skipped)
        rbs.extend(sub_rbs)
        mr = config.get("max_rollbacks")
        zero_budget = get_task.is_int(mr) and mr == 0
        if not subgraph_only and zero_budget and rbs:
            msg = "回滚预算为 0: %s" % ", ".join(rbs)
            col.warn("W_ROLLBACK_BUDGET_ZERO", "max_rollbacks", msg)
    return _report(col, wf_name, yaml_path, stats)


def validate_workflow_file(yaml_path, work_dir=None, subgraph_only=False):
    """Read and statically validate a workflow YAML file without side effects."""
    col = _Collector()
    if not os.path.isfile(yaml_path):
        col.err("E_FILE", "<file>", "workflow yaml 不存在: %s" % yaml_path)
        return _report(col, None, yaml_path)
    cfg, ok = _load_yaml(yaml_path, col, "<file>")
    if not ok:
        return _report(col, None, yaml_path)
    return validate_workflow_dict(cfg, work_dir, yaml_path, subgraph_only)


def _passed(report, strict):
    return report["valid"] and (not strict or not report["warnings"])


def format_report(report, strict=False):
    """Render a validation report dict into a human-readable diagnostic summary."""
    errs, warns = len(report["errors"]), len(report["warnings"])
    tag = "PASS" if _passed(report, strict) else "FAIL"
    wf, mode = report.get("workflow") or "<unknown>", ", strict" if strict else ""
    s = report["summary"]
    dep = s["critical_path_depth"]
    depth = "N/A (cyclic)" if dep is None else str(dep)
    en, ex = ",".join(s["entry_nodes"]) or "-", ",".join(s["exit_nodes"]) or "-"
    nc, sc = s["normal_nodes"], s["subgraph_nodes"]
    topo = f"nodes={s['nodes']} (normal={nc}, subgraph={sc}) | edges={s['edges']}"
    topo += f" | entry={en} | exit={ex} | critical_depth={depth}"
    for key in ("subgraphs_checked", "subgraphs_skipped"):
        if s[key]:
            topo += f" | {key}={s[key]}"
    hdr = f"[validate_workflow] {tag}: {wf} (errors={errs}, warnings={warns}{mode})"
    lines = [hdr, "  topology: " + topo]
    for d in report["errors"] + report["warnings"]:
        sev = "ERROR" if d["severity"] == "error" else "WARN"
        lines.append(f"  [{sev}][{d['code']}] {d['path']}: {d['message']}")
        if d.get("hint"):
            lines.append(f"    hint: {d['hint']}")
    return "\n".join(lines)


def _emit(msg):
    logger = logging.getLogger("validate_workflow.cli")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.info("%s", msg)


def run_check(yaml_path, work_dir=None, as_json=False, strict=False, sub_only=False):
    """Run static validation, emit formatted output, and return exit code."""
    rep = validate_workflow_file(yaml_path, work_dir, sub_only)
    rep["passed"] = _passed(rep, strict)
    if as_json:
        _emit(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _emit(format_report(rep, strict))
    return 0 if rep["passed"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description="Static validator for workflow YAML files")
    p.add_argument("--yaml", required=True, help="workflow yaml path")
    p.add_argument(
        "--work-dir",
        help="base directory for relative subgraph paths (skipped if omitted)",
    )
    p.add_argument("--subgraph", action="store_true", help="validate subgraph yaml")
    p.add_argument("--json", action="store_true", help="output JSON report")
    p.add_argument("--strict", action="store_true", help="fail on warnings")
    a = p.parse_args(argv)
    return run_check(a.yaml, a.work_dir, a.json, a.strict, a.subgraph)


if __name__ == "__main__":
    sys.exit(main())
