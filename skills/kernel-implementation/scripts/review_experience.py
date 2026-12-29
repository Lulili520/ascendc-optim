#!/usr/bin/env python3
"""Read-only, advisory checks for recurring compiler diagnostics."""

import difflib
import json
import re
import sys
from pathlib import Path


def inspect_changes(payload):
    rules = {
        r["api"]: r["key"]
        for r in payload["generation"]["review_steps"]
        if r.get("api") and re.fullmatch(r"[A-Za-z_]\w{0,63}", r["api"], re.ASCII)
    }
    if not rules:
        return []
    child = Path(payload["child"]) / "op_kernel"
    parent = Path(payload["parent"]) / "op_kernel"
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, rules)) + r")\b")
    findings = []
    for path in sorted(child.rglob("*")):
        if (
            path.suffix.lower()
            not in {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp"}
            or path.is_symlink()
        ):
            continue
        relative = path.relative_to(child)
        original = parent / relative
        if not original.is_file() or not path.is_file():
            continue
        before = original.read_text(errors="replace").splitlines()
        after = path.read_text(errors="replace").splitlines()
        if before == after:
            continue
        for tag, _, _, start, end in difflib.SequenceMatcher(
            None, before, after
        ).get_opcodes():
            if tag not in ("insert", "replace"):
                continue
            for i in range(start, end):
                for api in sorted(set(pattern.findall(after[i].split("//", 1)[0]))):
                    findings.append(
                        dict(
                            rule=rules[api], file=str(relative), line=i + 1, symbol=api
                        )
                    )
                    if len(findings) == 24:
                        return findings
    return findings


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            dict(
                review=inspect_changes(data),
                instruction="逐项核对当前 SDK 声明与调用方式。匹配不代表编译错误。",
            ),
            ensure_ascii=False,
        )
    )
