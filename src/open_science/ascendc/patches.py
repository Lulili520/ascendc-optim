"""Build a clean starter and enforce canonical, kernel-only patches."""

import difflib
import os
import shutil
import subprocess
from pathlib import Path

from open_science.core.contracts import tree_digest

from .contract import SOURCE_SUFFIXES, fingerprint, sources


def normalize(root, row, starter):
    src = root / row["source"]
    for name, target in [("op_plugin", "op_host"), ("op_kernel", "op_kernel")]:
        shutil.copytree(src / name, starter / target, symlinks=True)
    return sources(starter)


def diff(starter, project):
    old, new = sources(starter), sources(project)
    if old.keys() != new.keys():
        raise ValueError("only edits of existing kernel files are allowed")
    lines = []
    for k in sorted(old):
        if old[k] == new[k]:
            continue
        if not k.startswith("op_kernel/") or Path(k).suffix not in SOURCE_SUFFIXES:
            raise ValueError(f"read-only path {k}")
        for line in difflib.unified_diff(
            old[k].decode().splitlines(True),
            new[k].decode().splitlines(True),
            "a/" + k,
            "b/" + k,
        ):
            lines.append(
                line
                if line.endswith("\n")
                else line + "\n\\ No newline at end of file\n"
            )
    return "".join(lines)


def replay(starter, patch, dest):
    """Apply to a disposable clean tree. Accept only canonical source diffs."""
    if tree_digest(starter) != patch.base_digest:
        raise ValueError("starter changed")
    sources(starter)
    shutil.copytree(starter, dest)
    if patch.diff:
        if not patch.diff.startswith("--- a/op_kernel/") or any(
            line.startswith(
                (
                    "diff ",
                    "rename ",
                    "copy ",
                    "old mode ",
                    "new mode ",
                    "new file ",
                    "deleted file ",
                )
            )
            for line in patch.diff.splitlines()
        ):
            raise ValueError("unexpected patch format")
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(dest.parent.resolve())}
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=dest,
            env=env,
            input=patch.diff.encode(),
            check=True,
        )
        if diff(starter, dest) != patch.diff:
            raise ValueError("noncanonical or out-of-scope patch")
    return fingerprint(dest)
