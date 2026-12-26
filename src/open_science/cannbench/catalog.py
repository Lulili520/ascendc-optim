"""Read official task contracts, resolve operators and describe RSI problems."""

import ast
from pathlib import Path

from open_science.core.contracts import (
    CodebaseExtensionProfile,
    Patch,
    Problem,
    tree_digest,
)
from open_science.core.files import read, sha

from .providers import DATA_DIR, VERSION, revision, select

PILOTS = {
    "Exp": 12,
    "Softmax": 19,
    "RmsNorm": 7,
    "Gather": 1,
    "Cummin": 12,
    "GroupedMatmul": 7,
}


def inventory(root, provider="auto"):
    import yaml

    data = root / DATA_DIR
    questions = {}
    for line in Path(__file__).with_name("questions.txt").read_text().splitlines():
        family, op, question = line.split("|")
        questions[op] = family, question
    for row in read(data / "operators.json")["operators"]:
        op = row["operator"]
        chosen, source = select(row, provider)
        if source and not all(
            (root / source / name).is_dir() for name in ("op_kernel", "op_plugin")
        ):
            source = None
        ref, git = data / row["reference"], data / row["git_task"]
        cases = yaml.safe_load((ref / "cases.yaml").read_bytes())["cases"]
        if len({v["case_id"] for v in cases}) != len(cases):
            raise ValueError(f"duplicate case for {op}")
        golden = (ref / "golden.py").read_bytes()
        if sha(golden) != row["reference_golden_sha256"]:
            raise ValueError(f"official golden changed for {op}")
        # Identical Git copies share the verified official Golden.
        comparison = "equal"
        if row["git_golden_sha256"] != row["reference_golden_sha256"]:
            other = (git / "golden.py").read_bytes()
            if sha(other) != row["git_golden_sha256"]:
                raise ValueError(f"Git golden changed for {op}")
            comparison = (
                "text"
                if ast.dump(ast.parse(golden)) == ast.dump(ast.parse(other))
                else "review"
            )
        family, question = questions[op]
        yield dict(
            operator=op,
            level=row["level"],
            family=family,
            question=question,
            source=source,
            provider=chosen,
            revision=revision(root, chosen),
            reference=row["reference"],
            cases=cases,
            golden=comparison,
            pilot=PILOTS.get(op),
            function=row["id"],
        )


def select_rows(root, names, provider="auto", *, all_operators=False):
    """Resolve canonical names and Python function aliases in the requested order."""
    if all_operators and names:
        raise ValueError("--all 不能与指定算子同时使用")
    rows = list(inventory(root, provider))
    if all_operators:
        return rows
    aliases = {
        name.lower(): row for row in rows for name in (row["operator"], row["function"])
    }
    selected = {}
    for name in names:
        row = aliases.get(name.lower())
        if not row:
            raise ValueError(f"未知算子 {name}")
        key = row["operator"]
        if key in selected:
            raise ValueError(f"重复选择算子 {key}")
        selected[key] = row
    return list(selected.values())


def task(root, name, case_id, provider="auto"):
    row = next(
        (
            x
            for x in inventory(root, provider)
            if name.lower() in (x["operator"].lower(), x["function"].lower())
        ),
        None,
    )
    if not row or not row["source"]:
        raise ValueError(f"{name} 缺少 Direct Launch 源码或任务未登记")
    if case_id not in {x["case_id"] for x in row["cases"]}:
        raise ValueError(f"unknown case {case_id} for {name}")
    return row


def problem_for(row, case_id, starter, mode):
    name = row["operator"]
    suffix = "/910b2c-v0" if mode.startswith("direct-launch-910b2c-") else ""
    profile = CodebaseExtensionProfile(
        repo_ref=f"cannbench-local://{VERSION}/{row['provider']}/{row['revision']}/{name}{suffix}",
        base_digest=tree_digest(starter),
        test_split=f"case_{case_id}",
    )
    problem = Problem(
        id=f"ascendc-{mode}-{name}-{case_id}",
        task_type="codebase_extension",
        task_profile=profile,
        description=f"{name} / case {case_id} / {row['question']}",
    )
    return problem, Patch(
        repo_ref=profile.repo_ref, base_digest=profile.base_digest, diff=""
    )
