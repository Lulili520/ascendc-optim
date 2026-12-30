"""One CANNBot graph per OpenRSI attempt. OpenRSI owns all retries and devices."""

import json
import math
import subprocess
import sys
from pathlib import Path

from open_science.ascendc import contract, panel
from open_science.core.files import read, save

from .upstream.effects import classify_case

ROOT = Path(__file__).resolve().parent
GRAPH = ROOT / "operator.yaml"
UPSTREAM = ROOT / "upstream"
REVISION = "c933a8d962380dfe48e09fdcb2e1c1e276a056f7"


def identity():
    return dict(
        name="cannbot", revision=REVISION, digest=contract.tree_hash(GRAPH, UPSTREAM)
    )


def _script(script, *args):
    cmd = [sys.executable, "-B", str(UPSTREAM / (script + ".py")), *map(str, args)]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=20)
    if proc.returncode:
        raise ValueError(f"CANNBot {script}: {(proc.stderr or proc.stdout)[-600:]}")
    return proc.stdout


def validate():
    _script("init_status", "--yaml", GRAPH, "--check", "--strict")


def compare(case, before, after):
    if not all(math.isfinite(t) and t > 0 for t in (before, after)):
        raise ValueError("invalid CANNBot timing")
    return classify_case(
        str(case),
        before,
        after,
        standard={
            "mode": "tolerant",
            "tolerance": "custom",
            "max_regression_percent": 5,
        },
        review={
            "status": "confirmed",
            "reason": "OpenRSI measured pair; descriptive only",
        },
    )


def baseline(name, parent, best):
    targets = panel.targets(panel.resolve(name))
    if best["source_fingerprint"] != parent or len(targets) != 5:
        raise ValueError("invalid CANNBot parent")
    rows = []
    for spec, item, initial in zip(
        targets, best["panel"], panel.initial_times(name), strict=True
    ):
        if (spec["case"], spec["physical_npu"]) != (item["case"], item["physical_npu"]):
            raise ValueError("CANNBot case or device mismatch")
        rows.append(
            dict(**spec, effect=compare(spec["case"], initial, item["elapsed_us"]))
        )
    return dict(operator=name, parent=parent, cases=rows)


def methods(role):
    # Pinned upstream passages applicable to the Direct Launch subset.
    lines = (UPSTREAM / f"{role}.md").read_text().splitlines()

    def passage(prefix):
        (text,) = [line.strip() for line in lines if line.strip().startswith(prefix)]
        return text

    if role == "analysis":
        return [
            passage("2. 从源码恢复")[3:].split("纯 Vector")[0],
            passage("候选比较覆盖完整 case"),
            passage("每轮最多选定一个就绪方案").split("登记")[0],
        ]
    return [
        passage("1. 复用基线的构建和测试入口").split("。", 1)[1],
        passage("4. 按当前性能标准与原版比较")[3:],
    ]


class Attempt:
    def __init__(self, folder):
        self.root = folder / "cannbot"
        self.status = self.root / ".workflow/status.json"

    def _dispatch(self, task):
        cache = self.root / (task + ".prompt.json")
        record = read(self.status)
        if record["workflow"] != str(GRAPH) or record["work_dir"] != str(
            self.root.absolute()
        ):
            raise ValueError("CANNBot workflow identity changed")
        state = record["tasks"][task]["status"]
        if state == "pending":
            entries = json.loads(_script("get_task", self.root))
            if (
                not isinstance(entries, list)
                or len(entries) != 1
                or entries[0]["task_id"] != task
            ):
                raise ValueError(f"CANNBot cannot dispatch {task}")
            save(cache, entries[0])
            _script("update_status", task, self.root, "")
        return read(cache)["prompt"]

    def _complete(self, task, result):
        receipt = self.root / (task + ".json")
        if receipt.exists() and read(receipt) != result:
            raise ValueError(f"CANNBot changed {task} evidence")
        self._dispatch(task)
        save(receipt, result)
        for current, reply in (
            ("running", "executed"),
            ("executed", ""),
            ("verifying", "pass"),
        ):
            if read(self.status)["tasks"][task]["status"] == current:
                _script("update_status", task, self.root, reply)
        if read(self.status)["tasks"][task]["status"] != "pass":
            raise ValueError(f"CANNBot incomplete {task}")

    def begin(self, evidence):
        if not self.status.exists():
            _script(
                "init_status",
                "--yaml",
                GRAPH,
                "--work-dir",
                self.root,
                "--prompt",
                f"{evidence['operator']} Direct Launch，按 OpenRSI 冻结的五例契约调优。",
            )
        self._complete("baseline", evidence)
        self._dispatch("analysis")

    @staticmethod
    def decision(action):
        return dict(
            plan_id=action["plan_id"],
            repair=action["repair"],
            status="invalid"
            if action.get("invalid")
            else "frozen"
            if action["plan_id"]
            else "empty",
        )

    def seal(self, action):
        self._complete("analysis", self.decision(action))

    def envelope(self, stage):
        role = "analysis" if stage == "planning" else "implementation"
        if stage not in ("planning", "implementation", "compile_fix"):
            raise ValueError("unknown CANNBot stage")
        if role == "implementation":
            path = self.root / "analysis.json"
            if not path.exists() or read(path)["status"] != "frozen":
                raise ValueError("CANNBot needs a frozen plan")
            if bool(read(path)["repair"]) != (stage == "compile_fix"):
                raise ValueError("CANNBot repair stage mismatch")
        prompt = self._dispatch(role)
        # Do not expose controller paths through the worker prompt.
        prompt = "\n".join(
            line for line in prompt.splitlines() if not line.startswith("$WORK_DIR=")
        )
        return dict(
            role=role, prompt=prompt, baseline=read(self.root / "baseline.json")
        )

    @staticmethod
    def results(row, evidence, plan):
        if row["operator"] != evidence["operator"] or (
            row["plan_id"],
            row["repair"],
        ) != (plan["plan_id"], plan["repair"]):
            raise ValueError("CANNBot handoff mismatch")
        measured = row["outcome"] in ("accept", "no_improvement")
        if measured != bool(row["cases"]) or (
            measured
            and (
                plan["status"] != "frozen"
                or not row.get("operation")
                or not row.get("source")
            )
        ):
            raise ValueError("CANNBot invalid measurement")
        pairs = []
        if measured:
            for spec, case in zip(evidence["cases"], row["cases"], strict=True):
                base = spec["effect"]
                if (
                    spec["case"] != case["case"]
                    or base["baseline_total_us"] != case["initial_us"]
                    or base["candidate_total_us"] != case["parent_us"]
                ):
                    raise ValueError("CANNBot parent latency mismatch")
                pairs.append(
                    dict(
                        case=case["case"],
                        confirmation_us=case.get("confirmation_us"),
                        regression=case["regression"],
                        parent=compare(
                            case["case"], case["parent_us"], case["elapsed_us"]
                        ),
                        v0=compare(
                            case["case"], base["baseline_total_us"], case["elapsed_us"]
                        ),
                    )
                )
        return dict(
            implementation=dict(
                outcome=row["outcome"],
                source=row.get("source"),
                operation=row.get("operation"),
            ),
            integration=dict(
                operator=row["operator"],
                attempt=row["attempt"],
                plan=plan,
                outcome=row["outcome"],
                accepted=row["outcome"] == "accept",
                effects=pairs,
                review=row.get("review"),
            ),
        )

    def finish(self, row):
        for stage, result in self.results(
            row, read(self.root / "baseline.json"), read(self.root / "analysis.json")
        ).items():
            self._complete(stage, result)

    def verify(self, action, row, parent):
        """Reconstruct all receipts from the outer controller's audited history."""
        evidence = baseline(row["operator"], parent["source_fingerprint"], parent)
        plan = self.decision(action)
        expected = dict(
            baseline=evidence, analysis=plan, **self.results(row, evidence, plan)
        )
        tasks = read(self.status)["tasks"]
        if set(tasks) != set(expected):
            raise ValueError("CANNBot graph mismatch")
        for stage, result in expected.items():
            if (
                tasks[stage]["status"] != "pass"
                or read(self.root / (stage + ".json")) != result
            ):
                raise ValueError(f"CANNBot {stage} receipt mismatch")


def enabled(state):
    return state is not None and (state.root / "knowledge/cannbot.json").is_file()


def active(session):
    return enabled(getattr(session, "agent_state", None))


def seed(root):
    """Seed the initial skills once; subsequent generations inherit the learned layers."""
    for role, skill in (
        ("analysis", "kernel-strategy"),
        ("implementation", "kernel-implementation"),
    ):
        path = root / "skills" / skill / "SKILL.md"
        marker = f"## CANNBot · ops-perf-{role}"
        text = path.read_text()
        if marker not in text:
            header, body = text.split("\n---\n", 1)
            intro = "\n\n".join([marker, *methods(role)])
            path.write_text(f"{header}\n---\n\n{intro}\n{body}")
    (root / "knowledge/cannbot-license.txt").write_bytes(
        (UPSTREAM / "LICENSE").read_bytes()
    )
    save(root / "knowledge/cannbot.json", identity())
