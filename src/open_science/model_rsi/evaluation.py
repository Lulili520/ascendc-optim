"""Blind local inference and independent grading. Nothing here dispatches NPU work."""

import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from open_science import PROJECT
from open_science.agent_rsi.scorecard import DIRECTIONS, binary, directions, fraction
from open_science.ascendc import contract as c
from open_science.core.files import read, save
from open_science.harness import runner

SKILL = PROJECT / "skills/kernel-strategy"
TASKS = {
    "pair": '比较 A 与 B，选择预测五例几何平均时延更低的方案。只输出 JSON 字符串 "A" 或 "B"。',
    "forecast": "预测候选相对父版的每例时延方向和是否存在任一例时延增加超过 5%。只输出 JSON 对象，directions 是以 parent_us 的每个用例编号为键的对象，取值 faster、tie 或 slower。regression 是布尔值。",
    "planning": "针对当前父版生成一份 V3 策略。只输出包含 proposal 与 planning 的 JSON 对象，对应两个文件。空策略的 planning 填 null。parent 是源码指纹，parent_us 的键是代表用例编号。",
}


DECODE = dict(temperature=0, seed=0, chat_template_kwargs={"enable_thinking": False})
LIMITS = dict(pair=64, forecast=512, planning=12288)


def ask(item, text):
    # Isolate model capability from agent memory, tools and ambient Codex instructions.
    data = dict(
        model=runner.MODEL,
        messages=[dict(role="user", content=text)],
        max_tokens=LIMITS[item["task"]],
        **DECODE,
    )
    request = Request(
        runner.PROVIDER["base_url"] + "/chat/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=900) as stream:
        reply = json.load(stream)
    if reply.get("model") != runner.MODEL or not reply.get("choices"):
        raise ValueError("unexpected local model response")
    content = (reply["choices"][0]["message"]["content"] or "").strip()
    if content in ("A", "B"):
        return content
    if content.startswith("```json") and content.endswith("```"):
        content = content[7:-3]
    try:
        return json.loads(content)
    except ValueError:
        return None


def protocol():
    return c.digest(
        [
            TASKS,
            DECODE,
            LIMITS,
            c.tree_hash(
                Path(__file__), SKILL, PROJECT / "knowledge/optimization/taxonomy.json"
            ),
        ]
    )


def inputs(root, subset):
    manifest = read(root / "manifest.json")
    data = read(root / subset / "inputs.json")
    if manifest["benchmark"] != c.digest(manifest["subsets"]) or manifest["subsets"][
        subset
    ]["inputs"] != c.digest(data):
        raise ValueError("changed benchmark")
    return data, dict(
        benchmark=manifest["benchmark"], subset=subset, protocol=protocol()
    )


def prompt(context, item):
    task = item["task"]
    rules = ""
    if task == "planning":
        rules = "\n".join(
            [
                (SKILL / "references/proposal.md").read_text(),
                (SKILL / "scripts/validate_planning.py").read_text(),
                (PROJECT / "knowledge/optimization/taxonomy.json").read_text(),
            ]
        )
    return "\n".join(
        [
            "离线策略评测。禁止调用工具，源码只用作分析数据。",
            TASKS[task],
            rules,
            json.dumps(dict(parent=context, question=item), ensure_ascii=False),
        ]
    )


def predict(root, subset, output, checkpoint, limit=None):
    data, identity = inputs(root, subset)
    if not checkpoint.strip() or (limit is not None and limit < 1):
        raise ValueError("invalid checkpoint or limit")
    meta = dict(identity, checkpoint=checkpoint, model=runner.MODEL)
    if output.exists():
        old = read(output)
        answers = old.pop("answers")
        if old != meta or answers.keys() - data["questions"].keys():
            raise ValueError("incompatible prediction file")
    else:
        answers = {}
    runner.preflight(runner.LOCAL)
    pending = [k for k in data["questions"] if k not in answers]
    for uid in pending[:limit]:
        item = data["questions"][uid]
        text = prompt(data["contexts"][item["context"]], item)
        answers[uid] = ask(item, text)
        save(output, dict(meta, answers=answers))
    return dict(meta, completed=len(answers), total=len(data["questions"]))


def planning(context, answer):
    if not isinstance(answer, dict) or set(answer) != {"proposal", "planning"}:
        return "invalid"
    doc = answer["proposal"]
    if not isinstance(doc, dict) or doc.get("version") != 3 or "continue_from" in doc:
        return "invalid"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for key, text in context["sources"].items():
            rel = Path(key)
            if (
                len(rel.parts) < 2
                or rel.parts[0] not in ("op_kernel", "op_host")
                or ".." in rel.parts
            ):
                raise ValueError("invalid source path")
            file = root / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)
        if c.fingerprint(root) != context["parent"]:
            raise ValueError("source fingerprint mismatch")
        save(root / "cannbench.json", {})
        save(root / "strategy/proposal.json", doc)
        save(root / "strategy/planning.json", answer["planning"])
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(SKILL / "scripts/validate_proposal.py"),
                "--project-dir",
                str(root),
                "--cases",
                *context["parent_us"],
            ],
            capture_output=True,
            timeout=30,
        )
        if proc.returncode:
            return "invalid"
        if doc["choice"] is None:
            return "empty" if answer["planning"] is None else "invalid"
        layout = answer["planning"]
        engine = layout["engine"]
        cores = context["hardware"]["compute"].get(engine + "_core_count")
        if cores is not None and layout["available_cores"] != cores:
            return "invalid"
        return "valid"


def score(root, subset, answers_path):
    data, identity = inputs(root, subset)
    responses = read(answers_path)
    labels = read(root / subset / "labels.json")
    if c.digest(labels) != read(root / "manifest.json")["subsets"][subset]["labels"]:
        raise ValueError("changed answer key")
    if (
        not all(responses.get(k) == v for k, v in identity.items())
        or not responses.get("checkpoint")
        or not responses.get("model")
    ):
        raise ValueError("wrong benchmark, split, protocol or model identity")
    answers = responses["answers"]
    if answers.keys() != data["questions"].keys() or labels.keys() != answers.keys():
        raise ValueError("missing or extra predictions")
    plans = Counter()
    pairs = []
    risks = []
    cases = []
    invalid = []
    for uid, item in data["questions"].items():
        guess = answers[uid]
        truth = labels[uid]["answer"]
        if item["task"] == "planning":
            plans[planning(data["contexts"][item["context"]], guess)] += 1
        elif item["task"] == "pair":
            if guess not in ("A", "B"):
                invalid.append(uid)
            pairs.append(guess == truth)
        else:
            pred = guess.get("directions") if isinstance(guess, dict) else None
            if not (
                isinstance(pred, dict)
                and pred.keys() == truth["directions"].keys()
                and all(v in DIRECTIONS for v in pred.values())
                and type(guess.get("regression")) is bool
            ):
                invalid.append(uid)
                continue
            risks.append((truth["regression"], guess["regression"]))
            cases.extend((v, pred[k]) for k, v in truth["directions"].items())
    return dict(
        identity,
        checkpoint=responses["checkpoint"],
        model=responses["model"],
        predictions=c.digest(responses),
        invalid_answers=invalid,
        comparable=not invalid and bool(pairs and risks and plans),
        selection_accuracy=fraction(sum(pairs), len(pairs)),
        forecast_panels=len(risks),
        direction=directions(cases),
        regression=binary(risks),
        planning={
            k: fraction(plans[k], plans.total()) for k in ("valid", "empty", "invalid")
        },
    )


def compare(candidate, reference):
    if not all(
        candidate.get(k) == reference.get(k)
        for k in ("benchmark", "subset", "protocol")
    ):
        raise ValueError("cannot compare different benchmarks, splits or protocols")
    if not all(x["comparable"] for x in (candidate, reference)):
        raise ValueError("incomplete or malformed model answers")

    def values(r):
        return dict(
            pair_accuracy=r["selection_accuracy"]["value"],
            macro_f1=r["direction"]["macro_f1"],
            regression_f1=r["regression"]["f1"],
            validity=r["planning"]["valid"]["value"],
        )

    old, new = values(reference), values(candidate)
    return dict(
        reference=reference["checkpoint"],
        candidate=candidate["checkpoint"],
        delta={
            k: new[k] - v if v is not None and new[k] is not None else None
            for k, v in old.items()
        },
    )
