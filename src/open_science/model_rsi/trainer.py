"""Offline planning SFT. Token checks do not initialize a GPU or load weights."""

import json
import math
import random
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from open_science.ascendc.contract import digest
from open_science.core.files import read, sha
from open_science.harness.runner import MODEL

from . import checkpoint, dataset, state


def examples(root):
    manifest = read(root / "manifest.json")
    identity = manifest.pop("id")
    data = (root / "sft.jsonl").read_bytes()
    if (
        digest(manifest) != identity
        or manifest["schema"] != "planning-sft-v1"
        or manifest["role"] != "planning"
        or manifest["model"] != MODEL
        or sha(data) != manifest["data_sha256"]
    ):
        raise ValueError("changed or incompatible SFT dataset")
    held = dataset.reserved() | set(manifest["reserved"])
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        messages = row["messages"]
        if (
            row["task"] not in dataset.TASKS
            or [x["role"] for x in messages] != ["system", "user", "assistant"]
            or messages[0]["content"] != dataset.SYSTEM
            or digest(messages) != row["id"]
            or row["id"] in rows
            or row["meta"].get("family") in held
            or not messages[1]["content"].startswith(dataset.TASKS[row["task"]] + "\n")
            or not messages[2]["content"]
        ):
            raise ValueError("invalid, duplicate or held-out sample")
        rows[row["id"]] = row
    if not rows or Counter(r["task"] for r in rows.values()) != manifest["counts"]:
        raise ValueError("empty or inconsistent dataset")
    if "audit" in manifest:
        review = read(root / "audit.json")
        if (
            digest(review) != manifest["audit"]
            or review["approved"] != list(rows)
            or {
                v["sample_id"]
                for v in review["verdicts"].values()
                if v["approved"]
                and all(
                    v.get(x) is True
                    for x in ("grounded", "correct", "transferable", "no_leakage")
                )
            }
            != set(rows)
            or review["config"]["dataset"] != manifest["raw"]
        ):
            raise ValueError("changed independent review")
    return identity, manifest, rows


def encode(tokenizer, row):
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(
        messages[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt = tokenizer.encode(prefix, add_special_tokens=False)
    answer = tokenizer.encode(messages[2]["content"], add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    return prompt, answer


def digest_knowledge():
    from open_science import PROJECT
    from open_science.ascendc.contract import tree_hash

    return tree_hash(PROJECT / "knowledge")


def eligible(rows, previous):
    """A retirement prevents both first use and replay, even for a frozen dataset."""
    path = dataset.PROJECT / "runs/model-rsi/retired.json"
    retired = read(path) if path.is_file() else {}
    if not isinstance(retired, dict) or any(
        not isinstance(v, str)
        or not v.strip()
        or len(k) != 64
        or any(c not in "0123456789abcdef" for c in k)
        for k, v in retired.items()
    ):
        raise ValueError("expected retired sample IDs mapped to reasons")
    active = rows.keys() - retired.keys()
    return (
        sorted(active - previous),
        active & previous,
        dict(
            registry=digest(retired),
            excluded=len(retired.keys() & rows.keys()),
            already_in_parent=len(retired.keys() & previous),
        ),
    )


def stratified(rows, keys, seed):
    """Round-robin tasks, then families and optimization mechanisms."""
    from collections import defaultdict

    rng = random.Random(seed)
    buckets = defaultdict(lambda: defaultdict(list))
    for key in sorted(keys):
        row = rows[key]
        meta = row["meta"]
        buckets[row["task"]][meta.get("family"), meta.get("mechanism")].append(key)
    tasks = sorted(buckets)
    rng.shuffle(tasks)
    queues = {}
    for task in tasks:
        groups = list(buckets[task].values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        queues[task] = [
            group[i]
            for i in range(max(map(len, groups)))
            for group in groups
            if i < len(group)
        ]
    while any(queues.values()):
        for task in tasks:
            if queues[task]:
                yield queues[task].pop(0)


def prepare(args):
    from transformers import AutoTokenizer

    if args.resume and not args.train:
        raise ValueError("--resume requires --train")
    if not (
        128 <= args.max_length <= 131072
        and args.min_new > 0
        and args.save_every > 0
        and args.epochs > 0
        and args.accumulate > 0
        and 0 < args.lr < 1
    ):
        raise ValueError("invalid SFT hyperparameters")
    uid, doc, rows = examples(args.dataset)
    if args.train and not doc.get("audit"):
        raise ValueError("use model-review to build an independently reviewed dataset")
    if args.train and (args.output is None or args.output.exists()):
        raise ValueError("--train requires a fresh --output")
    if args.train and doc["knowledge"] != digest_knowledge():
        raise ValueError("knowledge changed, rebuild the dataset before training")
    base = state.base_identity(args.base, full=False)
    parent = state.verify(args.parent, base) if args.parent else None
    previous = set(parent["samples"]) if parent else set()
    new, replay, retirement = eligible(rows, previous)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    items = []
    skipped = Counter()

    def add(key):
        row = rows[key]
        prompt, answer = encode(tokenizer, row)
        if len(prompt) + len(answer) > args.max_length:
            skipped[row["task"]] += 1
        else:
            items.append((key, prompt, answer))

    for key in new:
        add(key)
    fresh = len(items)
    ready = fresh >= args.min_new and any(
        rows[key]["task"] == "strategy" for key, _, _ in items
    )
    for key in stratified(rows, replay, args.seed):
        if len(items) - fresh >= fresh // 4:
            break
        add(key)
    params = dict(
        epochs=args.epochs,
        lr=args.lr,
        accumulate=args.accumulate,
        seed=args.seed,
        max_length=args.max_length,
        rank=16,
        alpha=32,
        targets=["q_proj", "v_proj"],
    )
    report = dict(
        dataset=uid,
        reviewed=bool(doc.get("audit")),
        retirement=retirement,
        new=fresh,
        threshold=args.min_new,
        ready=ready and bool(doc.get("audit")),
        knowledge=doc["knowledge"],
        parent=parent["id"] if parent else None,
        config=params,
        counts=dict(Counter(rows[k]["task"] for k, _, _ in items)),
        operators=len(
            {
                rows[k]["meta"]["operator"]
                for k, _, _ in items
                if rows[k]["task"] == "strategy"
            }
        ),
        replay=sum(k in previous for k, _, _ in items),
        overlength=dict(skipped),
        tokens=sum(len(p) + len(a) for _, p, a in items),
        supervised=sum(len(a) for _, _, a in items),
        longest=max((len(p) + len(a) for _, p, a in items), default=0),
    )
    if not args.train:
        return dict(report, mode="dry_run", weights_checked=False)
    if not ready:
        return dict(report, mode="waiting_for_data")
    base = state.base_identity(args.base, full=True)
    if args.parent:
        state.verify(args.parent, base)
    if (
        args.output is None
        or args.output.exists()
        or args.output.resolve().is_relative_to(args.base.resolve())
        or any(
            args.output.resolve().is_relative_to(x.resolve())
            for x in (args.parent, args.dataset)
            if x
        )
    ):
        raise ValueError("choose a fresh adapter directory outside all inputs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "adapter"
        identity = digest(
            [
                base,
                report,
                [x[0] for x in items],
                {
                    p: version(p)
                    for p in ("torch", "transformers", "peft", "accelerate")
                },
            ]
        )
        summary = fit(args, items, params, folder, identity)
        manifest = state.publish(
            folder,
            base=base,
            **report,
            summary=summary,
            samples=sorted(previous | {k for k, _, _ in items}),
            versions={
                p: version(p) for p in ("torch", "transformers", "peft", "accelerate")
            },
        )
        folder.rename(args.output)
    return dict(
        report,
        mode="candidate",
        id=manifest["id"],
        output=str(args.output),
        summary=summary,
    )


def fit(args, items, params, folder, identity):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("LoRA training requires a free BF16 GPU")
    size = sum(path.stat().st_size for path in args.base.glob("*.safetensors"))
    if torch.cuda.mem_get_info()[0] <= size:
        raise ValueError("insufficient free GPU memory even for BF16 weights")
    work = args.output.with_name(args.output.name + ".checkpoints")
    saved = checkpoint.latest(work, identity, args.resume)
    torch.manual_seed(args.seed)
    net = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
    )
    net.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    if saved or args.parent:
        net = PeftModel.from_pretrained(
            net,
            saved[0] if saved else args.parent,
            is_trainable=True,
            local_files_only=True,
        )
    else:
        net = get_peft_model(
            net,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=params["rank"],
                lora_alpha=params["alpha"],
                target_modules=params["targets"],
                bias="none",
            ),
        )
    trainable = [(k, p) for k, p in net.named_parameters() if p.requires_grad]
    if not trainable or any(
        "language_model" not in k or "lora_" not in k for k, _ in trainable
    ):
        raise ValueError("unexpected trainable parameters")
    weights = [p for _, p in trainable]
    optimizer = torch.optim.AdamW(weights, lr=args.lr)
    net.train()
    steps, total = checkpoint.restore(saved, optimizer) if saved else (0, 0.0)
    ordinal = 0
    for epoch in range(args.epochs):
        items = sorted(items, key=lambda x: x[0])
        random.Random(args.seed + epoch).shuffle(items)
        for start in range(0, len(items), args.accumulate):
            ordinal += 1
            if ordinal <= steps:
                continue
            batch = items[start : start + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            for _, prompt, answer in batch:
                # The last prefix token predicts the first answer token. No prefix loss.
                ids = torch.tensor([prompt + answer[:-1]], device="cuda")
                logits = net(
                    input_ids=ids, use_cache=False, logits_to_keep=len(answer)
                ).logits[0]
                loss = torch.nn.functional.cross_entropy(
                    logits.float(), torch.tensor(answer, device="cuda")
                )
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise ValueError("nonfinite SFT loss")
                total += value
                (loss / len(batch)).backward()
                del logits, loss
            torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps % args.save_every == 0:
                checkpoint.persist(work, identity, steps, net, optimizer, total)
    net.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    return dict(
        steps=steps,
        mean_loss=total / (args.epochs * len(items)),
        trainable=sum(w.numel() for w in weights),
    )
