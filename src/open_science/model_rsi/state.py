"""Immutable local model identities. Hash large weights without loading tensors."""

import hashlib
from pathlib import Path

from open_science.ascendc.contract import digest
from open_science.core.files import read, save
from open_science.harness.runner import MODEL

BASE = Path("/root/autodl-tmp/models/Qwen3.8-27B")


def files_hash(root, paths):
    files = {}
    for key in sorted(paths):
        p = root / key
        if Path(key).name != key or p.is_symlink() or not p.is_file():
            raise ValueError(f"invalid local model file: {key}")
        with p.open("rb") as stream:
            files[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest(files)


def base_identity(root, full):
    config = read(root / "config.json")
    if (
        config["model_type"] != "qwen3_5"
        or config["text_config"]["hidden_size"] != 5120
    ):
        raise ValueError("expected local Qwen3.8-27B")
    index = "model.safetensors.index.json"
    mapping = read(root / index)["weight_map"]
    shards = set(mapping.values())
    if not shards or any(Path(k).name != k or not (root / k).is_file() for k in shards):
        raise ValueError("incomplete local weights")
    names = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        index,
    ]
    return dict(
        config=files_hash(root, names),
        weights=files_hash(root, shards) if full else None,
    )


def publish(folder, **meta):
    state = dict(
        schema="planner-lora-v1",
        status="candidate",
        model=MODEL,
        role="planning",
        adapter=files_hash(
            folder, ["adapter_config.json", "adapter_model.safetensors"]
        ),
        **meta,
    )
    state["id"] = digest(state)
    save(folder / "model-state.json", state)
    return state


def verify(folder, base):
    doc = read(folder / "model-state.json")
    key = doc.pop("id")
    if (
        digest(doc) != key
        or doc["schema"] != "planner-lora-v1"
        or doc["model"] != MODEL
        or doc["role"] != "planning"
        or doc["base"]["config"] != base["config"]
        or (base["weights"] and doc["base"]["weights"] != base["weights"])
        or files_hash(folder, ["adapter_config.json", "adapter_model.safetensors"])
        != doc["adapter"]
    ):
        raise ValueError("changed or incompatible planning adapter")
    return dict(doc, id=key)


def alias(folder, base=None):
    """Bind the served name to one adapter. Deployment also verifies base shards."""
    data = read(folder / "model-state.json")
    if base is not None:
        verify(folder, base_identity(base, full=True))
    key = data.pop("id")
    if (
        digest(data) != key
        or data["role"] != "planning"
        or data["model"] != MODEL
        or data["schema"] != "planner-lora-v1"
    ):
        raise ValueError("invalid planner identity")
    return f"{MODEL}-sft-{key}"


if __name__ == "__main__":
    import sys

    print(alias(Path(sys.argv[1]), Path(sys.argv[2])))
