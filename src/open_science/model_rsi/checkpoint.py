"""Resume only the same run at an optimizer boundary."""

import tempfile
from pathlib import Path

from open_science.core.files import read, save

from .state import files_hash

FILES = ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt")


def latest(work, identity, resume):
    path = work / "latest.json"
    if not path.exists():
        if resume:
            raise ValueError("no saved training checkpoint")
        return None
    if not resume:
        raise ValueError("unfinished training exists, use --resume")
    record = read(path)
    step = record["step"]
    folder = work / f"step-{step}-{record['files'][:12]}"
    if (
        type(step) is not int
        or step < 1
        or record["identity"] != identity
        or files_hash(folder, FILES) != record["files"]
    ):
        raise ValueError("incompatible or changed checkpoint")
    return folder, step


def persist(work, identity, step, net, optimizer, total):
    import torch

    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp) / "data"
        net.save_pretrained(
            folder, safe_serialization=True, save_embedding_layers=False
        )
        torch.save(
            dict(
                optimizer=optimizer.state_dict(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
                total=total,
            ),
            folder / "optimizer.pt",
        )
        checksum = files_hash(folder, FILES)
        dest = work / f"step-{step}-{checksum[:12]}"
        if not dest.exists():
            folder.rename(dest)
        elif files_hash(dest, FILES) != checksum:
            raise ValueError("conflicting checkpoint")
    save(work / "latest.json", dict(step=step, identity=identity, files=checksum))


def restore(saved, optimizer):
    import torch

    folder, step = saved
    data = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["cpu"])
    torch.cuda.set_rng_state(data["cuda"])
    return step, data["total"]
