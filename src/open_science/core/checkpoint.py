"""Write a checkpoint once, reject inconsistent resumes."""

from .files import read, save


def once(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"changed checkpoint: {path}")
    else:
        save(path, obj)
