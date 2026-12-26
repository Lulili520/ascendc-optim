"""Run the source checkout without requiring an editable installation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from open_science.cli import entrypoint

if __name__ == "__main__":
    entrypoint()
