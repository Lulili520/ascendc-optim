"""Command-line interface for the AscendC controller."""

import subprocess
import sys

from .arguments import parse_args


def entrypoint(argv=None):
    try:
        args = parse_args(argv)
        args.handler(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as e:
        sys.exit(f"AscendC: {e}")
