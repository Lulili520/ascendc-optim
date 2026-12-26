#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
python_bin="${ASCEND_RSI_PYTHON:-.venv/bin/python}"
if [[ ! -x .venv/bin/python && -z "${ASCEND_RSI_PYTHON:-}" ]]; then python_bin=python3; fi
export PYTHONPATH="$PWD/src"
exec "$python_bin" -B -m open_science.cannbench.online "$@"
