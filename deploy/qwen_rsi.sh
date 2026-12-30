#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export ASCEND_HOST="${ASCEND_HOST:?set the SSH alias}"
export ASCEND_REMOTE_ROOT=/data/lu/ascendc-optim/device-qwen38-23-v1
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export QWEN_BASELINE="$PWD/runs/ascendc/qwen-v0-23"
unset OPENRSI_V0_SHA256
mkdir -p "$QWEN_BASELINE"
exec 9>"$QWEN_BASELINE/pipeline.lock"
flock -n 9
./cannbench.sh check --host "$ASCEND_HOST" --remote-root "$ASCEND_REMOTE_ROOT"
.venv/bin/python -m open_science.ascendc.baseline_queue.paired
OPENRSI_V0_SHA256=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$QWEN_BASELINE/published.json")
export OPENRSI_V0_SHA256
./cannbench.sh agent-check --profile cannbot-qwen38
exec ./cannbench.sh generations --profile cannbot-qwen38 --cycles 2 --host "$ASCEND_HOST" --remote-root "$ASCEND_REMOTE_ROOT" --output runs/ascendc/qwen-rsi-23
