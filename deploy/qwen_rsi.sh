#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export ASCEND_HOST="${ASCEND_HOST:?set the SSH alias}"
export ASCEND_REMOTE_ROOT=/data/lu/ascendc-optim/device-generations-v4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
./cannbench.sh check --host "$ASCEND_HOST" --remote-root "$ASCEND_REMOTE_ROOT"
./cannbench.sh agent-check --profile cannbot-qwen38
exec ./cannbench.sh generations --profile cannbot-qwen38 --cycles 2 \
    --host "$ASCEND_HOST" --remote-root "$ASCEND_REMOTE_ROOT" \
    --output runs/ascendc/qwen-rsi-v1
