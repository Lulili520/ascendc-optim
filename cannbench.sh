#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /data/lu/activate_evokernel.sh ]]; then
    # Some vendor environment scripts reference unset variables.
    set +u
    source /data/lu/activate_evokernel.sh
    set -u
fi
export PYTHONDONTWRITEBYTECODE=1
controller="${ASCEND_RSI_PYTHON:-python}"
if [[ -z "${ASCEND_RSI_PYTHON:-}" && -x .venv/bin/python ]]; then
    controller=.venv/bin/python
fi
if [[ $# == 0 ]]; then set -- --help; fi
if [[ "$1" == dashboard ]]; then
    shift
    exec "$controller" -B dashboard/latency_report.py "$@"
fi
exec "$controller" -B run.py "$@"
