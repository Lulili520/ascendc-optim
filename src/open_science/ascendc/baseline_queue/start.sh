#!/usr/bin/env bash
set -e
q=$(cd "$(dirname "$0")" && pwd)
cd "${ASCEND_REMOTE_ROOT:-$q/../device-official-v5}"
source /data/lu/activate_evokernel.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
for i in 6 13 14 15; do
  nohup setsid python -Bu "$q/collect.py" "$i" </dev/null >>"$q/card-$i.log" 2>&1 &
  echo "$i $!"
done
sleep 3
nohup setsid flock -n "$q/scoring.lock" python -Bu "$q/score.py" </dev/null >>"$q/score.log" 2>&1 &
