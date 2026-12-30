#!/usr/bin/env bash
# Use the project interpreter for both OpenRSI and local Qwen inference.
set -euo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
base="${QWEN_HOME:-$root/../services/qwen38}"
mkdir -p "$base"
base="$(cd "$base" && pwd)"
export TMPDIR="$base/cache/tmp"
mkdir -p "$TMPDIR" "$base/logs" "$base/run"
venv="$root/.venv"
model="${MODEL_DIR:-/root/autodl-tmp/models/Qwen3.8-27B}"
gpu="${GPU:-1}"
port="${PORT:-8000}"
ctx="${MAX_MODEL_LEN:-131072}"
name=Qwen3.8-27B
[[ $port =~ ^[0-9]{1,5}$ && $port -gt 0 && $port -le 65535 ]] || exit 2
url="http://127.0.0.1:$port"
log="$base/logs/server-$port.log"
pidfile="$base/run/server-$port.pid"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"

setup() {
    local python="${PYTHON:-python3.12}"
    if [[ ! -x $venv/bin/python ]]; then
        "$python" -m venv "$venv"
    fi
    "$venv/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Qwen setup requires Python 3.12 in .venv")'
    PIP_CACHE_DIR="$base/cache/pip" "$venv/bin/python" -m pip install --timeout 300 -e "$root[test,qwen]"
    "$venv/bin/python" -m pip check
}

running() {
    [[ -s $pidfile ]] || return 1
    read -r pid started < "$pidfile" || return 1
    [[ $pid =~ ^[1-9][0-9]*$ && -r /proc/$pid/stat ]] || return 1
    [[ $(awk '{print $22}' "/proc/$pid/stat") == "$started" ]] &&
        grep -aqF "$venv/bin/vllm" "/proc/$pid/cmdline"
}
ready() {
    curl --noproxy '*' -fsS --max-time 3 "$url/v1/models" 2>/dev/null | grep -qF "$name"
}
start() {
    if running; then echo "Already running PID $pid"; return; fi
    [[ -x $venv/bin/vllm ]] || { echo "Run $0 setup first"; exit 1; }
    [[ $gpu =~ ^[0-9]+$ && $ctx =~ ^[0-9]+$ ]] || exit 2
    "$venv/bin/python" "$here/qwen38_check.py" weights "$model" "$port"
    local uuid
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ $uuid == GPU-* ]] || exit 1
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
    local cuda="$venv/lib/python3.12/site-packages/nvidia/cu13"
    if [[ -x $cuda/bin/nvcc ]]; then
        export CUDA_HOME="$cuda" PATH="$venv/bin:$cuda/bin:$PATH"
    fi
    export CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    export VLLM_CACHE_ROOT="$base/cache/vllm" TRITON_CACHE_DIR="$base/cache/triton"
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    local args=(serve "$model" --host 127.0.0.1 --port "$port" --served-model-name "$name"
        --dtype bfloat16 --tensor-parallel-size 1 --language-model-only
        --max-model-len "$ctx" --max-num-seqs "${MAX_NUM_SEQS:-4}"
        --max-num-batched-tokens 8192 --gpu-memory-utilization "${GPU_UTIL:-0.86}"
        --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
        --middleware qwen38_compat.CodexCompat --enforce-eager)
    if [[ -n ${OPENRSI_PLANNER_ADAPTER:-} ]]; then
        local adapter_id
        adapter_id=$(PYTHONPATH="$root/src" "$venv/bin/python" -m open_science.model_rsi.state \
            "$OPENRSI_PLANNER_ADAPTER" "$model")
        args+=(--enable-lora --max-lora-rank 16 --lora-modules "$adapter_id=$(realpath "$OPENRSI_PLANNER_ADAPTER")")
    fi
    [[ ! -f $log ]] || mv "$log" "$log.previous"
    nohup setsid "$venv/bin/vllm" "${args[@]}" </dev/null >"$log" 2>&1 9>&- &
    pid=$!
    echo "$pid $(awk '{print $22}' /proc/$pid/stat)" > "$pidfile"
    echo "Starting $name on GPU $gpu, PID $pid, $url/v1"
    echo "Log $log"
}
wait_ready() {
    for ((i=0; i<${WAIT_SECONDS:-900}; i+=3)); do
        if ready; then echo "Ready $url/v1"; return; fi
        if ! running; then tail -30 "$log"; return 1; fi
        sleep 3
    done
    echo "Not ready yet. See $log"; return 1
}
# Keep the existing GPU 1 endpoint on port 8000 in either layout.
four_way() {
    local mode=$1 action=${2:-status} slots=4 util=0.92 i free total uuid
    local -a cards=(1) ports=(8000) pending=()
    if [[ $mode == dual ]]; then
        cards+=(0); ports+=(8001); slots=2; util=0.86
    fi
    case "$action" in
        status)
            local result=0
            for i in "${!cards[@]}"; do
                echo "GPU ${cards[i]} / port ${ports[i]}"
                PORT=${ports[i]} "$here/qwen38.sh" status || result=1
                grep 'GPU KV cache size:' "$base/logs/server-${ports[i]}.log" 2>/dev/null | tail -1 || true
            done
            return "$result" ;;
        smoke|stress)
            "$venv/bin/python" -B "$here/qwen38_load.py" "$action" "${ports[@]}"
            return ;;
        start|stop) ;;
        *) echo "Usage: $0 $mode {start|status|smoke|stress|stop}"; return 2 ;;
    esac

    # Preflight the entire layout before starting or stopping any server.
    for i in "${!cards[@]}"; do
        gpu=${cards[i]}; port=${ports[i]}; pidfile="$base/run/server-$port.pid"
        IFS=, read -r uuid free total < <(nvidia-smi -i "$gpu" \
            --query-gpu=uuid,memory.free,memory.total --format=csv,noheader,nounits)
        if running; then
            if ! grep -zqxF "CUDA_VISIBLE_DEVICES=$uuid" "/proc/$pid/environ" ||
               ! tr '\0' ' ' <"/proc/$pid/cmdline" | grep -qF -- "--max-model-len 131072 --max-num-seqs $slots "; then
                echo "Port $port has another layout. Check it before switching."
                return 1
            fi
            if [[ $action == stop ]]; then
                pending+=("$i")
            elif ! tr '\0' ' ' <"/proc/$pid/cmdline" | grep -qF -- "--gpu-memory-utilization $util "; then
                echo "Port $port already runs with a different memory limit. Stop it before switching."
                return 1
            fi
        elif [[ $action == start ]]; then
            if ! awk -v f="$free" -v t="$total" -v u="$util" 'BEGIN {exit !(t>0 && f>=t*u)}'; then
                echo "GPU $gpu has only $free MiB free. No servers changed."
                return 1
            fi
            "$venv/bin/python" "$here/qwen38_check.py" weights "$model" "$port"
            pending+=("$i")
        fi
    done
    for i in "${pending[@]}"; do
        GPU=${cards[i]} PORT=${ports[i]} MAX_MODEL_LEN=131072 MAX_NUM_SEQS=$slots GPU_UTIL=$util \
            "$here/qwen38.sh" "$action"
    done
    if [[ $action == start ]]; then
        for port in "${ports[@]}"; do PORT=$port "$here/qwen38.sh" wait; done
        "$venv/bin/python" -B "$here/qwen38_load.py" capacity "${ports[@]}"
    fi
}

case "${1:-help}" in
    single|dual) four_way "$@"; exit ;;
    setup|start|stop)
        exec 9>"$base/run/control.lock"
        flock -n 9 || { echo "Another control command is running"; exit 1; };;
esac
case "${1:-help}" in
    setup) setup ;;
    start) start ;;
    wait) wait_ready ;;
    logs) tail -n 60 -F "$log" ;;
    status)
        if ! running; then echo "Stopped"; exit 1; fi
        if ready; then echo "Ready PID $pid $url/v1"; else echo "Starting PID $pid, see $log"; fi ;;
    stop)
        if running; then
            kill -TERM "$pid"
            for ((i=0;i<60;i++)); do running || break; sleep 1; done
            if running; then echo "Still draining, see $log"; exit 1; fi
            rm -f "$pidfile"
        fi
        echo "Stopped" ;;
    test) "$venv/bin/python" "$here/qwen38_check.py" api "$url" "$name" ;;
    codex)
        shift
        ready || { echo "Local model is not ready"; exit 1; }
        cd "$root"
        export PYTHONPATH="$root/src"
        exec "$venv/bin/python" "$here/qwen38_check.py" codex "$port" "$ctx" "$@" ;;
    *) echo "Usage: $0 {setup|start|wait|status|logs|test|stop|codex PROMPT} or $0 {single|dual} {start|status|smoke|stress|stop}" ;;
esac
