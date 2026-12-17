#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [[ $# == 0 || "$1" == "--help" || "$1" == "-h" ]]; then
    echo "用法  ./cannbench.sh 算子名 [其他算子名 ...] [--case 编号] [--baseline]"
    echo "只测基线  ./cannbench.sh Exp --case 12 --baseline"
    echo "本地优化  ./cannbench.sh Exp --case 12"
    exit 0
fi
if [[ ! -f /data/lu/activate_evokernel.sh ]]; then
    echo "缺少 /data/lu/activate_evokernel.sh，请在已配置 CANN 和 torch_npu 的昇腾主机运行。" >&2
    exit 2
fi
source /data/lu/activate_evokernel.sh
export PYTHONDONTWRITEBYTECODE=1
exec python .codex/run_kernelbench_optimization.py --suite CANNBenchLocal "$@"
