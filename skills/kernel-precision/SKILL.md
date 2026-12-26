---
name: kernel-precision
description: 检查 CANNBench OpenRSI 指定用例的 Direct Launch 构建、Golden 数值一致性和精度证据，区分环境、构建与数值失败。
---

# 复核 CANNBench 精度

已有实验先查看对应轮次的设备回执和日志。新建原版实验可用 `./cannbench.sh baseline Exp --case 12`。该命令在精度通过后还会计时。普通 `run` 自带基线。由控制器持有设备槽并调用[精度实现](../../src/open_science/ascendc/npu/precision.py)，规划和实施 Agent 不直接运行设备命令。

## 检查顺序

1. 核对源码指纹、测量身份、输入用例和设备。设备进程在独立目录恢复 Direct Launch 工程，构建并加载该版本动态库。
2. 使用 CANNBench v2.1.1 的 `Evaluator.evaluate_case`。由 `eval_seed=0` 和用例 ID 派生种子，执行官方输入处理、Golden 与 `relative_error` 检查。遵循算子输出选择和阈值，记录 `case_seed`、`checker_metrics` 和特殊值警告。
3. 仅当 `precision_protocol` 匹配、`checker_passed` 为真、命令退出码为 0、日志含 `precision=PASS`、`precision/command_pass.json` 和 `precision/precision.json` 与当前源码及产物一致时允许进入计时。保留原始输入和动态库。
4. 失败时沿报告的 log 路径核对详细日志，记录首个直接错误。环境问题交还控制器处理。只有编译器直接证据可进入 compile_fix，精度失败反馈父版本重规划。固定五例模式在全部精度通过后开始计时，任一失败即记录用例并停止本次验证。
