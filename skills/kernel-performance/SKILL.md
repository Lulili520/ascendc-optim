---
name: kernel-performance
description: 复核 CANNBench OpenRSI 的五次完整调用时延、原始采样、测量可比性与接受决定，排查计时失败。
---

# 复核 CANNBench 时延

普通实验由 `./cannbench.sh run` 调度。检查已有结果先读 `summary.json`，按候选 ID 和测量身份回溯设备回执。设备工作进程通过唯一验证槽调用[官方计时适配器](../../src/open_science/ascendc/npu/timing.py)。计时阶段复用精度通过的动态库和固定输入，不调用 Golden。

1. 核对设备、用例、输入、动态库、源码指纹和计时协议。只有精度证据仍有效才可测量。
2. 使用官方 OpRunner 和 PerfEvaluator 恢复输入、升频并清缓存。试跑一次、预热三次、独立采集五次。
3. 每次调用累加其全部 Kernel 的 Duration(us)，对五个总耗时取中位数并保留两位小数。对照官方 `elapsed_us`、`step_kernel_us` 与原始文件摘要。禁止过滤 Kernel 或降级为单次计时。
4. 检查 `performance/samples/{0..4}/` 中每组 kernel_details.csv 与 api_statistic.csv，及 `performance/latency.json`。缺失、损坏或采集失败时查看 `performance/msprof.log`，保留原始证据并报告失败。
5. 五例精度全部通过后再逐例计时。每例以五次调用总耗时的中位数计分。五例时延几何平均值须低于父版，每例相对父版和固定 V0 的增幅均不得超过 5%。降幅在 0 到 1% 之间（含 1%，不含 0）时复测一次，复测也须通过上述条件，成绩沿用首测。显式单例要求时延严格下降。持平或变慢保留历史最佳，未达到本次规划轮数则继续规划。计时失败不触发源码修复。主控按[评估器](../../src/open_science/ascendc/evaluator.py)复算。

启用独立流水诊断时，正式成绩完成后单独采样。诊断目录和回执与五次计时隔离，缺失指标不得补零。只按同一源码和用例解释可观察的流水信息。

## 小收益确认

确认使用相同设备、输入、源码和五次调用协议。主控保留 results 和 confirmation 两组证据。单卡面板将首测目录留在 first_performance，复用精度与动态库。跨卡面板使用独立操作重新验证。任一证据缺失都不能接受。不得选择两组中较快的一组。
