---
name: kernel-performance
description: 按套件采集精度通过后的设备时延。CANNBenchLocal 复用官方 OpRunner 和 PerfEvaluator，其余 910B 套件使用单次 msprof Task Duration。低于此前最低有效时延就接受并继续优化。
---

# Kernel Performance

## CANNBenchLocal

`./cannbench.sh` 调度本入口的[官方采集适配器](scripts/cannbench_profile.py)。要求精度命令成功标记、用例、设备、源码指纹和编译产物一致。持有全局验证锁，使用精度阶段的 Direct Launch 动态库与固定输入。性能阶段不运行 Golden。

使用 v2.1.1 的 `OpRunner.run_ai_op` 和 `PerfEvaluator`，开启输入恢复、升频和清缓存。先试跑 1 次、预热 3 次，再独立采集 5 次。对每次调用的全部 `kernel_details.csv` 行累加 `Duration(us)`，取 5 次总耗时的中位数并保留两位小数。只用官方返回的 `elapsed_us` 作门禁，禁止通过名称过滤 Kernel、累加逐 Kernel 中位数或回退到单次计时。

保存 `performance/samples/{0..4}/` 下原始 `kernel_details.csv`、`api_statistic.csv` 和 `performance/msprof.log`。采样不完整或完整性检查失败即停止。仅在所有验证通过后写 `performance/latency.json`。子版本的 `elapsed_us` 低于相同协议下的历史最低值就接受并继续优化。持平或变慢时保留此前最佳版本并停止。

## 原有 910B 套件

```bash
source /data/lu/activate_evokernel.sh
python .codex/skills/kernel-performance/scripts/collect_performance.py \
  <OperatorName> --suite <KernelBench910B|Attention910B|MHC910B> \
  --device 0 --project-dir <OperatorName_version>
```

`--suite` 默认 `KernelBench910B`；不同 suite 的工作版本和历史最佳不得交叉比较。

1. 校验当前源码对应的 precision PASS 和已安装 vendor。
   队列调度时与所有精度/性能命令共用唯一设备验证槽，采集全程不得存在另一 NPU Kernel 验证进程。
2. 在 `msprof` 外执行同一 shape/dtype 的自定义算子一次并同步。
3. 启动一个 `msprof`，显式使用 `--export=on`，只采 `PipeUtilization`，执行算子一次，只读取 `Task Duration(us)`。
4. 原样保存产生该值的 `performance/op_summary_PipeUtilization.csv`，并写 `performance/latency.json`。基线直接完成。子版本的 Task Duration 低于历史最低值就置 `PERFORMANCE_DONE` 并继续优化，持平或变慢则置 `PERFORMANCE_SCREENED_NO_IMPROVEMENT` 并停止算子。

无论成功或失败，都保留 `performance/msprof.log`；CSV 缺失时必须由该日志区分 msprof 执行失败、导出失败和目标任务缺失。

不运行 reference、不采七组指标、不采逐核 cycle、不根据性能生成策略。
