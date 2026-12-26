# OpenRSI 的 CANNBench 本地设备验证

单题、批量和远程设备都使用同一套 [OpenRSI 实验流程](openrsi.md)。本页说明本机设备依赖和真机验证过程。

在有昇腾卡的主机上直接编译和测量候选内核。每轮验证只需要本地 NPU，不使用 CANNBench 账号、评测队列或提交额度。Agent 模式仍需可用的 Codex CLI 及模型服务。

## 第一次运行

按[实验使用指南](openrsi.md)准备主控环境和固定题库，先运行 `./cannbench.sh doctor` 检查依赖。

目标机的 `/data/lu/activate_evokernel.sh` 应激活 Python 3.11 以上环境，配置 `ASCEND_HOME_PATH`、CANN、匹配的 PyTorch 与 torch_npu。需要可见的进程内设备 0（[评测卡映射](openrsi.md#限定评测用卡)）、可导出 CSV 的 `torch_npu.profiler`、Bisheng、CMake、g++、setuptools、wheel、NumPy 和 PyYAML。部分算子的 Golden 还需要额外依赖。Agent 模式还需要 npu-smi、可读的 SDK 头文件、可写的 `/data/lu/ascendc-tmp` 和已登录的 Codex CLI。脚本会自动执行激活脚本。

升级时请使用包含 `cann-bench/src/cann_bench_utils/` 和 `cann-bench/src/kernel_eval/` 的完整运行包。首次验证会在工作区编译官方升频、清缓存和设备复制辅助库，按环境指纹缓存在 `kernel_workspace/CANNBenchLocal/native/` 下。无需手动安装 wheel。计时协议已纳入环境指纹，旧工作区保留，固定五例启动时仅校验并复用已登记的 V0 记录。

```bash
./cannbench.sh baseline Exp --case 12
```

第 12 例是长度 1,000,007 的 BF16 输入，base 为 -1，scale 和 shift 均为 0.5。单独运行 baseline 会建立独立实验。完整优化已包含原版验证，可以直接运行下面的命令。

```bash
./cannbench.sh run Exp --case 12 --output runs/exp
```

默认优化使用 910B2C 已验证的 V0 源码与每个算子固定的 5 个代表用例。指定 `--case` 或显式选择 `--source aoa`、`--source jiaqian` 可独立运行单例。多个算子使用 `./cannbench.sh batch Exp SwiGlu --case 1 --output runs/pair`。常规实验通过 `kernel_workspace/device_validation.lock` 串行执行真机验证。中断后使用 `./cannbench.sh resume runs/exp` 恢复单题。

## 设备和结果边界

| 环境 | 支持范围 |
|---|---|
| 910B、Ascend910_93 系列 | 支持基线和 Agent 入口。按 Direct Launch 模板选择 dav-2201，启动 Agent 前通过 PlatformAscendC 和本机 SoC 配置核对硬件容量和核数 |
| Ascend950 系列 | 可以尝试 `--baseline`，使用模板中的 ascend950 编译目标。现有知识库缺少 dav-3510，暂停自动规划 |
| 只有 CPU 或 CUDA GPU | 可运行离线测试，无法测出昇腾设备时延 |

默认优先选择 jiaqian 的 39 个社区实现，其余算子选择 aoa。可用 `./cannbench.sh sources Exp` 查看固定来源。源码可用性不保证目标设备能编译运行。

## 每轮验证

1. 在独立目录内准备 `_0`，不复制历史远端任务。将 `op_plugin/` 映射成只读的 `op_host/`，保留 `op_kernel/`。Agent 只能修改子版本的 `op_kernel/`。编译时在临时目录恢复 Direct Launch 结构，直接执行模板的 `cmake_build`，省去构建和安装 wheel。
2. 使用 CANNBench v2.1.1 的 `Evaluator.evaluate_case`，由 `eval_seed=0` 与用例 ID 派生种子。独立发布包的扁平 proto.yaml 通过官方解析器在内存中加载。输入预处理、FP64 CPU Golden、输出选择、阈值与 relative_error 判定均遵循官方实现。真机回执要求 `precision_protocol` 匹配且 `checker_passed` 为真。
3. 子版本复用基线输入。精度命令退出码为 0、日志含 `precision=PASS` 且报告、源码指纹与产物一致后，复用本版本的 `.so`。官方 `OpRunner` 负责升频和清缓存，`PerfEvaluator` 恢复每次调用的输入、先试跑 1 次、预热 3 次，再独立采集 5 次。计时进程不运行 Golden。
4. 规划输入含所有公开形状、类型和属性。五例精度全部通过后再逐例计时。每例以五次调用总耗时的中位数计分。五例时延几何平均值须低于父版，每例相对父版和固定 V0 的增幅均不得超过 5%。降幅在 0 到 1% 之间（含 1%，不含 0）时复测一次，复测也须通过上述条件，成绩沿用首测。持平、变慢、超限或无策略均保留最佳版本，计入 10 轮规划。
5. 在主控实验目录的 `summary.json` 查看基线、最佳时延和停止原因。实验不会自动上传源码。

## 时延的含义

沿用 CANNBench v2.1.1 的 `restored_io_v2` 默认计时流程。每次正式调用独占一个 `torch_npu.profiler` 采集窗口。官方评测器将该窗口中所有 `kernel_details.csv` 记录的 `Duration(us)` 累加，再对 5 个总耗时取中位数，保留两位小数作为 `elapsed_us`。编译、准备输入、预热和清理所用的主机时间不参与该指标。

例如某次实验的 5 个总耗时为 10、10、3、22、102 μs，计入门禁的是 10 μs。`op_times` 仅用于诊断。逐 Kernel 中位数相加可能得到不同的数值，禁止用于门禁。采样缺失、CSV 无效、官方完整性检查失败均会停止本轮，不回退到单次 msprof 或 CPU 计时。

## 查看结果和排错

设备工作目录为 `kernel_workspace/CANNBenchLocal/openrsi/<run_id>/case_<编号>/<算子>_<版本>/`。

| 文件 | 内容 |
|---|---|
| `workspace.json`、`cannbench.json` | 版本、状态、数据与设备信息 |
| `precision/precision.json`、`precision/precision_run.log` | 精度、输入规格、编译及运行错误 |
| `precision/inputs.pt`、`precision/_C.abi3.so` | 复现时延所需的固定输入和动态库 |
| `performance/samples/{0..4}/kernel_details.csv` | 五次正式调用的原始 Kernel 记录 |
| `performance/samples/{0..4}/api_statistic.csv` | 各次采集的 API 调用统计，供官方完整性检查 |
| `performance/msprof.log` | 沿用原日志路径，记录官方 profiler 和辅助库构建信息 |
| `performance/latency.json` | `step_kernel_us`、`elapsed_us`、计时协议、原始数据指纹、收益和接受状态 |
| `strategy/` | 规划、策略及实施记录 |

没有 CSV 时先查看 `msprof.log`，再看同级实验目录下的 `optimization_runs/`。原始采样文件缺失或发生变化后不能复用时延。输入或编译产物丢失后需要重新验证精度。无需复制旧机器的 `kernel_workspace`、Token 或私有提交记录。

## 同一版本的多用例复用

同一设备上连续评测同一源码版本时，调用方在用例循环外打开 `stage.Session()`，对每个用例向 `worker.validate` 传入该 session。每个命令保留单独的退出码、日志和设备锁。NPU 进程只加载一次扩展，后续用例核对源码、版本、编译与运行环境及动态库摘要。切换版本必须新开会话。精度不一致只阻止本例计时，运行时异常会关闭当前进程。

每张卡在 `kernel_workspace/CANNBenchLocal/official-tensors` 下独立使用官方 TensorCache，按 4 GiB 目标清理旧条目。安装 safetensors 可启用缓存，缺少依赖、空间不足或存在不支持的 get_input 时由官方评测器现场生成。只有官方校验通过的缓存可复用。每例重新运行候选并判定，性能使用精度阶段保存的实际输入与动态库。

这里的本地精度门禁使用整数精确比较及浮点逐元素比较。CANNBench 的数值检查器可使用算子专用阈值、升精度及原精度参考。两套判定应分开记录，不能直接将诊断结果用作计时通过标记。

### 四卡全量基线调度

本次 60 个算子的独立基线队列使用 [baseline_queue](../src/open_science/ascendc/baseline_queue/) 中的脚本。队列目录中的 queue.json 固定源码、用例、版本和可用卡映射。空闲卡在 dispatch.lock 保护下领取整个算子，写入 assignments.json 后再探测设备。同一算子的 20 例复用进程和动态库，逐例验证和计时。重启时各卡先恢复已领取的算子，跳过已有回执的用例。保留 assignments.json 以便核对测量设备。普通单题命令仍按原有设备映射运行。

progress.json 的 unassigned_cases 表示尚未绑定设备的用例数。单卡统计只包含已领取的用例。累计至少 20 例有效计时后，根据平均用时和活跃卡数估算整体完成时间。

CANNBench v2.1.1 默认启用 perf_restore_inputs。此时 Evaluator._should_batch_perf 返回 False，OpRunner.begin_perf_batch 拒绝合并采样。沿用 restored_io_v2，每例预热 3 次、独立测量 5 次。

## 旧版队列的离线同步

在主控机配置好设备 SSH 连接后，可单独同步已有队列。以下命令只读取设备评测结果并在本地生成摘要，不启动优化、模型或候选版本。

```bash
PYTHONPATH=src .venv/bin/python -B runs/ascendc/baseline-300-v5/sync.py --once
```

`progress.json` 给出远端最近一次汇总，`planning_inputs/<算子名>.json` 保存固定五例的离线摘要。同步先校验来源、用例分配、源码指纹、采样文件校验和与五次调用总时延，再按官方记录的五次总时延取中位数。失败或待测用例只记录状态。参考表的估算值单独标记。逻辑输入输出字节数与耗时的比值不能当成实测 GM 带宽。

旧指针 `runs/ascendc/active-baseline.json` 仅用于独立单例的辅助上下文。默认五例使用[已登记的 V0](openrsi.md#默认五例评估)。
