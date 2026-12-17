# CANNBench 本地优化

在有昇腾卡的主机上直接编译和测量候选内核。每轮验证只需要本地 NPU，不使用 CANNBench 账号、评测队列或提交额度。Agent 模式仍需可用的 Codex CLI 及模型服务。

## 第一次运行

运行包解压后进入 `ascendc-optim`。已有仓库可以使用相同命令，前提是 `kernel/CANNBench/v2.1.1/` 已包含 `operators.json`、`official-tasks/data/`、`ascendc/community/jiaqian/` 和 `cann-bench/` 中的模板及评测库。这些素材由运行包提供，Git 忽略 `kernel/`。

目标机的 `/data/lu/activate_evokernel.sh` 应激活 Python 3.10 以上环境，配置 `ASCEND_HOME_PATH`、CANN、匹配的 PyTorch 与 torch_npu。需要可见的逻辑卡 0、可导出 CSV 的 `torch_npu.profiler`、Bisheng、CMake、g++、setuptools、wheel、NumPy 和 PyYAML。部分算子的 Golden 还需要额外依赖。Agent 模式还需要 npu-smi、可读的 SDK 头文件、可写的 `/data/lu/ascendc-tmp` 和已登录的 Codex CLI。脚本会自动执行激活脚本。

升级时请使用包含 `cann-bench/src/cann_bench_utils/` 和 `cann-bench/src/kernel_eval/` 的完整运行包。首次计时会在工作区编译官方升频、清缓存和设备复制辅助库，按环境指纹缓存在 `kernel_workspace/CANNBenchLocal/native/` 下。无需手动安装 wheel。计时协议已纳入环境指纹，旧工作区保留，第一次运行会重新测量基线。

```bash
./cannbench.sh Exp --case 12 --baseline
```

这条命令只跑基线。第 12 例是长度 1,000,007 的 BF16 输入，base 为 -1，scale 和 shift 均为 0.5。成功后终端打印工作区、`elapsed_us` 和 5 次原始总耗时 `samples_us`。在同一台机器上继续执行即可开始优化。

```bash
./cannbench.sh Exp --case 12
```

省略 `--case` 默认用例 1。多个算子用空格分开，例如 `./cannbench.sh Exp SwiGlu --case 1`。每个算子在独立上下文规划和实施，所有套件通过 `kernel_workspace/device_validation.lock` 串行执行真机验证。重复启动会复用已通过验证的版本并保留重规划记录。

## 设备和结果边界

| 环境 | 支持范围 |
|---|---|
| 910B、Ascend910_93 系列 | 支持基线和 Agent 入口。按 Direct Launch 模板选择 dav-2201，启动 Agent 前通过 PlatformAscendC 和本机 SoC 配置核对硬件容量和核数 |
| Ascend950 系列 | 可以尝试 `--baseline`，使用模板中的 ascend950 编译目标。现有知识库缺少 dav-3510，暂停自动规划 |
| 只有 CPU 或 CUDA GPU | 可运行离线测试，无法测出昇腾设备时延 |

源码索引中的 60 道题有 39 道带旧版社区 Direct Launch 源码。可以自动生成这 39 道题的本地编译目录。每道题的接口、Golden、依赖及目标设备支持仍需分别验证。其余题目会报告缺少实现。一次调用可以启动多个 Kernel，包括多次启动同名 Kernel。

## 每轮验证

1. 在独立目录内准备 `_0`，不复制历史远端任务。将 `op_plugin/` 映射成只读的 `op_host/`，保留 `op_kernel/`。Agent 只能修改子版本的 `op_kernel/`。编译时在临时目录恢复 Direct Launch 结构，直接执行模板的 `cmake_build`，省去构建和安装 wheel。
2. 从同一版本的官网用例和 Golden 读取输入定义，使用随附 CANNBench 数据生成器，固定 seed 1234。先运行自定义内核，再在 CPU 上执行 Golden。核对输出数量、形状、类型，浮点输出转 FP32，使用 `atol=rtol=1e-2`。同号无穷允许，NaN 失败，整数要求精确相等。
3. 子版本复用基线输入。精度命令退出码为 0、日志含 `precision=PASS` 且报告、源码指纹与产物一致后，复用本版本的 `.so`。官方 `OpRunner` 负责升频和清缓存，`PerfEvaluator` 恢复每次调用的输入、先试跑 1 次、预热 3 次，再独立采集 5 次。计时进程不运行 Golden。
4. 规划输入含所有公开形状、类型和属性。**本地只验证一个固定用例**。只要 `elapsed_us` 低于此前最低有效值，就保留子版本并从它继续优化。例如从 10.00 μs 降至 9.99 μs 即可继续。时延持平或变慢、没有确定策略或接受第 4 个子版本即停止。切换用例会新建独立实验。单例时延不能换算成官方综合得分，也不能保证其他用例正确或其他硬件加速。
5. 终端输出最佳已接受版本和相对基线的降幅。若要确认榜单表现，另行使用官方评测。此脚本不自动上传源码。

## 时延的含义

沿用 CANNBench v2.1.1 的 `restored_io_v2` 默认计时流程。每次正式调用独占一个 `torch_npu.profiler` 采集窗口。官方评测器将该窗口中所有 `kernel_details.csv` 记录的 `Duration(us)` 累加，再对 5 个总耗时取中位数，保留两位小数作为 `elapsed_us`。编译、准备输入、预热和清理所用的主机时间不参与该指标。

例如某次实验的 5 个总耗时为 10、10、3、22、102 μs，计入门禁的是 10 μs。`op_times` 仅用于诊断。逐 Kernel 中位数相加可能得到不同的数值，禁止用于门禁。采样缺失、CSV 无效、官方完整性检查失败均会停止本轮，不回退到单次 msprof 或 CPU 计时。

## 查看结果和排错

工作目录为 `kernel_workspace/CANNBenchLocal/<SoC>-<环境指纹>/case_<编号>/<算子>_<版本>/`。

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
