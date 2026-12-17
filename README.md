# AscendC Optim

面向昇腾的 Agent 自动化算子优化框架。规划 Agent 从完整 Host 和 Kernel 源码推导优化策略，实施 Agent 在独立子版本中修改代码。控制器负责版本管理、编译部署、精度校验和性能采集，保留可复用的优化版本和验证证据。

## CANNBench 本地运行

在配置好 `/data/lu/activate_evokernel.sh` 的昇腾主机上运行。脚本自动激活环境。第一次建议用 Exp 的 BF16 非对齐用例 12 测试本地工具链。

```bash
./cannbench.sh Exp --case 12 --baseline
./cannbench.sh Exp --case 12
```

第一条只编译和测量基线，无需 Codex CLI。第二条复用有效基线，启动现有 Agent 控制器。省略 `--case` 默认用例 1。两条命令都不访问 CANNBench 评测服务。详见[本地运行说明](docs/cannbench_local.md)。

本地时延使用 CANNBench v2.1.1 的 `OpRunner` 和 `PerfEvaluator`。试跑 1 次、预热 3 次、正式采集 5 次。每次调用包含的所有 Kernel 时延先求和，再取 5 次总耗时的中位数。旧计时结果保留在原工作区，升级后首次运行重新建立基线。

## 优化流程

```text
_0 基线精度与时延
       ↓
完整源码分析 → 冻结策略 → 创建子版本 → 实施与静态校验
       ↑                                    ↓
       │                                精度 PASS
       │                                    ↓
       └── 接受并继续 ← 降幅 > 5% ← 采集设备时延
                                      ↓ 降幅 ≤ 5%
                                  保留已接受的最佳版本
```

- 每个算子使用独立的规划和实施会话。单个控制器有 4 个工作线程，最多同时运行 2 个 Agent。三个套件分别管理队列，共用一个设备验证槽。
- 每轮形成一份有源码证据的策略。没有确定可实施的优化时，以 `strategy:null` 结束。接受第 4 个子版本后直接结束。
- 只修改子版本的 `op_host/` 和 `op_kernel/`，复用 `CppExtension`。源码指纹变化后，旧的精度和时延结果失效。
- 在固定原始输入上与 PyTorch reference 比较，FP32 下使用 `atol=rtol=1e-2`。精度通过后，CANNBenchLocal 采用官方 `elapsed_us`。原有 910B 套件在 msprof 外预热一次，再采集一次 PipeUtilization 的 `Task Duration(us)`。
- 子版本时延相对此前最低有效时延严格下降超过 5% 才继续。编译失败可依据直接证据在原策略内修复，精度失败或编译修复用尽后退回父版本重新规划。

## 代码入口

| 组件 | 职责 |
|---|---|
| [控制器](.codex/run_kernelbench_optimization.py) | 管理队列、Agent 会话、版本、设备锁和失败恢复 |
| [套件配置](.codex/suite_config.py) | 解析工程、算子规格及 PyTorch reference 映射 |
| [架构知识](.codex/kernel-knowledge/) | 提供硬件容量、数据搬运、计算和同步约束 |
| [kernel-strategy](.codex/skills/kernel-strategy/SKILL.md) | 生成并校验 `planning.json` 和 `strategy.json` |
| [kernel-implementation](.codex/skills/kernel-implementation/SKILL.md) | 实施冻结策略，检查源码变化并记录 `implementation.json` |
| [kernel-precision](.codex/skills/kernel-precision/SKILL.md) | 构建、安装独立 vendor、校验精度 |
| [kernel-performance](.codex/skills/kernel-performance/SKILL.md) | 采集时延并判断是否接受子版本 |

## 运行原有 910B 套件

需要 Codex CLI、CANN、Torch-NPU、AscendC SDK 和可用的 910B 设备。当前架构索引包含 Ascend910B2C。原始工程和工作版本均保存在本机，Git 只管理框架、知识库、测试和文档。

```text
kernel/<Suite>/<OperatorName>/                 原始工程，只读
kernel/pytorch-references/<ReferenceSuite>/   PyTorch reference，只读
kernel_workspace/<Suite>/<OperatorName>_0/    基线工作版本
```

套件可选 `KernelBench910B`、`Attention910B`、`MHC910B`，对应的 reference 目录为 `KernelBench`、`Attention`、`MHC`。在仓库根目录运行命令，每个新 shell 先激活环境。首次使用时探测设备，三个套件共用这份硬件配置。

```bash
source /data/lu/activate_evokernel.sh
python .codex/skills/kernel-performance/scripts/probe_hardware.py --device 0
```

KernelBench 需预先准备完整的 `_0` 工程及 `workspace.json`。Attention 和 MHC 可在首次准备工作区时使用 [初始化脚本](.codex/prepare_suite_workspace.py)，例如下列命令。

```bash
python .codex/prepare_suite_workspace.py --suite Attention910B
```

首次建队或需要根据已有版本重建队列时执行 `--rebuild`。它会重置队列和进度日志。已有队列恢复运行时直接执行第二行。

```bash
python .codex/run_kernelbench_optimization.py --suite KernelBench910B --rebuild
python .codex/run_kernelbench_optimization.py --suite KernelBench910B
```

下列管理命令分别用于查看下一阶段、在环境恢复后重置相关失败项、从已接受的最佳版本重开指定算子。重开会归档后续版本并重建目标队列。修改队列前先停止同一套件的控制器。

```bash
python .codex/run_kernelbench_optimization.py --suite KernelBench910B --show-stages
python .codex/run_kernelbench_optimization.py --suite KernelBench910B --recover-environment-failures
python .codex/run_kernelbench_optimization.py --suite KernelBench910B --reopen-ops 'SoftmaxCustom,LayerNormCustom'
```

## 查看结果

```text
kernel_workspace/<Suite>/
├── optimization_queue.json       各算子状态、停止原因和重规划历史
├── optimization_progress.tsv     各阶段执行记录
├── optimization_runs/            Agent 输入、输出与控制器命令日志
├── archives/                     重开版本及失败策略归档
└── <OperatorName>_<version>/
    ├── workspace.json            父版本、vendor、状态和源码指纹
    ├── op_host/、op_kernel/、CppExtension/
    ├── strategy/                 规划、策略或实施记录
    ├── precision/                precision.json 和构建、验证日志
    └── performance/              latency.json、原始 CSV 和 msprof 日志
```

可通过 `performance/latency.json` 中的 `accepted`、`task_duration_us` 和 `improvement_percent` 了解每轮结果。[历史性能汇总](docs/operator_optimization_summary.md) 收录 83 个算子，其中 KernelBench 45 个、Attention 29 个、MHC 9 个。表中按已验证最低时延展示结果，继续迭代时使用已接受版本。详细契约见 [AGENTS.md](AGENTS.md)。

## 测试

```bash
source /data/lu/activate_evokernel.sh
python -m unittest discover -s .codex/tests -p 'test_*.py'
for skill in kernel-strategy kernel-implementation kernel-precision kernel-performance; do
  python -m unittest discover -s ".codex/skills/$skill/tests" -p 'test_*.py' || exit 1
done
```
