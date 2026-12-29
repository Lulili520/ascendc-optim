# 算子优化系统的模块与数据流

跨算子进化请使用 [generations](generations.md)。下文的单题和普通批次命令独立运行。

这个项目用 OpenRSI 管理实验。每轮迭代的对象是一个算子的实现。Agent 可以提出策略并修改候选源码，评测代码、原版源码、Golden 和接受规则保持固定。代际控制器依据反思生成候选 Agent 的方法与经验快照，评测通过后切换版本，模型权重保持固定。

## 源码目录

```text
src/open_science/
├── cli/          命令、参数和终端输出
├── cannbench/    题库、公开用例与基线来源
├── generations/  快照、代际调度、经验归纳与整代评估
├── experiments/  单题、批量、对照实验和停止条件
├── agents/       规划、实施与版本选择
├── knowledge/    加载领域知识、筛选条目和管理经验
├── ascendc/      补丁约束、设备运行和测量复核
├── reporting/    实验摘要、最佳补丁与证据汇总
├── core/         数据契约、指标和组件接口
└── engine/       轮次、预算、状态存储和恢复
```

## 一次实验怎么走

以 `./cannbench.sh run Exp --output runs/exp` 为例。主控机运行实验引擎和 Codex，设备机运行编译与测量。两者可以在同一台昇腾主机上。

```mermaid
flowchart TD
    A[选择算子、源码和用例] --> B[锁定环境与预算]
    B --> C[恢复 V0 并核验五例基线]
    C --> D[Idea 读取当前最佳源码并规划]
    D -->|有策略| E[Exec 在子版本生成补丁]
    E --> F[同卡复用编译，五例精度通过后计时]
    F -->|验证通过| G[主控核对证据并由 Evolve 比较时延]
    G -->|综合提速且单例退化不超过 5% 时更新| J{达到规划轮数或预算耗尽？}
    F -->|编译失败且可修复| E
    F -->|精度失败或修复用尽| J
    D -->|无策略| J
    J -->|否| D
    J -->|是| H[汇总已验证结果与最佳补丁]
    H --> I[固定补丁在独立用例复核]
```

最后一步由 `verify` 或 `study` 触发。默认优化使用 910B2C 已验证的 V0 源码与每个算子固定的 5 个代表用例。指定 `--case` 或显式选择 `--source aoa`、`--source jiaqian` 可独立运行单例。基线失败时停止该算子，后续测量失败时保留已有证据。设备故障不作为修改算子数学逻辑的依据。

## 代码改在哪里

所有主控代码都在 [src/open_science](../src/open_science/) 下。按下面的顺序可以从用户命令追到一次候选的保留决定。

| 职责 | 代码入口 | 输入和产出 |
|---|---|---|
| 命令入口 | [cli/arguments.py](../src/open_science/cli/arguments.py)、[commands.py](../src/open_science/cli/commands.py) | 解析参数、检查选项组合、分发命令、打印结果 |
| 题库与基线 | [cannbench/catalog.py](../src/open_science/cannbench/catalog.py)、[providers.py](../src/open_science/cannbench/providers.py) | 将算子名、函数别名和用例号解析为只读源码、提交号和任务契约 |
| 实验编排 | [experiments/session.py](../src/open_science/experiments/session.py)、[controller.py](../src/open_science/experiments/controller.py)、[workflow.py](../src/open_science/experiments/workflow.py) | 绑定任务和设备，组装 Agent 与评估器，根据回执决定下一轮、修复、重规划或结束 |
| 策略、实施与选择 | [agents/idea.py](../src/open_science/agents/idea.py)、[execute.py](../src/open_science/agents/execute.py)、[evolve.py](../src/open_science/agents/evolve.py) | 读取父版本，冻结策略，生成候选补丁，按有效时延选择后续父版本 |
| AscendC 验证 | [ascendc/live.py](../src/open_science/ascendc/live.py)、[npu/worker.py](../src/open_science/ascendc/npu/worker.py)、[evaluator.py](../src/open_science/ascendc/evaluator.py) | 将补丁送到设备，验证精度，采集原始计时证据，主控复核回执 |
| 结果与证据 | [reporting/summary.py](../src/open_science/reporting/summary.py)、[knowledge.py](../src/open_science/reporting/knowledge.py) | 导出单次实验摘要和最佳补丁，跨实验关联问题、策略、测量和决定 |

通用能力由两个模块提供。[core/](../src/open_science/core/) 定义任务、候选、指标、预算和组件接口。[engine/](../src/open_science/engine/) 驱动轮次，记录评测费用和事务，通过 [storage/](../src/open_science/engine/storage/) 保存可恢复状态。两者都可以独立于 AscendC 和 CANNBench 加载。

### 单题、批量和对照实验如何复用

- **单题**用 `run` 优化，`baseline` 只测原版，`resume` 读取同一任务的进度，`verify` 在指定用例上测原版和固定补丁。
- **批量**由 [batch.py](../src/open_science/experiments/batch.py) 固定每题的源码、用例和预算，串行调用单题流程。单题的状态写入批次 `progress.json`。
- **对照实验**由 [study.py](../src/open_science/experiments/study.py) 将优化、选版和最终复核用例分开。比较不同选题方法时，复核阶段只测试已经选定的补丁。
- **离线**用 `plan` 查看对照设计，用 `batch --dry-run` 查看批次。两者都不会创建真机实验。用 `replay` 检查历史证据和空策略结束流程，结果标记为 `mock`。

### 实验经验怎样进入下一轮

同一次优化中，成功的候选会成为下一轮的父版本。编译或精度失败时，规划器可以读取直接错误证据。两种反馈都绑定当前任务。跨实验时，`report` 生成的 `knowledge.json` 供人检查哪些策略在什么条件下有效。要比较新的选题方法，修改 `experiments/study.py` 中的选择逻辑，固定评测契约、选版集和复核集，再比较加速比与回退用例数。

[实验记忆](knowledge.md)由 `learn` 独立复核并显式发布。普通实验固定当前经验快照，按测量身份和父源码选择复核提示。对照实验禁用经验提示。

### 哪些规则需要保持一致

- [patches.py](../src/open_science/ascendc/patches.py) 将 `op_plugin/` 映射为只读的 `op_host/`。补丁只允许修改子版本中已有的 `op_kernel/` 源文件。提交给设备前要能在干净的原始副本上重放。
- [contract.py](../src/open_science/ascendc/contract.py) 定义共享的测量协议和时延比较规则。通过精度验证后，先按调用汇总所有 Kernel 时延，再取 5 次调用的中位数。五例配对后要求综合提速，单例时延增幅不得超过 5%。
- [workflow.py](../src/open_science/experiments/workflow.py) 只读取状态和执行回执。基线后，正式代际每题 5 轮，独立单题和批量默认 10 轮。每轮可修复编译错误 3 次，修复不额外计入规划轮数。设备验证共用 `kernel_workspace/device_validation.lock`。
- [runtime.py](../src/open_science/ascendc/runtime.py) 按清单构建设备包。规划、模型访问、实验数据库和报告都留在主控机。切换主控或设备代码后，已有实验仍要求原代码指纹。远端部署请使用独立的新目录，详见[设备连接](openrsi.md#设备连接)。

## 线上评测与本地实验

[950DT 提交入口](submission.md)独立于 OpenRSI 流程。[bundle.py](../src/open_science/cannbench/bundle.py) 从固定提交读取单题源码，[site.py](../src/open_science/cannbench/site.py) 访问官方网站，[online.py](../src/open_science/cannbench/online.py) 保存预检、提交回执和查询结果。只有显式执行 `submit.sh` 的联网选项才访问网站。线上成绩不参与本地父版本选择。

## 源码、实验数据和开发环境

| 位置 | 用途 | 管理方式 |
|---|---|---|
| [repositories/](../repositories/README.md) | 4 个上游 Git 仓库和来源锁定文件 | 固定上游提交，用恢复脚本重建 |
| `kernel/` | 题库快照、官方用例、Golden、原始工程 | 只读，独立于工作副本 |
| [skills/](../skills/)、[knowledge/](../knowledge/) | 规划、实施、精度、时延契约和架构知识 | 与代码共同维护，修改后重新验证 |
| `runs/` 或 `--output` 指定目录 | 主控计划、实验状态、补丁、报告 | 需要恢复或追溯时保留 |
| `kernel_workspace/` | 设备版本和测量记录 | 保留设备证据和已有工作区 |
| `.venv/` | 主控、测试、看板与本地 Qwen 共用的 Python 环境 | 依赖由 `pyproject.toml` 声明，运行中保留 |
| [deploy/](../deploy/README.md) | 可选的本地 Qwen 服务入口 | 运行目录默认为项目外的 `../services/qwen38/`，可用 `QWEN_HOME` 指定 |
| `.cache/pytest/`、`.cache/ruff/` | 单元测试和代码检查缓存 | 随工具自动生成，可清理 |

查一次实验先看 `summary.json` 的 `reason`、`baseline_us`、`best_us` 和 `history`。要解释某个决定，查看 `plans/` 的冻结策略、`attempts/` 的实施记录、`receipts/` 的操作请求和 `evidence/` 的设备回执。要继续实验，保留整个目录，尤其是 `task.json`、`pinned.json` 和 `rsi/state.sqlite`。只有 `best.json` 和 `best.patch` 无法恢复完整进度。
