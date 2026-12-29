# CANNBot 与 OpenRSI 的分工

[CANNBot](cannbot.md) 提供单次尝试的分析、实施方法和任务图。[OpenRSI](../src/open_science/openrsi.py) 在外层安排实验，按三个时间尺度更新算子源码、Agent 输入和模型候选。默认运行方式见[代际实验](generations.md)。

## 源码目录

```text
src/open_science/
├── openrsi.py       三层调度入口、实验身份、跨代继承与恢复
├── cannbot/         单次尝试的任务图、策略分析、实施和回执
├── operator_rsi/    轮次、修复、选版、并发、证据复核与最终验证
├── agent_rsi/       冻结 Agent、归纳经验、整代评价和候选生成
├── model_rsi/       双代调度、数据审核、训练、检查点与离线评估
├── harness/         Claude Code、Codex、模型认证和进程隔离
├── ascendc/         源码工作区、设备运行、精度与时延评测
├── cannbench/       题库、公开用例与基线来源
├── knowledge/       领域知识检索与经验管理
├── cli/             命令行入口
├── reporting/       实验摘要、最佳补丁与证据汇总
├── core/            数据契约、指标和组件接口
└── engine/          执行引擎、预算、状态存储和恢复
```

## 一次实验怎么走

```mermaid
flowchart TD
    A[OpenRSI 冻结初代 Agent 与 CANNBot 工作流] --> B[Operator RSI 核验五例基线]
    B --> C[CANNBot 分析当前最佳源码并冻结方案]
    C -->|有方案| D[CANNBot 在子版本实施]
    C -->|空策略或无效方案| F[记录结果与反思]
    D --> E[AscendC 编译、五例精度与时延]
    E -->|编译错误且可修复| D
    E -->|有结果| G[Operator RSI 按验收规则选版]
    G --> F
    F -->|尚有轮次| C
    F -->|60 题各完成 5 轮| H[Agent RSI 评估本代并生成候选]
    H -->|第二代结束后每两代一次| I[Model RSI 审核样本并按条件训练]
    H -->|还有下一代| J[继承最佳源码和候选 Agent]
    I -->|还有下一代| J
    J --> B
```

单题入口 `cannbot` 与整代入口 `generations` 共用 [pool.execute_one](../src/open_science/operator_rsi/pool.py)。前者只运行算子循环。后者在整代完整后才调用 [Agent RSI](../src/open_science/agent_rsi/controller.py)，每两代触发 [Model RSI](../src/open_science/model_rsi/schedule.py)。模型候选独立保存，不能自动替换在线 GLM。

### 一轮的边界

- [CANNBot 任务图](../src/open_science/cannbot/operator.yaml) 定义基线、分析、实施和汇总的执行顺序。每次尝试只处理一份假设。编译修复沿用原方案，由外层决定重试次数。
- [Harness](../src/open_science/harness/runner.py) 负责模型和工具执行。工作流身份记录在 `operator_workflow`，模型与执行环境记录在 `runtime`。新代际实验切换 Harness 时仍使用同一套 CANNBot 任务图。
- [Operator RSI 审计](../src/open_science/operator_rsi/audit.py) 复核设备证据、父版、冻结方案、补丁和四阶段回执。回执不一致时停止汇总，防止错误结果进入学习数据。
- 基线不计轮。每个算子保留独立最佳版本。Agent 的晋级或回退不覆盖算子的最佳补丁。

## 代码改在哪里

所有主控代码都在 [src/open_science](../src/open_science/) 下。按下面的顺序可以从用户命令追到一次候选的保留决定。

| 职责 | 代码入口 | 输入和产出 |
|---|---|---|
| 命令入口 | [cli/arguments.py](../src/open_science/cli/arguments.py)、[commands.py](../src/open_science/cli/commands.py) | 解析参数、检查选项组合、分发命令、打印结果 |
| 题库与基线 | [cannbench/catalog.py](../src/open_science/cannbench/catalog.py)、[providers.py](../src/open_science/cannbench/providers.py) | 将算子名、函数别名和用例号解析为只读源码、提交号和任务契约 |
| 实验编排 | [operator_rsi/session.py](../src/open_science/operator_rsi/session.py)、[controller.py](../src/open_science/operator_rsi/controller.py)、[workflow.py](../src/open_science/operator_rsi/workflow.py) | 绑定任务和设备，组装 Agent 与评估器，根据回执决定下一轮、修复、重规划或结束 |
| 策略、实施与选择 | [cannbot/idea.py](../src/open_science/cannbot/idea.py)、[execute.py](../src/open_science/cannbot/execute.py)、[evolve.py](../src/open_science/operator_rsi/evolve.py) | 读取父版本，冻结策略，生成候选补丁，按有效时延选择后续父版本 |
| AscendC 验证 | [ascendc/live.py](../src/open_science/ascendc/live.py)、[npu/worker.py](../src/open_science/ascendc/npu/worker.py)、[evaluator.py](../src/open_science/ascendc/evaluator.py) | 将补丁送到设备，验证精度，采集原始计时证据，主控复核回执 |
| 结果与证据 | [reporting/summary.py](../src/open_science/reporting/summary.py)、[knowledge.py](../src/open_science/reporting/knowledge.py) | 导出单次实验摘要和最佳补丁，跨实验关联问题、策略、测量和决定 |

通用能力由两个模块提供。[core/](../src/open_science/core/) 定义任务、候选、指标、预算和组件接口。[engine/](../src/open_science/engine/) 驱动轮次，记录评测费用和事务，通过 [storage/](../src/open_science/engine/storage/) 保存可恢复状态。两者都可以独立于 AscendC 和 CANNBench 加载。

### 单题、批量和对照实验如何复用

- **单题**用 `run` 优化，`baseline` 只测原版，`resume` 读取同一任务的进度，`verify` 在指定用例上测原版和固定补丁。
- **批量**由 [batch.py](../src/open_science/operator_rsi/batch.py) 固定每题的源码、用例和预算，串行调用单题流程。单题的状态写入批次 `progress.json`。
- **对照实验**由 [study.py](../src/open_science/operator_rsi/study.py) 将优化、选版和最终复核用例分开。比较不同选题方法时，复核阶段只测试已经选定的补丁。
- **离线**用 `plan` 查看对照设计，用 `batch --dry-run` 查看批次。两者都不会创建真机实验。用 `replay` 检查历史证据和空策略结束流程，结果标记为 `mock`。

### 实验经验怎样进入下一轮

同一次优化中，成功的候选会成为下一轮的父版本。编译或精度失败时，规划器可以读取直接错误证据。两种反馈都绑定当前任务。跨实验时，`report` 生成的 `knowledge.json` 供人检查哪些策略在什么条件下有效。要比较新的选题方法，修改 `operator_rsi/study.py` 中的选择逻辑，固定评测契约、选版集和复核集，再比较加速比与回退用例数。

[实验记忆](knowledge.md)由 `learn` 独立复核并显式发布。普通实验固定当前经验快照，按测量身份和父源码选择复核提示。对照实验禁用经验提示。

### 哪些规则需要保持一致

- [patches.py](../src/open_science/ascendc/patches.py) 将 `op_plugin/` 映射为只读的 `op_host/`。补丁只允许修改子版本中已有的 `op_kernel/` 源文件。提交给设备前要能在干净的原始副本上重放。
- [contract.py](../src/open_science/ascendc/contract.py) 定义共享的测量协议和时延比较规则。通过精度验证后，先按调用汇总所有 Kernel 时延，再取 5 次调用的中位数。五例配对后要求综合提速，单例时延增幅不得超过 5%。
- [workflow.py](../src/open_science/operator_rsi/workflow.py) 只读取状态和执行回执。基线后，正式代际每题 5 轮，`cannbot` 单题默认 5 轮，普通 `run` 和 `batch` 默认 10 轮。每轮可修复编译错误 3 次，修复不额外计入规划轮数。每张物理卡的精度与时延验证共用一个验证槽。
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
