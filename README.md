# AscendC Optim

| 框架 | Git 分支 |
|---|---|
| OpenRSI + Claude Code + CANNBot | `main`（当前分支） |
| OpenRSI + Codex | [`archive/openrsi-codex`](https://github.com/Lulili520/ascendc-optim/tree/archive/openrsi-codex) |

`main` 统一维护 [CANNBot 单轮优化](docs/cannbot.md)、Claude Code 执行环境和 OpenRSI 三层循环。GLM 和 Qwen 共用同一套代码，通过 `--profile` 切换。

OpenRSI 在主控机上规划和实施 AscendC 算子优化，在昇腾设备上验证精度和时延。默认使用 910B2C 的 60 个算子，每题固定 5 个代表用例。每代每题规划 5 轮，全部结束后执行一次 Agent RSI。每两代合并 600 轮记录，自动运行一次 Model RSI，审核并按条件训练策略 LoRA。

## 快速开始

首次使用请先[安装依赖并恢复题库](docs/openrsi.md#主控环境)。以下命令在项目根目录运行，只检查环境、来源和实验计划。

```bash
./cannbench.sh doctor
./cannbench.sh sources Exp
./cannbench.sh cannbot Exp --rounds 1 --dry-run
./cannbench.sh generations --dry-run
```

## 选择模型

| Claude Code 后端 | 代际实验预览 |
|---|---|
| GLM-5.4（默认） | `./cannbench.sh generations --profile cannbot-claude --dry-run` |
| 本地 Qwen3.8-27B | `./cannbench.sh generations --profile cannbot-qwen38 --dry-run` |

正式运行时请为不同配置指定独立的 `--output` 目录。模型服务、基线复用和轨迹位置见[运行指南](docs/cannbot.md)。

## 项目导航

| 要做的事 | 入口 |
|---|---|
| 准备策略训练数据和 LoRA 候选 | [Model RSI 使用指南](docs/model-rsi.md) |
| 了解完整流程 | [Worker、Monitor 与三层 RSI](docs/worker-monitor-rsi.md) · [三层 RSI 循环图](docs/visuals/openrsi-three-loops.html) · [一页速览](docs/rsi-flow.md#流程速览) · [完整流程与实测案例](docs/rsi-flow.md) |
| 优化单题、批量运行或断点恢复 | [实验指南](docs/openrsi.md) · [设备评测](docs/cannbench_local.md) |
| 运行整代实验、评估 Agent | [代际实验](docs/generations.md) · [策略设计](docs/strategy/design.md) · [瓶颈诊断](docs/strategy/bottleneck.md) |
| 查逐轮时延和最佳版本 | [实时看板](dashboard/README.md) · `runs/ascendc/` |
| 查看代码和数据流 | [系统架构](docs/architecture.md) · [图解](docs/visuals/rsi-overview.html) · [角色分工](docs/visuals/openrsi-codex-roles.html) |
| 维护 Agent | [技能](skills/README.md) · [领域知识](knowledge/README.md) · [经验](memory/README.md) · [提示词](prompts/) |
| 配置 Agent 执行环境 | [统一执行环境](docs/generations.md#统一执行环境) · `./cannbench.sh agent-check --profile cannbot-claude` |
| 使用本地 Qwen | [部署与权限](deploy/README.md) · [切换后端](docs/generations.md#本地-qwen-执行) · `./cannbench.sh agent-check --profile cannbot-qwen38` |
| 打包或提交线上评测 | [提交指南](docs/submission.md) · `./submit.sh` |

## 目录

```text
ascendc-optim/
├── src/open_science/   控制器、Agent、设备验证与报告
├── skills/             规划、实施、精度和时延技能
├── knowledge/          领域知识与优化机制
├── memory/             实验经验与争议记录
├── prompts/            阶段提示词
├── repositories/       上游来源、版本锁与题库恢复
├── ports/910b2c/       兼容源码与 V0 五例基线
├── dashboard/          时延看板
├── deploy/             可选模型服务的启动入口与适配代码
├── docs/               操作指南、策略、图解与历史协议
└── tests/              按模块组织的离线测试与回放数据
```

根目录的 `cannbench.sh` 通过 `run.py` 运行 OpenRSI，`submit.sh` 独立管理线上提交。本机统一使用项目的 `.venv`。运行 `./deploy/qwen38.sh setup` 可一次安装主控、测试和 Qwen 依赖。开发前请阅读 [AGENTS.md](AGENTS.md)。完整的模块映射见[源码目录](docs/architecture.md#源码目录)。

### 本地数据与环境

| 路径 | 用途 |
|---|---|
| `kernel/`、`repositories/` 下的上游仓库 | 只读题库、Golden 和固定版本源码 |
| `kernel_workspace/` | 设备工作副本、验证锁与测量记录 |
| `runs/ascendc/`、`runs/plans/` | 实验状态、补丁、报告与计划 |
| `runs/submissions/`、`runs/archives/` | 提交队列、回执与历史归档 |
| `.venv/`、`.cache/` | 共用的 Python 环境与开发工具缓存 |
| `../services/qwen38/` | 模型服务缓存、日志及进程状态 |

## 优化决策

| 阶段 | 控制器执行的操作 |
|---|---|
| [基线](src/open_science/ascendc/live.py) | 绑定上游提交号、源码、设备、环境、用例和计时协议，复核已采集的五例记录 |
| [Idea](src/open_science/cannbot/idea.py) | 读取完整源码、硬件及全部公开形状，冻结优化策略与静态工作量证明 |
| [Exec](src/open_science/cannbot/execute.py) | 在独立子版本实施策略，只改已有 `op_kernel/` 源文件，生成相对基线的补丁 |
| [设备验证](src/open_science/ascendc/npu/worker.py) | 每张卡使用独立验证锁，先验精度，再测时延，保存五次原始采样及操作回执 |
| [复核](src/open_science/ascendc/evaluator.py) | 复算每次调用的全部 Kernel 总时延和中位数，验证精度标记、指纹及设备回执 |
| [Evolve](src/open_science/operator_rsi/evolve.py) | 综合提速且各例退化不超过 5% 才更新最佳版本，每轮都从当前最佳版本继续 |

`cannbot` 单题和 `generations` 每题默认规划 5 轮，普通 `run` 和 `batch` 默认规划 10 轮。无策略、持平或变慢也计一轮，保留当前最佳版本。每轮最多修复编译错误 3 次，故障或预算耗尽可提前结束。代码契约见 [AGENTS.md](AGENTS.md)。主控的 `summary.json`、`best.json` 和 `best.patch` 分别记录决策、可复核补丁与源码差异。五例结果仅用于本地选版。完整一代结束后可用 [verify-all](docs/generations.md#最终复核) 复用五例并补测其余 15 例。

## 知识迭代

用 `./cannbench.sh learn runs` 预览已验证的经验，追加 `--publish` 发布给后续实验。冲突提示自动停用，支持独立复测与版本回滚。参阅[知识与实验记忆](docs/knowledge.md)。
