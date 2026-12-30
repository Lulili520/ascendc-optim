# 用 CANNBot 初始化 OpenRSI

本分支的 `generations` 默认使用 `cannbot-claude`。初代从 CANNBot 的分析与实施方法开始，结合项目的 V3 策略协议和 Direct Launch 约束。后续代继承已冻结的 Agent 输入，保留上一代学到的经验。工作流、模型配置和四层输入均可核验。

[源码目录与调用关系](architecture.md) · [三层调度入口](../src/open_science/openrsi.py)

## 运行边界

| 层级 | 职责 |
|---|---|
| OpenRSI 控制器 | 核验 V0、分配设备、创建子版本、执行编译与五例评测、采纳及恢复 |
| CANNBot 单次尝试 | 按依赖顺序生成任务提示，记录基线、策略、实施结果和逐例变化 |
| Claude Code + GLM-5.4 | 规划、实施、编译修复、批评与经验归纳 |
| Agent RSI | 每代 60 题 × 5 轮后汇总经验，候选在下一代正常运行中接受评估 |
| Model RSI | 每两代使用 600 轮记录，沿用独立 Codex 教师与审核流程，满足数据条件后训练 Qwen LoRA。训练结果不会自动替换 GLM |

工作流由初代快照的 `knowledge/cannbot.json` 标识。切换 Claude Code 或 Codex 不改变新代际实验使用的任务图。

每次尝试按以下顺序执行，图本身不重试、不另开优化循环。

1. **baseline** 复用外层已核验的 V0 和当前最佳版本，核对源码指纹、用例顺序和物理卡，基线采集不计轮。
2. **analysis** 读取源码、形状、硬件、逐例时延和历史证据。Claude Code 只返回 V3 提案与资源证明，OpenRSI 静态检查后冻结方案。空策略或无效策略直接记录结果。
3. **implementation** 仅允许修改子版本已有的 `op_kernel` 源文件和实施记录。由 OpenRSI 先验精度再计时。编译修复复用父版和原假设，每次修复单独存档，最多三次，不另计规划轮数。
4. **integration** 分别对比父版与 V0，保存复测值和外层决定。工作流的 `pass` 仅表示该阶段回执已处理。是否采纳以 `integration.json` 的 `accepted` 为准。未计时的尝试没有性能数据。

五例时延几何平均值须低于父版，单例对父版及 V0 的退化均不得超过 5%。降幅在 0 到 1% 之间（含 1%，不含 0）须复测通过。详见[验收协议](../AGENTS.md)。

## 启动

先按[实验指南](openrsi.md)恢复题库和已验证基线。主控机需要原生 Claude Code、低权限账户和 Landlock。首次安装由管理员运行 `./deploy/setup_claude.sh`，可用 `CLAUDE_BIN` 指定原生可执行文件。主控机从 `/root/autodl-tmp/.config/openrsi/glm.key` 读取国内智谱 Coding Plan 密钥，文件权限设为 600。工作进程使用临时令牌，模型请求中的源码、提示词和诊断资料会发往智谱。

以下检查不调用模型推理和设备评测。

```bash
./cannbench.sh agent-check --profile cannbot-claude
./cannbench.sh cannbot Exp --rounds 1 --dry-run
./cannbench.sh generations --dry-run
```

真机运行前设置 SSH 别名 `ASCEND_HOST`，并确认 `ASCEND_REMOTE_ROOT` 指向匹配的设备部署目录。单题和代际实验分别使用独立输出目录。

```bash
./cannbench.sh cannbot Exp --rounds 1 --host "${ASCEND_HOST:?}" --output runs/cannbot-exp
./cannbench.sh generations --cycles 2 --host "${ASCEND_HOST:?}" --output runs/cannbot-rsi
```

单题命令只运行算子循环。代际实验还需要准备[模型审核与训练环境](model-rsi.md)。相同参数和目录用于恢复。普通 `run` 和 `batch` 沿用原执行方式。

在算子目录的 `attempts/<编号>/cannbot/` 下查看 `.workflow/status.json`、各阶段的 `*.prompt.json` 和四份回执。外层的 `reflection.json`、设备回执及最佳补丁继续归 OpenRSI 管理。

## 上游来源

基于 [CANNBot](https://gitcode.com/cann/cannbot) 提交 `c933a8d962380dfe48e09fdcb2e1c1e276a056f7`。保留[上游许可证](../src/open_science/cannbot/upstream/LICENSE)。本分支抽取算子优化所需的组件，未安装完整插件、OpModel 或独立知识库服务。

- `upstream/*.py` 中的七个工作流脚本来自 `harness/workflow-orchestrator/scripts/`。
- `analysis.md`、`implementation.md`、`contract.md` 来自 `plugins-official/ops-perf-optimize/skills/` 下的分析、实施与工作流契约。仅将适用段落写入初代技能。
- `effects.py` 从同插件的 `summarize_performance_effects.py` 提取逐例分类函数与常量。
- [operator.yaml](../src/open_science/cannbot/operator.yaml) 和 [workflow.py](../src/open_science/cannbot/workflow.py) 定义适配本项目的任务图与 OpenRSI 交接逻辑。

## Claude Code 对话轨迹

每次调用按事件追加 JSONL，重试使用新的 `call_id`，同一次调用按 `seq` 排序。实验目录受主控权限保护，轨迹与实验一同保留。

- 算子阶段写入 `generation_NNN/operators/<算子>/attempts/<编号>/trajectory/`。文件包括 `planning.jsonl`、`implementation.jsonl`、`compile_fix.jsonl` 和 `critic.jsonl`，仅在实际调用时产生。
- 代末归纳与修订写入 `generation_NNN/trajectory/evolution.jsonl`。单题实验从 `operators/` 开始查找。
- 记录发给 CLI 的提示、公开回复、工具调用和返回、时间、用量与退出状态。已导出源码的差异记为 `source_diff`。若进程中断，已写入事件仍可读取。没有 `exit` 的调用可能仍在运行或意外中断。
- 不保存模型内部思考，不启用 Claude Code 原生会话恢复。敏感字段和认证令牌经过过滤，记录仍可能含源码、路径和诊断信息，分享前请复核。

## Qwen 独立双卡实验

在独立工作树中设置 `ASCEND_HOST` 为已配置的 SSH 别名，按需设置 `ASCEND_SSH_CONFIG`。本地 Qwen 服务须在 `127.0.0.1:8000` 提供 Messages 接口。首次使用前确认逻辑卡 2、3 对应物理卡 4、5 且未分配给其他作业，部署到专用目录。

```bash
./cannbench.sh deploy --host "$ASCEND_HOST" --remote-root /data/lu/ascendc-optim/device-qwen38-23-v1
./deploy/qwen_rsi.sh
```

中断后只需重跑第二条命令。每卡串行处理 30 题，按原 V0 的源码和用例顺序复核已有回执，补采缺失项。回执保存在 `runs/ascendc/qwen-v0-23/results/<算子>/<用例>.json`。全部 300 例通过后，控制器按摘要加载新基线，在 `runs/ascendc/qwen-rsi-23` 启动两代实验。不得把不同卡池的时延直接比较。

`cannbot-qwen38` 保留 Claude Code，以本地 Qwen 执行规划、实施、编译修复、批评与经验归纳。Model RSI 仍使用独立教师和审核流程。
