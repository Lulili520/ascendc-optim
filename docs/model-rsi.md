# Model RSI · 策略 Agent 的监督微调

整代结束后，Agent RSI 与 Model RSI 共用编译成功率、精度成功率、优化成功率和 Token 效率。Token 效率按每百万 Token 采纳的版本数计算。看板可展开查看统计口径。

第一阶段只优化 Qwen3.8-27B 的 AscendC 规划能力。Codex Harness 负责调用和隔离，实施、编译修复、复核与归纳继续沿用默认模型。`generations` 每完成两代 Agent RSI，自动用这两代记录执行一次 `model-cycle --execute --train`。通过审核且满足训练门槛后使用本地 GPU。候选不会自动上线。下文的独立命令仍可用于离线准备和单独训练。

## 数据从哪里来

```text
完整真机代次 → 核验父源码和回执 → 诊断重复问题 → 筛选教学案例
           → 定向补充知识 → Codex 教师纠错 → 独立审核 → 冻结 SFT 数据
           → 分词预检 → LoRA 训练 → 候选适配器 → 显式接入下一次规划
```

从项目根目录运行。已有数据集可以直接跳到预检。输出目录必须是新目录。多个完整代次用空格分隔，可以在后续版本中联合重建新旧样本。

```bash
./cannbench.sh model-data runs/ascendc/kernel-rsi-v4/generation_000 \
  --output runs/model-rsi/datasets/v4-sft-01
```

- 每代须通过 60 题、每题 5 轮的归档核验。独立构建也支持历史每题 10 轮的完整代次。短批次、模拟数据、盲测集和独立打分结果不能作为输入。仅读取本地 `runs/evaluations/*/manifest.json` 的分区信息，排除登记为验证或测试的整个算子族。离线评估目录中名为 `train` 的数据不会导入。
- `manifest.json` 保存来源、规划模型、知识指纹、排除项和重复问题。只有 Qwen 规划、至少两个算子出现同类问题且阶段输入含成本与机制资料时，才标记 `model_review`，送入教师复核队列。记录不足时先查检索，其他模型的记录标为 `teacher_history`。这些信号无法单独证明模型存在缺陷。
- 同一方案的编译修复合并到原规划。排除配置故障、未确认复测、计时不全、显式续接分支及非 V3 案例。优先保留不同机制，默认每题最多 6 个案例，按父源码和改动去重。单个案例可生成多个任务。
- 训练输入包含父版源码、算子规格、硬件约束和父版实测。成功案例的答案来自提交实施前的规划内容，教师纠错单独标记。当前子版本的计时仅用于筛选。训练不包含性能预测题、逐例预测字段、偏好对、奖励信号或评估答案。
- 数据集包含完整源码，应保留在本地 `runs/`。训练前核对数据摘要、保留族和本地知识指纹。领域知识变化后重新构建数据集。

| SFT 任务 | 监督目标 |
|---|---|
| 源码理解 | 算子语义、数据流和源码证据 |
| 瓶颈分析 | 结构成本、瓶颈假设和限制条件 |
| 策略生成 | 已接受方案的 V3 design 和 planning 内容 |
| 失败反思 | 相同父版及测量身份下，上次无收益后改用其他机制的成功方案与代价 |
| 领域知识 | 优化机制、适用方向、风险和硬件约束 |
| 教师纠错 | 引用源码或领域资料，给出静态修订建议与验证步骤，标记为未经真机验证 |

`sft.jsonl` 每行由 `id`、`task`、`messages` 和 `meta` 组成。只有 `messages` 参与分词。训练只对 assistant 答案和结束标记计算损失。真实运行时仍需遵守完整 V3 协议。

## 一次 Model RSI 流程

从一个或多个已完成代次构建独立工作目录。以下命令默认只生成本地数据和预览队列，重复运行复用同一目录。变更代次集合、每题样本上限或知识版本时使用新目录。

```bash
GEN=runs/ascendc/kernel-rsi-v4/generation_000
WORK=runs/model-rsi/cycles/v4-01
./cannbench.sh model-cycle "$GEN" --work "$WORK" --dry-run
```

1. **诊断**。在 `raw/manifest.json` 中按 API、数据流、容量推导、瓶颈、策略、可行性、反思和协议八类汇总。只对至少两个不同算子出现的同类信号排队。资料未提供时先查检索。无法把历史 Codex 的失败当成 Qwen 的能力缺口。
2. **纠错**。在 `raw/teaching.json` 中为每个符合条件的 Qwen 问题保留父源码、规格、架构与相关本地知识。教师从这些证据定位问题。找不到原文引用或无法确定错误时丢弃建议。教师不能将新改法标记为真机成功。当前不会自动联网或将新资料写入官方知识文件。
3. **审核**。每条样本由新的无工具 Codex 会话核对证据、正确性、可迁移性和数据泄漏。教师和审核员使用同一配置的模型，彼此不共享会话。拒绝原因见 `approved/audit.json`。审核过程中每条回执保存在 `approved.review/`，整批结束后才发布通过审核的数据。
4. **训练调度**。进度在 `progress.json`。整批审核后按分词长度、退役清单、父版本已见编号筛选。默认至少 32 条有效新增样本，并包含新的完整策略，才在指定 `--execute --train --output` 时训练。未达门槛记录 `waiting_for_data`。不会启动后台定时任务或自动部署。

以下命令会把待审样本及相关源码发给当前配置的 Codex 后端，消耗模型调用额度。每个普通样本一次审核，每个纠错任务最多另加一次教师调用。限制按队列条目计。再次执行继续处理剩余条目。

```bash
./cannbench.sh model-cycle "$GEN" --work "$WORK" --execute --limit 10
```

有单独的 `model-data` 产物时，也可以用 `./cannbench.sh model-review "$DATA" --output "$APPROVED"` 预览，显式追加 `--execute` 进行审核。原始数据仍可直接分词预检，实际训练读取审核通过的目录。

## 预检和训练

使用项目 `.venv`。新环境可运行 `.venv/bin/python -m pip install -e '.[qwen,training]'`。默认模型目录是 `/root/autodl-tmp/models/Qwen3.8-27B`。预检只加载本地分词器，检查模型配置和权重索引，不加载大模型，不做模型能力评估。

```bash
DATA=runs/model-rsi/datasets/v4-sft-01
./cannbench.sh model-sft "$DATA" --dry-run
```

V4 首代教学集覆盖 32 个算子，包含策略生成、源码理解、瓶颈分析各 113 条，失败反思 26 条，领域知识 16 条。最长样本 45954 token。可用 `--max-length 49152 --dry-run` 检查全量长度。

默认上限 32768 token。超长样本整条跳过。调整 `--max-length` 只改变分词预算，推理服务的 128K 上下文不保证训练显存足够。训练前确认指定 GPU 有足够空间容纳 BF16 基座、激活和梯度。

以下命令会实际启动单卡训练。只在有空闲 GPU 时执行。

```bash
APPROVED=runs/model-rsi/cycles/v4-01/approved
CUDA_VISIBLE_DEVICES=0 ./cannbench.sh model-sft "$APPROVED" --train \
  --output runs/model-rsi/checkpoints/planner-v1
```

第一版默认训练 1 个 epoch，LoRA rank 16，alpha 32，学习率 5e-5，梯度累积 8 个样本。只更新语言模型注意力的 q_proj 与 v_proj。训练结束后发布候选目录，含适配器权重、配置与 `model-state.json`，记录基座文件哈希、父版本、数据集、知识版本、参数、样本编号和训练摘要。

增量训练先用新旧代次重建数据集，再传 `--parent runs/model-rsi/checkpoints/planner-v1`，并选择新的输出目录。继承适配器，重新初始化优化器。按任务、算子族和机制分层抽取仍有效的旧样本，每 4 条能放进上下文的新增样本最多回放 1 条。没有新的完整策略样本时停止。候选不会自动晋级。

### 样本退役和断点恢复

- 如需停用错误样本，在 `runs/model-rsi/retired.json` 中用完整样本 ID 作键，停用原因作值。每次预检和训练都会排除这些编号。已经进入父权重的记录在 `retirement.already_in_parent` 中计数。停用只影响后续样本选择，不能撤销已训练的权重变化。
- 单独的 `model-sft` 默认至少 1 条新增完整策略，可用 `--min-new` 设置新增样本总数门槛。首次训练和增量训练均需显式 `--train`。
- 默认每 10 次优化器更新保存一次断点，可用 `--save-every` 调整。中断后在原训练命令上追加 `--resume`。控制器核对基座、数据、分词结果、训练设置和依赖版本，恢复 LoRA、优化器、随机状态及训练步。断点目录为输出目录同级的 `<名称>.checkpoints/`。没有完成过一次保存时需重新开始。`--parent` 用于新一代增量训练，`--resume` 用于同一次训练的中断恢复。

## 仅为规划启用候选

在新服务启动前设置候选路径，部署时校验基座和适配器内容。已有服务不会热切换。以下示例要求 8000 端口空闲。

```bash
export OPENRSI_PLANNER_ADAPTER="$PWD/runs/model-rsi/checkpoints/planner-v1"
GPU=1 ./deploy/qwen38.sh start
./deploy/qwen38.sh wait
./cannbench.sh agent-check --profile qwen38-planning
./cannbench.sh generations --profile qwen38-planning --dry-run
```

控制器把候选标识写进冻结运行配置，仅在 `qwen38-planning` 的规划请求中选择对应 LoRA。实施、修复、复核和归纳不受影响。新代次使用独立实验目录。取消 `OPENRSI_PLANNER_ADAPTER` 可在新实验中恢复基座；切换到旧候选时应确保对应适配器已在服务端加载。恢复已有实验须使用原始配置。
