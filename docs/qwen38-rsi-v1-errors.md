# Qwen3.8 算子优化首代复盘

**2026-12-30 15:27:17（北京时间）**　·　`qwen-rsi-v1 / generation_000`　·　60 个算子，每题计划 5 轮

**首要问题是实施超时。** 17 轮进入代码实施，15 轮超时，2 轮仍在执行。此时只有 V0 基线回执，尚无 Qwen 候选版本进入真机评测，无法计算候选版本的精度通过率或提速幅度。

**优先处理两种重复调用。** 15 次超时全部以重复查询结束，其中 12 次重复同一条命令，3 次在两条命令之间交替。只检查相邻命令是否相同，会漏掉后 3 次。规划阶段还需处理输出缺失、修改范围越界和工作量推导错误。

[进度与口径](#snapshot) · [超时轨迹](#timeouts) · [规划错误](#planning) · [双模型案例](#paired) · [修复与验收](#actions) · [四份完整策略](#raw)

<a id="snapshot"></a>

## 1. 运行到哪一步

[调度记录](../runs/ascendc/qwen-rsi-v1/generation_000/operators/progress.json)显示，60 个算子中有 14 个完成五轮、15 个受阻、4 个运行中、27 个排队。完成五轮的 14 个算子均沿用 V0。其中 11 个连续五轮为空策略，Gather 和 GroupedMatmul 连续五轮校验失败，MoeReRouting 四轮为空、一轮校验失败。

### 101 个已启动轮次的去向

按算子和 `attempts/<编号>` 目录计数，每轮在下表只出现一次。一次规划中多次调用模型仍计为一轮。

| 快照时所处阶段 | 轮数 | 记录依据 |
|---|---:|---|
| 返回空策略 | 61 | 反思结果为 `no_strategy` |
| 规划校验失败 | 21 | 反思结果为 `planning_invalid` |
| 实施超时 | 15 | 有实施轨迹，控制器记录 1,800 秒超时 |
| 正在实施 | 2 | 有实施轨迹，尚无最终结果 |
| 正在规划 | 2 | 有规划轨迹，尚无规划结果 |
| **合计** | **101** | **82 条轮次反思、17 条实施轨迹、2 轮仍在规划** |

截至快照，99 轮已结束规划，其中 **17 轮进入实施（17.2%）**。只看 82 条反思会漏掉所有实施超时。空策略是协议允许的结果，应抽查排除依据，不能把 61 轮空策略全部计为生成错误。

<a id="timeouts"></a>

## 2. 实施为什么没有交付候选版本

### 2.1 两种可复现的重复模式

下表仅统计 15 次超时任务。按时间提取每条轨迹中的 Bash 命令，比较完整命令文本。末尾长度包含首次调用。A、B 表示同一条轨迹中两条不同的命令。

| 末尾模式 | 任务数 | 典型轨迹 | 观察到的行为 |
|---|---:|---|---|
| A → A → A | 12 | [SwiGlu](../runs/ascendc/qwen-rsi-v1/generation_000/operators/SwiGlu/attempts/0/trajectory/implementation.jsonl) | 共 143 次 Bash 调用，最后 117 次都在 SDK 中检索 `PrimT` |
| A → B → A → B | 3 | [Softmax](../runs/ascendc/qwen-rsi-v1/generation_000/operators/Softmax/attempts/2/trajectory/implementation.jsonl) | 共 84 次 Bash 调用，最后 48 次交替读取同一源码的两段，共 24 组 |

<details>
<summary>查看 15 个超时算子的完整统计</summary>

| 算子与实施轨迹 | Bash 调用 | 末尾模式 | 末尾调用数 |
|---|---:|---|---:|
| [SwiGlu](../runs/ascendc/qwen-rsi-v1/generation_000/operators/SwiGlu/attempts/0/trajectory/implementation.jsonl) | 143 | 同一命令 | 117 |
| [AggregateHidden](../runs/ascendc/qwen-rsi-v1/generation_000/operators/AggregateHidden/attempts/0/trajectory/implementation.jsonl) | 129 | 同一命令 | 93 |
| [AddRmsNormDynamicQuant](../runs/ascendc/qwen-rsi-v1/generation_000/operators/AddRmsNormDynamicQuant/attempts/1/trajectory/implementation.jsonl) | 101 | 同一命令 | 87 |
| [AggregateHiddenGrad](../runs/ascendc/qwen-rsi-v1/generation_000/operators/AggregateHiddenGrad/attempts/1/trajectory/implementation.jsonl) | 89 | 同一命令 | 77 |
| [RmsNorm](../runs/ascendc/qwen-rsi-v1/generation_000/operators/RmsNorm/attempts/1/trajectory/implementation.jsonl) | 100 | 同一命令 | 68 |
| [CrossEntropyLoss](../runs/ascendc/qwen-rsi-v1/generation_000/operators/CrossEntropyLoss/attempts/2/trajectory/implementation.jsonl) | 93 | 同一命令 | 63 |
| [DepthwiseConv2D](../runs/ascendc/qwen-rsi-v1/generation_000/operators/DepthwiseConv2D/attempts/0/trajectory/implementation.jsonl) | 87 | 同一命令 | 62 |
| [ArgMax](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ArgMax/attempts/1/trajectory/implementation.jsonl) | 74 | 同一命令 | 54 |
| [ScatterBlockUpdate](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ScatterBlockUpdate/attempts/1/trajectory/implementation.jsonl) | 49 | 同一命令 | 31 |
| [Unique](../runs/ascendc/qwen-rsi-v1/generation_000/operators/Unique/attempts/0/trajectory/implementation.jsonl) | 43 | 同一命令 | 21 |
| [MhcPostGrad](../runs/ascendc/qwen-rsi-v1/generation_000/operators/MhcPostGrad/attempts/0/trajectory/implementation.jsonl) | 68 | 同一命令 | 18 |
| [Gcd](../runs/ascendc/qwen-rsi-v1/generation_000/operators/Gcd/attempts/0/trajectory/implementation.jsonl) | 87 | 同一命令 | 10 |
| [Softmax](../runs/ascendc/qwen-rsi-v1/generation_000/operators/Softmax/attempts/2/trajectory/implementation.jsonl) | 84 | 两条交替 | 48 |
| [ImageResizeNormalize](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl) | 69 | 两条交替 | 43 |
| [CategoricalEmbeddingBag](../runs/ascendc/qwen-rsi-v1/generation_000/operators/CategoricalEmbeddingBag/attempts/0/trajectory/implementation.jsonl) | 112 | 两条交替 | 35 |

</details>

### 2.2 证据能说明什么

控制器记录的直接终止原因均为 Claude Code 调用超时。轨迹表明 Agent 多次回到相同查询，现有执行预算让每个任务持续到 30 分钟。15 次累计占用约 **7.5 个任务小时**，并发执行时不能将其视为整批经过的时间。

部分输出包含 `/etc/bash.bashrc: Permission denied`，同一输出中仍能看到后续命令的文本。SwiGlu 的查询还将检索错误重定向，并在末尾执行 `echo done`。仅凭 `done` 无法判断检索是否成功。应分别检查检索命令的退出码、标准错误和匹配条数。现有记录不足以认定权限提示导致了循环。

<a id="planning"></a>

## 3. 规划阶段的 21 次校验失败

按每轮最终的 `reflection.json → diagnostic` 归类。同一轮多次重试只计一次。

| 错误类型 | 轮数 | 具体表现 |
|---|---:|---|
| 预期收益与工作量矛盾 | 5 | ScatterBlockUpdate、NMS、AttentionResidual 的标量迭代次数，以及 GroupedMatmul 的 GM 字节数和 Cube 操作数与预测方向不一致 |
| 缺少 `planning.json` | 4 | Gather 3 次，Softmax 1 次 |
| 文本字段不合规 | 4 | Softmax、GroupedMatmul、AddRmsNormDynamicQuant、MoeReRouting 未满足非空、单行、最多 600 字符的约束 |
| 修改目标越界 | 2 | [Gather](../runs/ascendc/qwen-rsi-v1/generation_000/operators/Gather/attempts/0/reflection.json) 两次选择只读的 `op_host/gather_plugin.cpp::build_plan` |
| Cube 复用核算不完整 | 2 | GroupedMatmul 缺少 A/B/C 有效字节及 A/B 重载次数 |
| 策略依据不符合协议 | 2 | AggregateHiddenGrad 使用不确定措辞，NMS 的依据触发了性能报告、候选或试参依赖检查 |
| 实验字段不符合要求 | 1 | RmsNorm 的预测字段与协议不匹配 |
| 修改前后内容相同 | 1 | ArgMax 的编辑未产生变化 |

### 通过结构校验仍可能算错参数

[ArgMax 第 2 轮方案](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ArgMax/attempts/1/proposal.json)希望把批量行数 `rb` 从 8 提到 16。它按每行 8,192 个 INT32 估算搬运量，忽略了[源码的列分块上限](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ArgMax/attempts/1/ArgMax_0/op_kernel/arg_max_kernel.cpp#L795)。用例 4 的实际计算如下。

| 参数 | 按源码重算 |
|---|---|
| 每行分块宽度 | `min(8192, 1024) = 1024` 个元素 |
| 每行分块字节 | `1024 × 4 = 4096` 字节 |
| 批量上限 | `32768 / 4096 = 8` 行 |
| 输入缓冲占用 | 8 行时单缓冲 32 KiB、双缓冲 64 KiB。若改为 16 行则分别为 64 KiB、128 KiB |

**只把行数上限从 8 改为 16，实际批量仍是 8 行。** 要验证减少 DMA 发射次数的假设，需先说明如何改变 32 KiB 预算，再把输入双缓冲与其他同时存活的缓冲区一起核算。

<a id="paired"></a>

## 4. 同一份源码，GLM 和 Qwen 如何选择策略

两例均取首代第 1 轮。逐题比对后，双方父版源码指纹与五例基线一致，均使用 CANNBot、Claude Code 和 910B2C。两个案例分别展示 GLM 的一次采纳和一次拒绝，均有 Qwen 的非空方案可对照。

| 比较项 | GLM-5.4 | Qwen3.8-27B |
|---|---|---|
| 实验 | [cannbot-rsi-v3](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/manifest.json) | [qwen-rsi-v1](../runs/ascendc/qwen-rsi-v1/manifest.json) |
| 推理配置 | 智谱 Messages 接口，`effort=medium` | 本地 vLLM，温度 0.1，输出上限 8,192 tokens，关闭思考模式 |
| 可比较内容 | 规划、实施和首轮实测 | 规划及超时前的实施轨迹 |

**预测针对各自方案，实测只属于 GLM。** 两例不能用于计算模型间的性能差距。下表时延单位均为 μs，每例取五次调用总时延的中位数，五例按几何平均汇总。变化率相对 V0 计算，负值表示提速。

### 4.1 ImageResizeNormalize · 只改并行分工能获得多少收益

**GLM 首轮采纳。** 五例几何平均时延由 11,628.08 μs 降至 343.41 μs，加速 **33.86 倍**。Qwen 实施超时，无候选时延。

| 决策 | GLM | Qwen |
|---|---|---|
| 瓶颈判断 | 单核串行处理输出行和输入校验 | 单核串行，且逐元素访问全局内存 |
| 首轮改动 | 按核分配互斥的输出行和校验区间，保留原标量计算与舍入 | 既分配输出行，又引入 DMA、片上缓存和向量插值 |
| 需要验证 | 行覆盖、核间写入互斥，以及小输入的负载尾差 | 在左列基础上，还需验证双缓冲容量、源行复用、尾列对齐和各类型启动入口 |

**差异集中在任务划分和容量核算。** 用例 6 有 256 行，GLM 按每核最多 6 行安排 43 个核。用例 14 的输出为 `[1, 8, 256, 320]`，共有 `1 × 8 × 256 = 2,048` 行，按 48 核均分每核最多 43 行。Qwen 将其写成 20,480 行、每核 427 行，并将多行累计写出量计入约 280 KB 的峰值估算。按它自己列出的单行输出缓冲，BF16 每行只需 `320 × 2 = 640` 字节。总峰值仍要加上源行、队列和其他活跃缓冲区。

Qwen 编辑清单只列出 float 启动入口和公共计算函数。源码中 half、bfloat16 仍有独立的单核启动入口，分别涉及用例 6 和用例 9、14。仅修改清单中的入口无法保证这三例按计划启用多核。

| 用例 | 输入类型 | V0 | GLM 预测 | Qwen 预测 | GLM 实测 | 时延变化 |
|---|---|---:|---|---|---:|---:|
| 6 | FP16 | 6,375.77 | 提速 | 提速 | 151.91 | -97.62% |
| 9 | BF16 | 3,113.12 | 提速 | 持平 | 97.32 | -96.87% |
| 11 | FP32 | 14,400.40 | 提速 | 提速 | 321.35 | -97.77% |
| 14 | BF16 | 128,605.62 | 提速 | 提速 | 2,700.37 | -97.90% |
| 17 | FP32 | 5,783.31 | 提速 | 提速 | 372.27 | -93.56% |

[GLM 完整策略](#glm0) · [Qwen 完整策略](#qwen0) · [源码](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/ImageResizeNormalize_0/op_kernel/image_resize_normalize_kernel.cpp) · [五例基线](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/baseline-panel.json) · [GLM 首轮评测](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/reflection.json)

### 4.2 SwiGlu · 平均时延下降为何仍被拒绝

**GLM 首轮拒绝。** 五例几何平均时延由 18.30 μs 降至 18.13 μs，按未舍入数据计算下降 **0.90%**。用例 1 和 13 分别变慢 **5.72%** 和 **10.00%**，均超过单例 5% 上限。Qwen 实施超时，无候选时延。

| 决策 | GLM | Qwen |
|---|---|---|
| 瓶颈判断 | 每个 tile 的搬运发射和队列同步开销 | 两次输入升精度和一次输出降精度的开销 |
| 首轮改动 | Mode A 合并两段输入搬运，Mode B 复用队列槽，保留 FP32 中间计算 | 在 FP16、BF16 中直接完成六步运算，删除三个 FP32 临时缓冲 |
| 证据缺口 | 静态指令减少能否缩短关键路径 | 低精度计算是否满足误差要求，向量指令实际重复次数是否减少 |

**GLM 的静态估算没有稳定转化为时延收益。** 它估算主例的搬运发射次数从 909 降至 764，同步事件从 1,818 降至 1,144。预测提速的四例中，只有用例 2 实际提速。用例 13 的绝对增幅仅 0.30 μs，但仍触发既定退化限制。

**Qwen 的推导混用了数据类型和计数单位。** 用例 1 是 FP16，用例 6 是 BF16，策略却将两者都称为 FP16。它还把单个 tile 的操作数从 9 减到 6，直接记入 `vector_repeat_blocks`。应分别核对两种类型的指令支持、指数范围和舍入误差，再按有效元素、每次指令覆盖量及全部 tile 数重算完整调用的向量工作量。

| 用例 | 输入类型 | V0 | GLM 预测 | Qwen 预测 | GLM 实测 | 时延变化 |
|---|---|---:|---|---|---:|---:|
| 1 | FP16 | 5.94 | 提速 | 提速 | 6.28 | **+5.72%** |
| 2 | FP32 | 31.00 | 提速 | 持平 | 24.98 | -19.42% |
| 5 | FP32 | 608.88 | 提速 | 持平 | 613.06 | +0.69% |
| 6 | BF16 | 6.10 | 提速 | 提速 | 6.18 | +1.31% |
| 13 | FP32 | 3.00 | 持平 | 持平 | 3.30 | **+10.00%** |

[GLM 完整策略](#glm1) · [Qwen 完整策略](#qwen1) · [源码](../runs/ascendc/qwen-rsi-v1/generation_000/operators/SwiGlu/attempts/0/SwiGlu_0/op_kernel/swi_glu_kernel.cpp) · [五例基线](../runs/ascendc/qwen-rsi-v1/generation_000/operators/SwiGlu/baseline-panel.json) · [GLM 首轮评测](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/SwiGlu/attempts/0/reflection.json)

<a id="actions"></a>

## 5. 修复顺序与验收

| 优先级 | 建议改动 | 如何验收 |
|---|---|---|
| 1 · 阻止重复查询 | 同时检查连续重复和两条命令交替。结合文件版本、返回内容和编辑记录判断是否有新信息。无进展时先提醒换查询，再提前退出并记录原因 | 用 SwiGlu、Softmax 的既有轨迹回放，两种模式都应识别。文件发生修改后再次检查同一路径应允许执行 |
| 2 · 明确检索结果 | 将命令退出码、匹配条数和启动脚本提示分开返回，避免用固定的结束标记表示检索成功 | 分别验证有匹配、无匹配、路径不存在和权限不足，Agent 能区分四种结果 |
| 3 · 让校验反馈进入下一轮 | 给出只读文件、缺失字段和自相矛盾的具体数值，保留上轮失败原因 | 用 Gather 和 GroupedMatmul 复查。后续计划须只修改允许的 Kernel 文件，并补齐规划与复用核算 |
| 4 · 在实施前复算参数 | 按真实 shape、dtype 和源码中的边界公式核验启动入口、任务量、缓冲峰值和完整调用的工作量 | ArgMax 用例 4 得到 8 行，ImageResizeNormalize 用例 14 得到 2,048 行，SwiGlu 用例 6 识别为 BF16 |

**下一次真机验证的首要目标**是让一个候选版本完成源码修改、编译和五例精度验证，再取得五例时延。分别记录规划失败、实施超时、编译失败、精度失败和性能未达标，避免将尚未测量的方案计作性能退化。

<a id="raw"></a>

## 附录 · 两个案例的四份完整规划输出

原始运行记录链接依赖本机两个工作目录，运行中记录会继续更新。展开可查看每次规划返回的完整 `proposal` 和 `planning`，包括备选方案、选择理由、源码编辑、工作量、验证假设与反证条件。仅调整 JSON 缩进，保留原始字段、预测和错误。Qwen 输出中的源码指纹由控制器在落盘时补入，下面展示模型原始输出。

<a id="glm0"></a>

<details>
<summary>ImageResizeNormalize · GLM-5.4 · 第 1 轮完整策略</summary>

[原始输出](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/optimization_runs/planning.answer.txt) · [实施轨迹](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl)

```json
{
  "proposal": {
    "version": 3,
    "observations": [
      {
        "case": "14",
        "signal": "父版中位数 128605.62us，采样 cv 0.93%，单 Kernel resizePort 占比 1.0，实测 block_counts 为 1，无逐核流水计数器"
      },
      {
        "case": "6",
        "signal": "父版中位数 6375.77us，波动 1.57%，引擎 AI_VECTOR_CORE，仅 1 个 block，设备探测 AIV 核数为 48"
      },
      {
        "case": "17",
        "signal": "父版中位数 5783.31us，输出行数仅 16，单核串行，说明小输出例同样受并行度限制"
      }
    ],
    "alternatives": [
      {
        "mechanism": "parallelization：把输出行与校验扫描均分到最多 48 个 AIV 核，消除单核串行关键路径",
        "tradeoff": "每核需全量检查 mean/std 并写自身 flag 槽，行数少于核数的用例存在负载尾差"
      },
      {
        "mechanism": "data_transfer+vector_optimization：重写为 UB 驻留加 DMA 行搬运与 Vector 双线性",
        "tradeoff": "需闭合行宽对齐、tail、UB 预算与 Queue 同步，单轮改动大、风险高"
      },
      {
        "mechanism": "computation_elimination：把每输出元素重复的 mean/std GM 标量读提升出内层循环",
        "tradeoff": "仅减少约 2/6 的逐元素 GM 读，单核串行主体不变，收益上限低"
      }
    ],
    "choice": 0,
    "reason": "源码三个 launch 均固定 <<<1>>> 启动且 tiling 恒返回 numBlocks=1，与实测 block_counts=1 一致，47 个 AIV 核空闲；该改动边界清晰、数值逐元素不变且五例均受益，先解除并行度限制，区别于后续的向量化搬运重构",
    "next_check": "若某例时延未按核数明显下降，下一轮用诊断模式核对 grid 是否生效以及标量 GM 访存与指令占比，再评估 UB+DMA+Vector 双线性重构",
    "design": {
      "optimization": {
        "primary": "parallelization",
        "supporting": [
          "tiling"
        ],
        "bottleneck": {
          "category": "imbalance",
          "confidence": "high",
          "evidence": [
            "五个用例实测 block_counts 均为 1，设备可用 AIV 核 48",
            "源码 launch 固定 <<<1, nullptr, stream>>>，tiling 返回 {1, b*c*h, 0}",
            "缺少逐核负载与流水计数器，负载分布由源码行段推导"
          ]
        },
        "resources": [
          "AIV"
        ],
        "mechanism": "输出行总数 R=B*C*oh 按核均分为互斥行段，校验扫描按核均分输入区间，grid 由 1 个 block 提升到最多 48 个 block",
        "expected_effects": [
          {
            "metric": "peak_core_work",
            "direction": "decrease"
          },
          {
            "metric": "task_lifecycles",
            "direction": "increase"
          }
        ],
        "tradeoff": "每核全量检查 mean/std 并写 flag 槽，新增 numBlocks*16 次标量读与 numBlocks 次 32B flag 写"
      },
      "task": "对 [B,C,H,W] 的 x 做双线性缩放到 [B,C,out_h,out_w] 后按通道执行 (z-mean)/std，dtype 为 float32/float16/bfloat16，支持 align_corners 两种采样公式",
      "current": "launch 固定 <<<1>>> 单 block 启动，单个 AIV 标量核遍历全部 B*C*out_h 行，每输出元素 4 次邻点加 2 次 mean/std 的 GM 标量读和 1 次写，另有整输入标量有限性扫描",
      "problem": "全部输出行与 B*C*H*W 校验扫描在单核串行执行，47 个 AIV 核空闲，最重核工作等于全量 totalRows 行加全量校验迭代",
      "solution": "tiling 返回 numBlocks=min(GetCoreNumAiv,R)、rowsPerCore=ceil(R/numBlocks) 并回收空核；三个 launch 以 numBlocks 启动 grid；核内按 GetBlockIdx 领取行段与校验段，flag 写入本核 32B 槽",
      "derivation": "主例 R=256：rowsPerCore=6、回收后 43 核；校验段每核 ceil(458752/43)=10669 元素；GM 总字节与标量迭代总量基本不变，峰值核工作降到 6 行",
      "boundaries": "行段 [bid*rpc, min((bid+1)*rpc, R)) 互斥全覆盖且无空核；校验段按 bid*N/nb 切分覆盖 [0,N)；每核仍全量检查 mean/std，错误优先级不变；extern C 签名与 op_host 不变",
      "evidence": [
        {
          "symbol": "op_kernel/image_resize_normalize_kernel.cpp::launch_image_resize_normalize_half",
          "fact": "三个 launch 均以 <<<1, nullptr, stream>>> 启动并把 totalRows 作为 rows 传入",
          "cost": "blockDim=1，48 个 AIV 核仅使用 1 个"
        },
        {
          "symbol": "op_kernel/image_resize_normalize_kernel.cpp::calc_image_resize_normalize_tiling_params",
          "fact": "恒返回 {1, b*c*h, 0}，numBlocks 为 1",
          "cost": "host 按 numBlocks*8 分配 errFlag，当前仅一个 32B 槽被使用"
        },
        {
          "symbol": "op_kernel/image_resize_normalize_kernel.cpp::resizePort",
          "fact": "先整输入标量校验，再 for r in [0,rows) 逐元素双线性，flag 写 PTR(int, flag)[0]",
          "cost": "最重核承担 totalRows 行输出与 rows/oh*h*w 次校验迭代"
        }
      ],
      "edits": [
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::calc_image_resize_normalize_tiling_params",
          "before": "return {1, b * c * h, 0}",
          "after": "numBlocks=min(GetCoreNumAiv, b*c*h)，rowsPerCore=ceil(b*c*h/numBlocks)，再 numBlocks=ceil(b*c*h/rowsPerCore)，返回 {numBlocks, rowsPerCore, 0}"
        },
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::resizePort",
          "before": "for (L j = 0; j < rows / oh * h * w; j++) 整段校验、for (L r = 0; r < rows; r++) 全部行与 PTR(int, flag)[0] = err",
          "after": "按 GetBlockIdx、rowsPerCore、numBlocks 计算行段与校验段，flag 写入 PTR(int, flag)[bid*8]，核签名增加 rowsPerCore 与 numBlocks 实参"
        },
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::launch_image_resize_normalize_float",
          "before": "以 <<<1, nullptr, stream>>> 启动，rows 实参传 totalRows",
          "after": "以 <<<numBlocks, nullptr, stream>>> 启动并传入 rowsPerCore、totalRows、numBlocks"
        },
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::launch_image_resize_normalize_half",
          "before": "以 <<<1, nullptr, stream>>> 启动，rows 实参传 totalRows",
          "after": "以 <<<numBlocks, nullptr, stream>>> 启动并传入 rowsPerCore、totalRows、numBlocks"
        },
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::launch_image_resize_normalize_bfloat16",
          "before": "以 <<<1, nullptr, stream>>> 启动，rows 实参传 totalRows",
          "after": "以 <<<numBlocks, nullptr, stream>>> 启动并传入 rowsPerCore、totalRows、numBlocks"
        }
      ],
      "invariants": [
        {
          "object": "输出所有权",
          "constraint": "每个输出行由唯一 block 写入，行段互斥且并集覆盖 [0,totalRows)"
        },
        {
          "object": "错误检测语义",
          "constraint": "有限性错误优先于 std<=0，每核写 flag[bid*8]，host 按 numBlocks 读取全部 32B 槽位"
        },
        {
          "object": "数值与 ABI",
          "constraint": "逐元素双线性公式与 writef 舍入点不变，三个 extern C 启动签名与 op_host 调用不变"
        }
      ]
    },
    "experiment": {
      "hypothesis": "把输出行与校验扫描均分到最多 48 个 AIV 核，可按核数降低每例关键路径上的串行标量工作，行数越多的用例收益越大",
      "bottleneck": "单核串行标量循环，源码 <<<1>>> 启动与实测 block_counts=1 直接印证，置信度高",
      "risk": "输出行数少于核数的用例并行度受限于行数，且每核新增 mean/std 全量检查与 flag 写入的固定开销",
      "validation": "五例与父版逐例比较，预期每例时延明显下降：case6 约 43 核、case9 约 32 核、case17 约 16 核、case11 与 case14 接近 48 核",
      "falsifier": "若任一例时延未按核数明显下降，则推翻单核并行度是主要限制的假设，转而核对标量 GM 访存吞吐与指令占比",
      "effects": {
        "6": "faster",
        "9": "faster",
        "11": "faster",
        "14": "faster",
        "17": "faster"
      }
    }
  },
  "planning": {
    "source_fingerprint": "93fba6d2f07fea09d6a234f27db614893d8cd92285ca9862f87f3ebf58d2ac2f",
    "pattern": "elementwise",
    "engine": "aiv",
    "available_cores": 48,
    "used_cores": 43,
    "shape_model": [
      "x:[B,C,H,W] NCHW 连续，mean/std:[C]，y:[B,C,oh,ow]，输出行总数 R=B*C*oh",
      "每输出行 r 属于通道 r/oh%C、图像 r/(oh*C)，依赖输入行 (r/oh*h+a)*W 与 (r/oh*h+b)*W 的相邻两点插值",
      "校验域 N=B*C*H*W 与输出行段相互独立，可按核均分并保持整输入一次覆盖"
    ],
    "task_mapping": "blockIdx 为 bid 的核领取输出行 [bid*rowsPerCore, min((bid+1)*rowsPerCore, R)) 与校验段 [bid*N/numBlocks, (bid+1)*N/numBlocks)，numBlocks=ceil(R/rowsPerCore)≤48 且每核至少一行",
    "parameters": [
      "numBlocks=min(48, R)，rowsPerCore=ceil(R/numBlocks)，回收后 numBlocks=ceil(R/rowsPerCore)",
      "主例 case6 R=256：rowsPerCore=6，numBlocks=43，最重核 6 行输出与 10669 个校验元素",
      "case9 R=64：rowsPerCore=2，numBlocks=32；case17 R=16：rowsPerCore=1，numBlocks=16；case11 R=1024：rowsPerCore=22，numBlocks=47；case14 R=2048：rowsPerCore=43，numBlocks=48"
    ],
    "buffers": [
      "当前与目标均不使用 UB、TQue 与 workspace，标量直接读写 GM，片上峰值占用为 0",
      "errFlag 每核一个 32B 槽位（8×int32），host 按 numBlocks*8 个 int32 分配并读取 flags[i*8]"
    ],
    "transfers": [
      "逐元素标量 GM 访问：每输出元素读 4 个邻点与 2 次 mean/std、写 1 次，按 dtype 字节宽度计",
      "校验扫描每输入元素 1 次标量读，目标按核均分，整 launch 总量不变"
    ],
    "compute": [
      "每输出元素 float 标量双线性 4 乘 4 加后执行 (z-mean)/std，无 Vector 与 Cube 指令",
      "逐元素数学、edge() 索引公式与 writef 舍入点与父版完全一致"
    ],
    "work": {
      "current": {
        "gm_bytes": 1089572,
        "dma_bursts": 0,
        "vector_repeat_blocks": 0,
        "cube_ops": 0,
        "scalar_iterations": 471056,
        "task_lifecycles": 1,
        "state_initializations": 1,
        "sync_events": 0,
        "writeback_bursts": 0
      },
      "target": {
        "gm_bytes": 1091084,
        "dma_bursts": 0,
        "vector_repeat_blocks": 0,
        "cube_ops": 0,
        "scalar_iterations": 471728,
        "task_lifecycles": 43,
        "state_initializations": 43,
        "sync_events": 0,
        "writeback_bursts": 0
      }
    },
    "impact": {
      "metric": "peak_core_work",
      "before": "单核串行处理 256 行输出与 458752 个校验元素",
      "after": "43 核每核至多 6 行输出与 10669 个校验元素",
      "proof": "rowsPerCore=ceil(256/48)=6，回收后 numBlocks=43，行段与校验段按 GetBlockIdx 互斥均分",
      "risk": "各核全量检查 mean/std 与 flag 写入带来 numBlocks*16 次额外标量读，行数少的用例并行度受限于 R"
    },
    "proofs": [
      "任务覆盖：rowsPerCore=ceil(R/numBlocks) 且 numBlocks=ceil(R/rowsPerCore)，行段互斥并覆盖 [0,R)，无空核，每行唯一写者",
      "校验覆盖：校验段 [bid*N/nb,(bid+1)*N/nb) 的并集恰为 [0,N)，N=B*C*H*W，与父版整输入校验等价",
      "错误语义：每核全量检查 mean/std 的有限性与 sd>0，flag[bid*8] 由 host 先查 1 后查 2，优先级与父版一致",
      "容量：不使用 UB、Queue 与 workspace，片上峰值占用为 0，无生命周期冲突",
      "对齐与 tail：全部为逐元素标量 GM 访问，无 DMA 对齐约束；flag 槽 8×int32=32B 对齐且 host 分配 numBlocks*8 个 int32",
      "同步：核间无数据依赖与共享写，host 在流同步后单次 D2H 读 flag，现有次序不变",
      "ABI：三个 extern C 启动函数签名不变，op_host 只读；tiling 三元组含义不变，ubSize=0 使 useBatched 与 useSingleBuffer 保持 0，核内忽略 useSpan 与父版一致",
      "数值：逐元素 float 双线性、coord/edge 索引与 writef 舍入不变，输出逐元素与父版一致"
    ]
  }
}
```

</details>

<a id="qwen0"></a>

<details>
<summary>ImageResizeNormalize · Qwen3.8-27B · 第 1 轮完整策略</summary>

[原始输出](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/optimization_runs/planning.answer.txt) · [实施轨迹](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl)

```json
{
  "proposal": {
    "version": 3,
    "observations": [
      {
        "case": "14",
        "signal": "父版 128605.62 微秒，block_counts 为 1，AI_VECTOR_CORE 单核执行全部 20480 行，波动 1.955%，无逐核负载计数器"
      },
      {
        "case": "6",
        "signal": "父版 6375.77 微秒，block_counts 为 1，256 行全部由单核处理，波动 0.632%，逻辑带宽 0.148 GB/s"
      }
    ],
    "alternatives": [
      {
        "mechanism": "将单核逐元素 GM 读写改为多核 Vector 分块，消除 47 核空闲",
        "tradeoff": "需新增 mean/std 驻留、行级任务映射和尾块处理，UB 容量需覆盖双缓冲"
      },
      {
        "mechanism": "保持单核但用 DataCopy 批量搬运替代逐元素 readf/writef",
        "tradeoff": "仍为单核执行，47 核空闲，大输入时延无法显著下降"
      }
    ],
    "choice": 0,
    "reason": "源码 resizePort 以 1 个 block 启动，全部 B*C*out_h 行由单核逐元素 GM 读写完成，48 个 AIV 核中 47 个空闲。将行分块到多核并改用 Vector 批量搬运可同时消除并行度不足和逐元素 GM 访问，与已试设计无重叠（无历史设计）。",
    "next_check": "若多核分块后时延未降，核对每核串行工作量和尾差是否抵消并行收益，检查 mean/std 驻留是否引入额外 GM 读取",
    "design": {
      "optimization": {
        "primary": "parallelization",
        "supporting": [
          "data_transfer"
        ],
        "bottleneck": {
          "category": "imbalance",
          "confidence": "high",
          "evidence": [
            "block_counts 全部为 1，48 个 AIV 核仅 1 个活跃",
            "resizePort 内层循环逐元素调用 readf 和 writef 直接访问 GM",
            "case 14 输入 17280000 元素 bf16 由单核处理，时延 128605 微秒"
          ]
        },
        "resources": [
          "AIV",
          "UB",
          "MTE2",
          "MTE3"
        ],
        "mechanism": "将 B*C*out_h 行按连续区间分配到多个 AIV 核，每核用 DataCopy 批量搬入源行、Vector 计算双线性插值和归一化、DataCopy 批量写出",
        "expected_effects": [
          {
            "metric": "task_lifecycles",
            "direction": "increase"
          },
          {
            "metric": "scalar_iterations",
            "direction": "decrease"
          },
          {
            "metric": "dma_bursts",
            "direction": "decrease"
          }
        ],
        "tradeoff": "多核各自读取 mean/std 增加少量 GM 字节，UB 需容纳双缓冲源行和输出行"
      },
      "task": "对输入 x[B,C,H,W] 按双线性插值缩放到 [B,C,out_h,out_w]，再按通道减 mean 除 std，输出与输入同 dtype。align_corners 控制坐标映射公式。",
      "current": "resizePort 以 1 个 block 启动，单核遍历全部 rows 行，每行每列逐元素从 GM 读取 4 个源像素做双线性插值，再逐元素写回 GM。mean/std 在循环外逐通道读取一次。",
      "problem": "单核执行全部行，47 核空闲。内层循环对每个输出像素执行 4 次 readf 和 1 次 writef，每次为单元素 GM 访问，无批量 DMA。case 14 共 20480 行 320 列，单核串行完成 6553600 次像素操作。",
      "solution": "将 rows 行按连续区间均分到 numBlocks 个核，每核处理 rowsPerCore 行。每核用 DataCopy 将所需源行批量搬入 UB，Vector 指令完成双线性插值和归一化，DataCopy 批量写出。mean/std 每核读取一次驻留 UB。",
      "derivation": "case 6: rows=256, out_w=48, fp16。numBlocks=min(48,256)=48, rowsPerCore=ceil(256/48)=6。每核搬入最多 2 源行(2*256*2=1024B)和写出 6 行(6*48*2=576B)。UB 峰值约 2KB 源加 1KB 输出加 mean/std 16B，远低于 196352B。case 14: rows=20480, numBlocks=48, rowsPerCore=427。每核搬入 2*900*2=3600B 源，写出 427*320*2=273280B 输出，UB 峰值约 280KB 需分块。",
      "boundaries": "行区间互斥覆盖全部 rows，尾核处理剩余行。每核独立读取 mean/std 不产生写冲突。align_corners 和三种 dtype 路径保持原公式。out_w 不整除 32 时尾列用 DataCopyPad 或标量处理。",
      "evidence": [
        {
          "symbol": "op_kernel/image_resize_normalize_kernel.cpp::resizePort",
          "fact": "内层 for j 循环对每个输出像素调用 4 次 readf 和 1 次 writef，均为单元素 GM 访问",
          "cost": "每像素 5 次 GM 事务，case 14 共 32768000 次"
        },
        {
          "symbol": "op_kernel/image_resize_normalize_kernel.cpp::launch_image_resize_normalize_float",
          "fact": "resizePort 以 1 个 block 启动，numBlocks 参数未用于 SetDim",
          "cost": "48 核中 47 核空闲，全部行由单核串行处理"
        }
      ],
      "edits": [
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::resizePort",
          "before": "单核遍历全部 rows 行，内层逐元素 readf 和 writef 直接访问 GM",
          "after": "按 blockIdx 取行区间，DataCopy 批量搬入源行到 UB，Vector 计算插值和归一化，DataCopy 批量写出"
        },
        {
          "target": "op_kernel/image_resize_normalize_kernel.cpp::launch_image_resize_normalize_float",
          "before": "resizePort 以 1 个 block 启动",
          "after": "resizePort 以 numBlocks 个 block 启动，每核处理 rowsPerCore 行"
        }
      ],
      "invariants": [
        {
          "object": "输出所有权",
          "constraint": "每行由唯一核写入，行区间互斥且覆盖全部 rows"
        },
        {
          "object": "数值语义",
          "constraint": "双线性插值坐标公式、归一化顺序和 dtype 转换与原版一致"
        },
        {
          "object": "错误检测",
          "constraint": "mean/std 有限性和 std 正性检查保留，flag 写入保持 32B 对齐"
        }
      ]
    },
    "experiment": {
      "hypothesis": "多核分块加批量 DMA 将显著降低大输入时延，小输入因核数饱和收益有限",
      "bottleneck": "单核串行执行全部行且逐元素 GM 访问，证据强度高（block_counts=1 且源码确认逐元素读写）",
      "risk": "小输入如 case 9 仅 64 行，48 核中多数空闲，尾差和 mean/std 重复读取可能抵消收益",
      "validation": "case 14 预期显著下降（行数最多），case 11 预期下降，case 6 预期下降，case 17 预期下降或持平，case 9 预期持平或微降",
      "falsifier": "若 case 14 时延下降不足 20% 或 case 9 回退超 5%，说明多核开销或尾差抵消了并行收益",
      "effects": {
        "6": "faster",
        "9": "tie",
        "11": "faster",
        "14": "faster",
        "17": "faster"
      }
    }
  },
  "planning": {
    "pattern": "elementwise",
    "engine": "aiv",
    "available_cores": 48,
    "used_cores": 48,
    "task_mapping": "rows=B*C*out_h 行按连续区间均分到 numBlocks=min(48,rows) 个 AIV 核，每核处理 rowsPerCore=ceil(rows/numBlocks) 行，尾核处理剩余",
    "shape_model": [
      "case6: B=1,C=8,H=224,W=256,out_h=32,out_w=48,fp16,rows=256",
      "case9: B=1,C=1,H=640,W=480,out_h=64,out_w=96,bf16,rows=64",
      "case11: B=1,C=8,H=224,W=256,out_h=128,out_w=160,fp32,rows=1024",
      "case14: B=1,C=8,H=1200,W=900,out_h=256,out_w=320,bf16,rows=20480",
      "case17: B=1,C=1,H=540,W=960,out_h=16,out_w=16,fp32,rows=16"
    ],
    "parameters": [
      "numBlocks=min(48,rows)",
      "rowsPerCore=ceil(rows/numBlocks)",
      "每核源行缓冲 2*W*sizeof(T) 字节",
      "每核输出行缓冲 out_w*sizeof(T) 字节",
      "mean/std 驻留 C*sizeof(T) 字节"
    ],
    "buffers": [
      "srcBuf: 2*W*sizeof(T) 字节，双缓冲源行",
      "outBuf: out_w*sizeof(T) 字节，输出行",
      "meanBuf: C*sizeof(T) 字节",
      "stdBuf: C*sizeof(T) 字节"
    ],
    "transfers": [
      "MTE2: 每核每行 DataCopy 搬入 1-2 源行",
      "MTE3: 每核每行 DataCopy 写出 1 输出行",
      "mean/std 每核读取一次"
    ],
    "compute": [
      "Vector 双线性插值: 4 次读加 3 次乘加",
      "Vector 归一化: 1 次减 1 次除",
      "Scalar 坐标计算: 每行 2 次 edge 调用"
    ],
    "proofs": [
      "任务覆盖: 行区间 [c*rowsPerCore, min((c+1)*rowsPerCore, rows)) 互斥且覆盖 [0,rows)",
      "容量: case14 每核峰值 2*900*2+320*2+16*2=3952B 远低于 196352B",
      "对齐: 源行 W*sizeof(T) 字节，W=256/900/960 均满足 32B 对齐",
      "dtype: fp16/bf16 用 uint16_t 位操作转换，fp32 直接读写",
      "tail: 尾核处理 rows%numBlocks 行，out_w 不整除 32 时尾列标量处理",
      "同步: 单核内 MTE2 到 Vector 到 MTE3 顺序依赖，无跨核同步",
      "ABI: numBlocks 和 rowsPerCore 由 host 计算传入，kernel 按 blockIdx 解码行区间"
    ],
    "work": {
      "current": {
        "gm_bytes": 942112,
        "dma_bursts": 12288,
        "vector_repeat_blocks": 0,
        "cube_ops": 0,
        "scalar_iterations": 12288,
        "task_lifecycles": 1,
        "state_initializations": 1,
        "sync_events": 0,
        "writeback_bursts": 12288
      },
      "target": {
        "gm_bytes": 942112,
        "dma_bursts": 512,
        "vector_repeat_blocks": 256,
        "cube_ops": 0,
        "scalar_iterations": 256,
        "task_lifecycles": 48,
        "state_initializations": 48,
        "sync_events": 0,
        "writeback_bursts": 256
      }
    },
    "impact": {
      "metric": "peak_core_work",
      "before": "单核处理 256 行全部像素操作",
      "after": "最重核处理 6 行像素操作",
      "proof": "256 行均分到 48 核，每核 ceil(256/48)=6 行，最重核 6 行",
      "risk": "小输入核数饱和时尾差增大"
    }
  }
}
```

</details>

<a id="glm1"></a>

<details>
<summary>SwiGlu · GLM-5.4 · 第 1 轮完整策略</summary>

[原始输出](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/SwiGlu/attempts/0/optimization_runs/planning.answer.txt) · [实施轨迹](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/SwiGlu/attempts/0/trajectory/implementation.jsonl)

```json
{
  "proposal": {
    "version": 3,
    "observations": [
      {
        "case": "5",
        "signal": "同版同例中位数608.88us，cv 0.18%，纯Mode A路径，fp32下tileElems为5216、每核约267个tile，每tile 3次DMA发射，逻辑流量1316GB/s，无流水计数器区分访存与发射开销"
      },
      {
        "case": "6",
        "signal": "中位数6.1us，cv 5.8%，dim=0使L=1046017远大于tileElems，每核约5个tile、15次发射，尾差与发射开销占比未知"
      },
      {
        "case": "1",
        "signal": "主例中位数5.94us，cv 2.1%，Wmax=5时全核共303个tile、909次DMA发射、1818次队列事件，Mod​e B组内两次发射未合并"
      },
      {
        "case": "2",
        "signal": "中位数31.0us，cv 4.5%，Wmax前后均为2，仅边界Mode A tile与单队列事件数受益，预期降幅小"
      },
      {
        "case": "13",
        "signal": "中位数3.0us，range 38.7%，10个block，时延接近启动开销，Wmax由9升10后每核tile数不变"
      }
    ],
    "alternatives": [
      {
        "mechanism": "parallelization：降低minPerCore提高小例block数",
        "tradeoff": "源码注释记录minPerCore=1024在先前实测为负，case13时延接近启动开销，排除"
      },
      {
        "mechanism": "algorithm_reformulation：用单步Exp或Tanh替换两步Exp与Div链",
        "tradeoff": "改变数值语义与溢出行为，源码声明两步exp为强制约束，Golden在fp32域计算，排除"
      },
      {
        "mechanism": "data_reuse：gather路径两次相同DataCopyPad合并为一次加载加片内复制",
        "tradeoff": "五个代表例均不走L==1的gather路径，收益无法在当前测量协议下验证，留作备选"
      }
    ],
    "choice": 0,
    "reason": "不修改blockDim、数值链与gather路径，仅压缩每tile的MTE发射、队列事件与游标迭代并放大tile；主例发射909降764、事件1818降1144，区别于被源码负例排除的并行度方向和被数值约束排除的重构方向",
    "next_check": "若case5与case6中位数相对父版无下降，下一轮用诊断模式采样MTE2与Vector流水占比，核对访存带宽是否为真实限制",
    "design": {
      "optimization": {
        "primary": "data_transfer",
        "supporting": [
          "buffer_management",
          "tiling"
        ],
        "bottleneck": {
          "category": "dma_fragmentation",
          "confidence": "low",
          "evidence": [
            "case5为纯Mode A，每tile对间隔L-n元素的x0与x1各发一次单块DataCopyPad，3次发射中2次可合并为一次二维搬运",
            "bT与bYf在链中提前失活但未复用，除数为9/18使tileSize仅为20864/10368字节",
            "缺少流水计数器，发射与同步开销占时延比例未知"
          ]
        },
        "resources": [
          "UB",
          "MTE2",
          "MTE3"
        ],
        "mechanism": "单输入队列槽长2*tileSize，Mode A用一次二维DataCopyPad同时取x0与x1，计算链复用失活临时区使除数降为8/14",
        "expected_effects": [
          {
            "metric": "dma_bursts",
            "direction": "decrease"
          },
          {
            "metric": "sync_events",
            "direction": "decrease"
          },
          {
            "metric": "scalar_iterations",
            "direction": "decrease"
          }
        ],
        "tradeoff": "x1子视图偏移需按AlignUp(n*esize,32)动态推导；half峰值14*tileSize恰等于预算188160字节，无额外库内余量"
      },
      "task": "SwiGLU沿dim将input分为等长两半x0与x1，输出silu(x0)*x1，fp32域两步exp链计算，支持fp32/fp16/bf16与任意合法偶数dim轴",
      "current": "非gather路径用inQ0与inQ1两个深度2输入队列，每tile对x0与x1各发一次单块DataCopyPad，outQ一次写回；fp32常驻3个临时区、half6个",
      "problem": "同一tile的x0与x1在GM仅隔L-n元素却发两次MTE2；bT与bYf未复用使除数为9/18、tileSize仅20864/10368字节，长L形状每元素分摊更多发射、队列事件与游标迭代",
      "solution": "非gather改单输入队列槽长2*tileSize：Mode A发blockCount=2、srcStride=(L-n)*esize的一次二维DataCopyPad，x1视图起于AlignUp(n*esize,32)；Mode B在同槽0与W*pitch偏移各拷一组；t写入bNegH、yf复用bH，删除bT与bYf，除数改8/14",
      "derivation": "fp32峰值4+2+2共8倍tileSize=23424字节，tileElems为5856；half峰值4+2+8共14倍tileSize=13440字节，tileElems为6720；主例Wmax由5升6，tile由303降286、发射909降764、事件1818降1144",
      "boundaries": "tile不跨unit且n不超L-off；srcStride与blockLen均在uint32与2097151限内，超限时拆回两次单块拷贝到同一槽；gather路径、blockDim与launch ABI不变",
      "evidence": [
        {
          "symbol": "op_kernel/swi_glu_kernel.cpp::SwiGluIssueLoad",
          "fact": "Mode A分支对xGm[2aL+off]与xGm[2aL+off+L]各发一次单块DataCopyPad",
          "cost": "每tile 3次DMA发射，其中2次合并为1次二维搬运"
        },
        {
          "symbol": "op_kernel/swi_glu_kernel.cpp::SwiGluComputeChain",
          "fact": "bT与bYf只在negH与h失活后作为写入目标，数值序列固定",
          "cost": "fp32多占1倍、half多占4倍tileSize常驻UB"
        },
        {
          "symbol": "op_kernel/swi_glu_kernel.cpp::calc_swi_glu_tiling",
          "fact": "非gather除数按esize取9或18",
          "cost": "除数每降1，tileSize增约budget/除数平方，发射与迭代同比例下降"
        }
      ],
      "edits": [
        {
          "target": "op_kernel/swi_glu_kernel.cpp::calc_swi_glu_tiling",
          "before": "非gather除数按esize取9或18",
          "after": "非gather除数改为fp32取8、half/bf16取14，gather仍取40，budget与对齐公式不变"
        },
        {
          "target": "op_kernel/swi_glu_kernel.cpp::SwiGluComputeChain",
          "before": "使用bNegH、bH、bT与half路径的bX0f、bX1f、bYf六个临时区参数",
          "after": "删除bT与bYf参数，t写入bNegH、yf复用bH，运算次序、dtype与舍入点不变"
        },
        {
          "target": "op_kernel/swi_glu_kernel.cpp::SwiGluIssueLoad",
          "before": "对inQ0与inQ1各发一次DataCopyPad",
          "after": "改为单队列：Mode A发blockCount=2、srcStride=(L-n)*esize的一次二维DataCopyPad，超限时拆两次单块；Mode B在槽内0与W*pitch偏移各拷一组"
        },
        {
          "target": "op_kernel/swi_glu_kernel.cpp::swi_glu_kernel",
          "before": "非gather路径双输入队列深度2，每tile两次搬入并各自DeQue与Free",
          "after": "非gather路径单输入队列槽长2*tileSize，x1视图偏移AlignUp(n*esize,32)/esize，按分支InitBuffer，gather路径不变"
        }
      ],
      "invariants": [
        {
          "object": "输出所有权",
          "constraint": "每核仍只写[s,e)内互斥输出区间，合并搬运不改变blockIdx到输出的映射"
        },
        {
          "object": "数值链",
          "constraint": "运算顺序、dtype、舍入点与特殊值行为与父版逐位一致"
        },
        {
          "object": "容量",
          "constraint": "fp32峰值8*tileSize与half峰值14*tileSize均不超过ubSize-8192"
        },
        {
          "object": "x1子视图",
          "constraint": "起点为32B对齐且两块总长不超过2*tileSize"
        }
      ]
    },
    "experiment": {
      "hypothesis": "减少每tile的DMA发射、队列事件与游标迭代并放大tile，将在纯Mode A的case5与case6及Mode B主导的case1与case2上缩短时延，启动开销主导的case13持平",
      "bottleneck": "每tile发射与同步开销占比未知，无流水计数器；静态上主例发射降16%、事件降37%，case5每核发射降约40%，证据强度低到中",
      "risk": "half峰值恰等于UB预算，库内额外占用将导致初始化失败；尾块x1落位依赖硬件按块补齐，与既有Mode B dstStride=0机制一致，精度回退即终止",
      "validation": "五例精度通过后逐例与父版比较中位数：预期case5、case6、case1、case2下降，case13持平，任何一例增幅不超过5%",
      "falsifier": "case5与case6中位数相对父版无下降或变慢，推翻发射与事件开销位于关键路径的假设",
      "effects": {
        "1": "faster",
        "2": "faster",
        "5": "faster",
        "6": "faster",
        "13": "tie"
      }
    }
  },
  "planning": {
    "source_fingerprint": "c58ab96fb34f22fd8e926925d88fd5e7515873dc7464c03a79d4cacbe0a3d243",
    "pattern": "elementwise",
    "engine": "aiv",
    "available_cores": 48,
    "used_cores": 48,
    "shape_model": [
      "A=prod(shape[0..d))，D=shape[d]为偶数，H=D/2，B=prod(shape[d+1..))，L=H*B，N=A*L；输入2N元素读一次、输出N元素写一次，无跨tile状态",
      "主例case1为fp16且A=1024、L=1024、N=1048576；case2 fp32 L=2048；case5 fp32 L=32760；case6 bf16 dim=0 L=1046017；case13 fp32 L=536、N=76648",
      "dim仅决定x0与x1的GM间距：x0起于2aL+off，x1起于2aL+off+L"
    ],
    "task_mapping": "blockIdx乘workPerCore得输出区间[s,e)，numBlocks=min(48, ceil(N/8192))，s不小于N时空核返回，每核独立完成区间内全部tile，无跨核合并；本次修改不改变该映射",
    "parameters": [
      "tileSize=floor((ubSize-8192)/div/128)*128，div非gather取fp32为8、half/bf16为14，gather仍取40",
      "主例tileSize由10368升至13440、tileElems由5184升至6720；fp32 tileSize为23424、tileElems为5856",
      "pitch=AlignUp(L*esize,32)，Wmax=floor(tileSize/pitch)，bGate需L大于1、Wmax不小于2且L*esize不超2097151；主例Wmax由5升至6",
      "blockDim、workPerCore与launch参数三元组不变"
    ],
    "buffers": [
      "非gather输入为单队列深度2、每槽2*tileSize；gather路径保持inQ0与inQ1每槽2*tileSize",
      "outQ深度2每槽tileSize；fp32临时bNegH、bH各tileSize，half/bf16临时bX0f、bX1f、bNegH、bH各2*tileSize",
      "fp32峰值8*tileSize=187392字节，half峰值14*tileSize=188160字节，均不超过ubSize-8192=188160"
    ],
    "transfers": [
      "Mode A每tile一次DataCopyPad：blockCount=2、blockLen=n*esize、srcStride=(L-n)*esize、dstStride=0，UB内第二块起于AlignUp(n*esize,32)",
      "Mode B每组两次DataCopyPad到同槽0与W*pitch偏移，blockCount=W、blockLen=L*esize、srcStride=L*esize；写回与父版一致",
      "srcStride或blockLen超出uint32与2097151限值时拆回两次单块拷贝到同一槽，语义不变"
    ],
    "compute": [
      "fp32链为Muls(-0.5)、Exp、Mul、Adds(1)、Div、Mul共6步，t写入bNegH；half/bf16先CAST_NONE升fp32、链后CAST_RINT回写，yf复用bH",
      "运算顺序、dtype、舍入点与特殊值行为与父版一致；fp32域每256B重复块64 lane，主例每tile 9条向量指令，重复块总数前后相同"
    ],
    "work": {
      "current": {
        "gm_bytes": 6291456,
        "dma_bursts": 909,
        "vector_repeat_blocks": 147672,
        "cube_ops": 0,
        "scalar_iterations": 303,
        "task_lifecycles": 48,
        "state_initializations": 0,
        "sync_events": 1818,
        "writeback_bursts": 303
      },
      "target": {
        "gm_bytes": 6291456,
        "dma_bursts": 764,
        "vector_repeat_blocks": 147672,
        "cube_ops": 0,
        "scalar_iterations": 286,
        "task_lifecycles": 48,
        "state_initializations": 0,
        "sync_events": 1144,
        "writeback_bursts": 286
      }
    },
    "proofs": [
      "任务覆盖：s=blockIdx*workPerCore，s不小于N时空核返回，各核输出区间互斥且并集为[0,N)，合并搬运不改blockIdx到输出的映射",
      "容量：fp32峰值4+2+2共8倍tileSize=187392不超过188160；half峰值4+2+8共14倍tileSize=188160不超过188160",
      "地址：槽基址32B对齐，x1偏移AlignUp(n*esize,32)为32B对齐且不超过tileSize，两块总长不超过2*tileSize；fp32子视图偏移为8元素整数倍",
      "tail：n不超过L-off保证tile不跨unit；n*esize非32B倍数时第二块按dstStride=0的硬件补齐落位，仅n个lane参与计算与写回",
      "同步：单输入队列深度2保持载入i+1与计算i的重叠，Alloc、EnQue、DeQue、Free交接次序与父版一致，outQ事件不变",
      "模式门控：Mode B保持W不小于2、W不超过Wmax与4095，W*pitch不超过tileSize；gather路径队列结构与计算不变",
      "ABI：calc_swi_glu_tiling返回三元组与launch函数签名不变，tileSize语义在Host与Kernel同步修改"
    ]
  }
}
```

</details>

<a id="qwen1"></a>

<details>
<summary>SwiGlu · Qwen3.8-27B · 第 1 轮完整策略</summary>

[原始输出](../runs/ascendc/qwen-rsi-v1/generation_000/operators/SwiGlu/attempts/0/optimization_runs/planning.answer.txt) · [实施轨迹](../runs/ascendc/qwen-rsi-v1/generation_000/operators/SwiGlu/attempts/0/trajectory/implementation.jsonl)

```json
{
  "proposal": {
    "version": 3,
    "observations": [
      {
        "case": "5",
        "signal": "父版中位数 608.88 微秒，范围 0.41%，热点符号 swi_glu_kernel 占比 1.0，缺逐核负载与访存计算占比，不能区分瓶颈"
      },
      {
        "case": "13",
        "signal": "父版中位数 3.0 微秒，范围 38.7%，实测 block 10 小于 48 核，小输入并行度低且波动大"
      }
    ],
    "alternatives": [
      {
        "mechanism": "提高小输入并行度",
        "tradeoff": "增加逻辑块可能增加启动与尾差，大输入已饱和不能受益"
      },
      {
        "mechanism": "减少窄类型转换链",
        "tradeoff": "改变 fp32 域计算可能影响精度，需逐 dtype 验证"
      }
    ],
    "choice": 0,
    "reason": "主例 1 的 fp16 路径含两次 Cast 和一次回 Cast，共 3 次全 tile 转换，是源码可定位的冗余向量工作；该改动不改变并行度，区别于已排除的并行度方向",
    "next_check": "若 fp16 用例未提速，核对 Cast 指令吞吐与 MTE 重叠是否抵消转换减少",
    "design": {
      "optimization": {
        "primary": "vector_optimization",
        "supporting": [],
        "bottleneck": {
          "category": "vector_utilization",
          "confidence": "medium",
          "evidence": [
            "fp16 路径 Cast x0f x1f 和 Cast y 共 3 次全 tile 转换",
            "fp32 路径无 Cast 仅 6 次向量运算",
            "缺逐核向量指令计数，无法确认转换占主导"
          ]
        },
        "resources": [
          "Vector",
          "UB"
        ],
        "mechanism": "fp16 输入直接在 fp16 域计算 silu 和乘积，消除 Cast 链",
        "expected_effects": [
          {
            "metric": "vector_repeat_blocks",
            "direction": "decrease"
          }
        ],
        "tradeoff": "fp16 域 Exp 和 Div 精度低于 fp32 域，需验证相对误差"
      },
      "task": "SwiGLU 沿指定维配对两段，输出 silu(x0)*x1，支持 fp32 fp16 bf16，dim 可为任意轴，size[dim] 必须为偶数",
      "current": "输入按 A 个 unit 和 L 个元素分核，每核走 Mode A 或 Mode B 流水，DataCopyPad 搬入 x0 x1，fp32 域计算链，DataCopyPad 写回 y",
      "problem": "fp16 路径 Cast x0 x1 到 fp32 计算后再 Cast 回 fp16，每 tile 增加 3 次全 tile 向量转换，bf16 同理",
      "solution": "fp16 和 bf16 路径改为原生 dtype 计算 Muls Exp Mul Adds Div Mul，消除 bX0f bX1f bYf 三个 fp32 临时缓冲",
      "derivation": "fp16 tileElems 个 lane 原需 6 次 fp32 运算加 3 次 Cast 共 9 次向量操作，改后 6 次 fp16 运算；UB 从 18 倍 tileSize 降至 9 倍，tileSize 可增大但保持原值以控制风险",
      "boundaries": "fp16 域 Exp 对 x0 小于 -11 溢出为 inf，Div 得 0 乘 x1 得 0，与 fp32 域 silu 在正常范围一致；特殊值 NaN Inf 行为需逐例验证",
      "evidence": [
        {
          "symbol": "op_kernel/swi_glu_kernel.cpp::SwiGluComputeChain",
          "fact": "非 fp32 分支 Cast x0f x1f 到 fp32 计算后 Cast y 回 T",
          "cost": "每 tile 3 次全 tile Cast 加 6 次 fp32 运算"
        },
        {
          "symbol": "op_kernel/swi_glu_kernel.cpp::swi_glu_kernel",
          "fact": "fp16 分支 InitBuffer 分配 bX0f bX1f bYf 各 2 倍 tileSize",
          "cost": "峰值 UB 18 倍 tileSize"
        }
      ],
      "edits": [
        {
          "target": "op_kernel/swi_glu_kernel.cpp::SwiGluComputeChain",
          "before": "非 fp32 分支 Cast x0f x1f 到 fp32 计算后 Cast y 回 T",
          "after": "非 fp32 分支直接用 T 类型 Muls Exp Mul Adds Div Mul 计算，结果写 y"
        },
        {
          "target": "op_kernel/swi_glu_kernel.cpp::swi_glu_kernel",
          "before": "非 fp32 分支 InitBuffer 分配 bX0f bX1f bYf 各 2 倍 tileSize",
          "after": "非 fp32 分支只分配 bNegH bH bT 各 2 倍 tileSize，删除 bX0f bX1f bYf"
        }
      ],
      "invariants": [
        {
          "object": "输出 dtype",
          "constraint": "fp16 bf16 输入输出仍为原 dtype，fp32 不变"
        },
        {
          "object": "特殊值",
          "constraint": "NaN Inf 负零行为与 torch golden 一致"
        },
        {
          "object": "UB 容量",
          "constraint": "峰值不超过 196352 字节"
        }
      ]
    },
    "experiment": {
      "hypothesis": "消除 fp16 bf16 的 Cast 链减少向量指令，fp16 用例 1 和 6 提速",
      "bottleneck": "向量转换占 fp16 路径约三分之一指令，缺逐核计数确认",
      "risk": "fp16 域 Exp 和 Div 精度可能不满足相对误差，bf16 同理",
      "validation": "用例 1 6 预期 faster，用例 2 5 13 预期 tie 因 fp32 路径不变",
      "falsifier": "fp16 用例精度失败或时延未降说明 Cast 非瓶颈或精度不足",
      "effects": {
        "1": "faster",
        "2": "tie",
        "5": "tie",
        "6": "faster",
        "13": "tie"
      }
    }
  },
  "planning": {
    "pattern": "elementwise",
    "engine": "aiv",
    "available_cores": 48,
    "used_cores": 48,
    "task_mapping": "每核处理连续 workPerCore 个元素，blockIdx 映射到 [s,e) 区间，Mode A 按 tile 走，Mode B 按 W 个 full unit 批量",
    "shape_model": [
      "A 为 dim 前维度乘积",
      "L 为 H 乘 dim 后维度乘积",
      "N 为 A 乘 L",
      "tileElems 为 tileSize 除 esize"
    ],
    "parameters": [
      "tileSize 由 UB 容量和 divisor 推导",
      "workPerCore 为 N 除 numBlocks 向上取整",
      "numBlocks 为 min(coreNum, N 除 8192 向上取整)"
    ],
    "buffers": [
      "inQ0 inQ1 各 2 槽 tileSize",
      "outQ 2 槽 tileSize",
      "bNegH bH bT 各 tileSize 或 2 倍 tileSize",
      "fp16 bf16 改后删除 bX0f bX1f bYf"
    ],
    "transfers": [
      "DataCopyPad 搬入 x0 x1 各 n 元素",
      "DataCopyPad 写回 y n 元素",
      "Mode B 用 blockCount W 批量搬入"
    ],
    "compute": [
      "fp32 路径 Muls Exp Mul Adds Div Mul 共 6 次",
      "fp16 bf16 改后 Muls Exp Mul Adds Div Mul 共 6 次原生 dtype",
      "原 fp16 bf16 含 3 次 Cast 共 9 次"
    ],
    "proofs": [
      "任务覆盖 s 到 e 连续无重叠",
      "UB 峰值 fp16 改后 9 倍 tileSize 小于 196352",
      "DataCopyPad 对齐 32 字节",
      "tail 块 n 小于 tileElems 时只算 n lane",
      "同步用 TQue 深度 2 双缓冲",
      "ABI 不变 numBlocks workPerCore tileSize 字段一致"
    ],
    "work": {
      "current": {
        "gm_bytes": 6291456,
        "dma_bursts": 2,
        "vector_repeat_blocks": 9,
        "cube_ops": 0,
        "scalar_iterations": 0,
        "task_lifecycles": 48,
        "state_initializations": 0,
        "sync_events": 2,
        "writeback_bursts": 1
      },
      "target": {
        "gm_bytes": 6291456,
        "dma_bursts": 2,
        "vector_repeat_blocks": 6,
        "cube_ops": 0,
        "scalar_iterations": 0,
        "task_lifecycles": 48,
        "state_initializations": 0,
        "sync_events": 2,
        "writeback_bursts": 1
      }
    }
  }
}
```

</details>
