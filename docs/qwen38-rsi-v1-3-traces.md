# GLM-5.4 与 Qwen3.8 首轮优化轨迹对比

## Qwen3.8 首轮出了哪些问题？

截至 2026-12-30 16:46（北京时间），60 个算子中有 42 个启动了首轮，40 个已结束，2 个仍在运行。**已结束的 40 题中，29 题停在规划阶段，11 题在实施阶段超时，没有候选版本进入真机评测。**

| 首轮结果 | 题数 | 占已结束题目 | 轨迹中的具体表现 |
|---|---:|---:|---|
| 返回空策略 | 15 | 37.5% | GQA 将每批 40 行算成 1 行，返回 `choice=null`，错过了合并等待的机会。 |
| 规划校验失败 | 14 | 35.0% | [ArgMax](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ArgMax/attempts/0/trajectory/planning.jsonl#L4) 的修改前后代码完全相同。校验器指出 `unchanged edit` 后，Qwen 再次提交了相同答复。 |
| 实施超时 | 11 | 27.5% | ImageResizeNormalize 连续 43 次查询同一个头文件，只得到两种返回内容，30 分钟后超时。 |

**空策略不一定是错误。** 框架允许模型在缺少可行方案时不修改代码。要判断是否漏掉了优化机会，需要回到同一份源码，核对模型的判断和真机结果。由于这 40 题都没进入设备验证，无法据此计算编译或精度失败率。

## 同样的输入，GLM 在哪四题取得了收益？

从双方首轮都已结束、输入一致的 11 题中，选出 GLM 通过验收的 4 题。Qwen 在其中 3 题返回空策略，另 1 题提出了方案却未完成实施。下文分别看两边从哪一步开始分歧。

| 算子 | Qwen3.8 停在哪里 | GLM-5.4 实际改动 | 原版 → GLM 五例时延 | 收益 |
|---|---|---|---:|---:|
| ImageResizeNormalize | 重复查接口，实施超时 | 把输出行分给多个核 | 11,628.08 → 343.41 μs | 加速 33.86 倍 |
| DynamicQuant | 判断访存已饱和 | 提前搬入下一块数据 | 47.62 → 46.38 μs | 降低 2.60% |
| CrossEntropyLoss | 把批量上限当作实际值 | 给输入和标签各增加一个缓冲槽 | 96.09 → 92.88 μs | 降低 3.34% |
| GQA | 把每批 40 行算成 1 行 | 合并逐行等待 | 123.44 → 121.08 μs | 降低 1.92% |

四题中 Qwen 均未产生可测版本。表中收益只比较 GLM 修改前后的算子，按 910B2C 上固定五例的时延几何平均值计算。

## 1. ImageResizeNormalize · 都发现了单核瓶颈，为什么只有一边改完？

两边读到的 float、half、bfloat16 三个入口都以一个计算块启动。下面是首轮策略中对改法的原始描述。

> **GLM**　输出行总数 R=B*C*oh 按核均分为互斥行段，校验扫描按核均分输入区间，grid 由 1 个 block 提升到最多 48 个 block

> **Qwen**　将 B*C*out_h 行按连续区间分配到多个 AIV 核，每核用 DataCopy 批量搬入源行、Vector 计算双线性插值和归一化、DataCopy 批量写出

GLM 的修改清单覆盖分块函数、核内计算和三个启动入口。Qwen 计划同时做多核、批量搬运和向量化，清单却只列出核内函数和 float 入口。两份方案在实施阶段走向了不同的路径。

| 实施阶段 | GLM-5.4 | Qwen3.8 |
|---|---|---|
| 核对源码 | 00:10，第 6 次调用读到三个入口 | 01:26，第 5 次调用也读到三个入口 |
| 开始执行 | 01:22–01:35，第 20～24 次调用完成 5 处编辑 | 02:50–10:39，检查 Host 和向量接口 |
| 根据返回调整 | 第 26、27 次调用写文件被拒，第 28 次改用标准输入，02:06 分块自检通过 | 11:00–29:21，第 27～69 次调用反复查询同一个头文件 |
| 结束 | 03:15 提交代码差异，随后通过五例真机验证 | 30:00 触发 `TimeoutExpired`，未交付修改 |

**这 43 次查询有没有得到新信息？** 比对工具返回正文，只有两种内容。一次查模板和第 480～560 行，另一次读第 40～110 行。两条命令交替执行了 22 次和 21 次，都正常返回。最后约 19 分钟里，Qwen 没有把查询结果转成代码。

GLM 的本地自检只检查分块。真正的收益来自设备回执，例如用例 6 从 **6,375.77 降至 151.91 μs**。轨迹能确认重复查询耗尽了剩余时间，无法单凭这一次运行断定向量化方案本身不可行。

[GLM 原始实施事件](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl#L44) · [Qwen 原始实施事件](../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl#L56) · [真机结果](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/reflection.json)

## 2. DynamicQuant · 带宽高，还能优化什么？

> **Qwen**　五例中 case 3/4/6 逻辑带宽 1284-1323GB/s 接近 HBM 峰值，访存已饱和

Qwen 据此返回 `choice=null`。逻辑带宽由数据量和时延估算，单看这个数值，无法判断计算当前块时，下一块数据是否已经开始搬运。

**GLM 检查了搬运发生的时机。** 原版已经有两个输入槽，却要到下一轮循环才发起下一次搬运。GLM 复用空槽，调整了操作顺序。

```text
原版    搬入第 1 块 → 计算第 1 块 → 搬入第 2 块 → 计算第 2 块
GLM     搬入第 1 块 → 发起第 2 块搬运 → 计算第 1 块 → 取出第 2 块
```

这样，搬入下一块和计算当前块有机会同时进行。**五例时延都下降了**，其中用例 6 从 304.29 降至 296.91 μs。实测支持这一改法，具体重叠了多少时间仍需流水数据确认。

[GLM](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/DynamicQuant/attempts/0/trajectory/planning.jsonl#L4) · [Qwen](../runs/ascendc/qwen-rsi-v1/generation_000/operators/DynamicQuant/attempts/0/trajectory/planning.jsonl#L4) · [真机结果](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/DynamicQuant/attempts/0/reflection.json)

## 3. CrossEntropyLoss · 256 行是上限，实际每核有多少行？

> **Qwen**　bs=256 行饱和 UB 容量，48 核并行度饱和

用例 4 共 8,192 行，分给 48 个核，每核最多处理 `⌈8192 ÷ 48⌉ = 171` 行。即使不考虑片上缓冲区（UB）的容量，单核也凑不出 256 行。Qwen 用代码中的上限代替了实际工作量。

**GLM 改的是缓冲区分配。** 原版输入和标签各有一个槽，当前批算完并释放后，下一批才能使用。GLM 将两条队列各改为双槽，重新计算每批能放多少行，以便提前搬入下一批。

| 真机用例 | 原版 | GLM | 时延变化 |
|---|---:|---:|---:|
| 用例 4 | 550.18 μs | 482.34 μs | 下降 12.33% |
| 用例 5 | 264.01 μs | 272.43 μs | 上升 3.19% |

用例 5 的每批行数从 2 降到 1，循环次数随之增加，可能抵消部分预取收益。**五例整体下降 3.34%，但双槽也有代价。** 只看用例 4 会高估收益。

[GLM](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/CrossEntropyLoss/attempts/0/trajectory/planning.jsonl#L4) · [Qwen](../runs/ascendc/qwen-rsi-v1/generation_000/operators/CrossEntropyLoss/attempts/0/trajectory/planning.jsonl#L4) · [真机结果](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/CrossEntropyLoss/attempts/0/reflection.json)

## 4. GQA · 每批 1 行还是 40 行，为什么影响优化决策？

> **Qwen**　R 受 UB 容量限制，case 4 中 R=1 已为上限，无法增大

这里的 `R` 是 Softmax 每批处理的行数。用例 4 每个输入槽有 20,480 字节，每行 256 个 BF16 元素，每个元素 2 字节。代入源码公式，**每批能放 20,480 ÷ (256 × 2) = 40 行**。`R=1` 是容量不足一行时的保底值。

**GLM 发现了同一批内重复发生的等待。** 原版每行都复用同一个位置保存行和，因此每算完一行就要等待并读回结果。GLM 给每行留出 32 字节，40 行共占 1,280 字节，等整批算完再统一读回。

在用例 4 的这条路径上，等待从 **每批 40 次降到 1 次**，时延从 311.11 降至 303.39 μs。若按每批只有 1 行推理，就看不到合并等待的机会。需要先读取行最大值的分支仍保留逐行等待。

[GLM](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/GQA/attempts/0/trajectory/planning.jsonl#L4) · [Qwen](../runs/ascendc/qwen-rsi-v1/generation_000/operators/GQA/attempts/0/trajectory/planning.jsonl#L4) · [真机结果](../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/GQA/attempts/0/reflection.json)

## 下一轮优先改什么？

1. **规划时复算关键数字。** 当模型以“已到上限”为由放弃方案时，列出用例、公式和实际值。尤其要区分代码上限、保底值和实际批量。
2. **检查还能否减少等待。** 即使搬运字节数无法降低，也要核对下一块何时搬入、结果何时必须读回。
3. **实施时识别重复查询。** 对比命令和返回内容。连续拿到相同结果时，要求说明缺少哪条信息，再决定修改代码、换验证方法或报告阻塞。

**对照范围**　只比较首代首轮。11 题中另外 7 题，GLM 有 5 题未达时延要求、2 题精度失败。两组均使用 CANNBot 和 Claude Code，推理配置不同，Qwen 关闭了思考模式。本文选取 GLM 通过验收的四题解释具体差异，不能据此推断两款模型的总体能力。
