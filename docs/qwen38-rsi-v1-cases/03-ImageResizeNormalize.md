# ImageResizeNormalize｜都发现只用了一个核，为什么只有 GLM 交付了代码？

**GLM-5.4 先做多核分工，五例加速 33.86 倍。Qwen3.8 也选了多核方案，但在查询向量接口时超时，未交付候选代码。**

## 从策略到代码，差异在哪里

双方都发现设备有 48 个向量计算核，原版只启动了一个。GLM 把向量化留待后续验证，Qwen 将它纳入首轮，增加了要核对的接口和缓冲区。

| 首轮轨迹 | GLM-5.4 | Qwen3.8-27B |
|---|---|---|
| 策略范围 | 按核分配输出行和输入校验区间，保留插值、归一化和舍入方式 | 同时改多核分工、批量搬运、向量插值和归一化 |
| 修改清单 | 列出分块计算、核内处理、三种数据类型的启动入口，共 5 处 | 只列出核内处理和 float 启动入口，遗漏 half 和 bfloat16 两个独立入口 |
| 实施行为 | 第 20～24 次工具调用连续执行 5 次编辑，覆盖清单，随后检查差异 | 69 次 Bash 调用中，最后 43 次交替查看同一 SDK 头文件的两段内容 |
| 交付结果 | 完成修改，五例均通过精度检查且提速 | 达到 30 分钟超时，子版 Kernel 文件与父版相同 |

## 为什么结果不同

**GLM 的任务可以直接分解成五处编辑。** 以用例 6 为例，256 行按每核最多 6 行分配，启动 43 个核。仅调整分工就能检验单核串行是否限制性能。

**Qwen 的实施停在接口查询。** 它反复读取同一文件的第 40～110 行和第 480～560 行，直到超时。方案中还存在独立的计算错误。用例 14 输出形状为 `[1, 8, 256, 320]`，应有 2,048 行，Qwen 写成了 20,480 行。按 48 核分配，每核最多应为 43 行，模型算成了 427 行。

**首轮验收**　GLM 五例时延几何平均值从 **11,628.08 降至 343.41 μs**。轨迹能确认 Qwen 重复查询并超时，无法证明行数误算直接导致循环，也无法判断其向量化方案实施后会有多快。

---

**对照范围**　首代第 1 轮。两组均使用 Claude Code，已核对源码、任务提示、五例基线和瓶颈输入，均无历史反馈。推理配置不同。本例只解释当轮决策，Qwen 无候选时延可供比较。

**本机证据**　[GLM 输出](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/optimization_runs/planning.answer.txt) · [Qwen 输出](../../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/optimization_runs/planning.answer.txt) · [GLM 实施](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl) · [GLM 实测](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/ImageResizeNormalize/attempts/0/reflection.json) · [Qwen 实施](../../runs/ascendc/qwen-rsi-v1/generation_000/operators/ImageResizeNormalize/attempts/0/trajectory/implementation.jsonl)
