# DynamicQuant｜已有两个缓冲槽，为什么还要等？

**GLM-5.4 改了搬入数据的时机，五例时延下降 2.60%。Qwen3.8 排除了三种改法后返回空策略，没进入实施。**

## 同一段代码，两种判断

原版在双槽路径上已经为两块输入预留了空间，却要等当前块算完，才开始搬下一块。增加缓冲容量和提前发起搬运，是两个可分别检查的方向。

| 首轮决策 | GLM-5.4 | Qwen3.8-27B |
|---|---|---|
| 依据 | 源码中第二个输入槽已经分配，下一次搬运却写在下一轮循环开头 | 用例 3、4、6 的逻辑带宽较高，片上缓冲区剩余空间有限 |
| 输出原文节选 | “第二槽已付出容量却未产生重叠” | “接近 HBM 峰值，访存已饱和” |
| 行动 | 取出当前块后，先把下一块的搬运请求发给另一个槽，再计算当前块 | 评估了增大分块、删除第二次类型转换、减少核数，均未选用 |

## 为什么结果不同

Qwen 用容量和带宽排除了它列出的候选，却没有检查**搬运与计算之间的等待能否缩短**。逻辑带宽只反映数据量与耗时的关系，无法证明两项工作已充分重叠。

GLM 的改法不增加输入缓冲。在双槽路径，搬下一块和算当前块有机会同时进行。在单槽路径，仍按原顺序执行。GLM 预测用例 3、4 提速，两例实测分别从 39.20 降至 38.04 μs、从 156.57 降至 152.49 μs。

**首轮验收**　五例精度通过，时延几何平均值从 **47.62 降至 46.38 μs**，控制器采纳。实测支持这次代码改动，缺少流水计数器，无法量化其中有多少收益来自搬运与计算重叠。

---

**对照范围**　首代第 1 轮。两组均使用 Claude Code，已核对源码、任务提示、五例基线和瓶颈输入，均无历史反馈。推理配置不同。本例只解释当轮决策，Qwen 无候选时延可供比较。

**本机证据**　[GLM 输出](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/DynamicQuant/attempts/0/optimization_runs/planning.answer.txt) · [Qwen 输出](../../runs/ascendc/qwen-rsi-v1/generation_000/operators/DynamicQuant/attempts/0/optimization_runs/planning.answer.txt) · [GLM 实施](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/DynamicQuant/attempts/0/trajectory/implementation.jsonl) · [GLM 实测](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/DynamicQuant/attempts/0/reflection.json) · [Qwen 空策略记录](../../runs/ascendc/qwen-rsi-v1/generation_000/operators/DynamicQuant/attempts/0/reflection.json)
