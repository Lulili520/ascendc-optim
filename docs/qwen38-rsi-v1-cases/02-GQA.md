# GQA｜都看到了 Softmax 热点，谁找到了可以减少的等待？

**GLM-5.4 把逐行等待改为按块等待，五例时延下降 1.92%。Qwen3.8 认为缺少硬件计数器，返回空策略。**

## 两边读到的热点相同

用例 4 耗时 311.11 μs，其中 Softmax 占约 59%。这个比例指出了最耗时的函数，却没有直接说明函数慢在哪里。

| 首轮决策 | GLM-5.4 | Qwen3.8-27B |
|---|---|---|
| 继续追查 | 每行求和后，代码都要等待前面的操作完成，再读回结果 | 能否一次多处理几行，减少数据搬运次数 |
| 输出原文节选 | “每行PIPE_ALL改为每tile一次” | “softmax R 在 case 4 已为 UB 上限” |
| 行动 | 给每行的求和结果分配独立位置，整块求和后再统一等待、读回 | 认为片上空间限制了批量，又排除了数据重排和矩阵分块调整，未提交改动 |

## 为什么结果不同

Qwen 把关注点放在**一批能放多少行**。GLM 检查的是**同一批数据要停下来等多少次**。即使无法增加每批行数，后一个问题仍有优化空间。

例如，一块含 40 行时，在允许合并的分支中，原来这处同步执行 40 次，改后执行 1 次。GLM 为每行预留 32 字节存放求和结果，并保留需要逐行处理的分支。这是源码中的同步次数变化，不能直接换算成 40 倍提速。

**首轮验收**　GLM 预测五例都更快，实测三例提速、两例变慢。用例 4 从 311.11 降至 303.39 μs，用例 13 从 72.14 增至 73.94 μs。五例精度通过，单例退化均未超过 5%，时延几何平均值从 **123.44 降至 121.08 μs**，控制器采纳。

---

**对照范围**　首代第 1 轮。两组均使用 Claude Code，已核对源码、任务提示、五例基线和瓶颈输入，均无历史反馈。推理配置不同。本例只解释当轮决策，Qwen 无候选时延可供比较。

**本机证据**　[GLM 输出](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/GQA/attempts/0/optimization_runs/planning.answer.txt) · [Qwen 输出](../../runs/ascendc/qwen-rsi-v1/generation_000/operators/GQA/attempts/0/optimization_runs/planning.answer.txt) · [GLM 实施](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/GQA/attempts/0/trajectory/implementation.jsonl) · [GLM 实测](../../../ascendc-optim-cannbot/runs/ascendc/cannbot-rsi-v3/generation_000/operators/GQA/attempts/0/reflection.json) · [Qwen 空策略记录](../../runs/ascendc/qwen-rsi-v1/generation_000/operators/GQA/attempts/0/reflection.json)
