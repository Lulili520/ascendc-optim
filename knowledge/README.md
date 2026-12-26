# AscendC 算子知识库 3.0

面向 CANNBench v2.1.1、Ascend910B2C 和 CANN 9.0。先查[算子索引](semantics/operators.json)，从对应题目的输出约束和算法专题开始。具体设备资源以本次探测为准。

## 按问题查找

| 问题 | 入口 |
|---|---|
| 结果必须满足什么条件？ | [各算子语义](semantics/operators.json) · [数值边界](semantics/numerics.md) · [接口一致性](api/abi.md) |
| 目标芯片支持吗？ | [产品兼容性](hardware/dav-2201/compatibility.md) · [对齐和流水](hardware/dav-2201/architecture-knowledge.md) · [SDK 核验](api/sdk-check.md) |
| 指令怎样用？ | [搬运](api/transfer.md) · [向量](api/vector.md) · [队列](api/queue.md) |
| 工作怎样分配？ | [分块](optimization/tiling.md) · [片上驻留](optimization/residency.md) · [缓冲区生命周期](optimization/lifetime.md) |
| 如何选择机制？ | [六个领域与十五种机制](optimization/taxonomy.json) · [关键路径与资源竞争](optimization/contention.md) |
| 收益如何判断？ | [成本模型](performance/cost-model.md) · [瓶颈诊断](performance/bottleneck.md) |
| 出错先查什么？ | [编译与运行诊断](diagnosis/implementation-diagnosis.md) |

## 按计算方式选择算法

| 类别 | 专题 |
|---|---|
| 基础计算 | [逐元素与广播](algorithm/elementwise.md) · [归约](algorithm/reduction.md) · [前缀扫描](algorithm/prefix-scan.md) · [归一化](algorithm/norm-softmax.md) |
| 矩阵和局部窗口 | [矩阵乘](algorithm/cube.md) · [卷积](algorithm/convolution.md) · [窗口与池化](algorithm/window-pooling.md) · [量化](algorithm/quantization.md) |
| 序列模型 | [注意力](algorithm/attention.md) · [KV 缓存](algorithm/kv-cache.md) · [状态递推](algorithm/sequence.md) · [专家路由](algorithm/moe.md) |
| 数据组织 | [布局](algorithm/layout.md) · [索引](algorithm/indexing.md) · [稀疏块](algorithm/sparse.md) · [查表](algorithm/embedding.md) · [排序与去重](algorithm/sorting.md) |
| 视觉和组合计算 | [图像采样](algorithm/image.md) · [目标检测](algorithm/detection.md) · [融合](algorithm/fusion.md) · [张量程序](algorithm/interpreter.md) |

## 加载与更新

[清单](manifest.json) 将模块分为必须核对的约束、可选方法和诊断假设。[官方资料](sources.json) 标明接口版本。跨版本资料只用于所述范围。算子索引里的题目路径用于追溯，不能扩展 Agent 的文件访问范围。

规划按算子选专题，再从源码补充队列和矩阵接口。未知算子使用源码识别。实施增加 SDK 核验，编译修复再加入诊断。实验经验在 [memory](../memory/README.md) 独立发布。修订与验证见[知识维护说明](../docs/knowledge.md)。
