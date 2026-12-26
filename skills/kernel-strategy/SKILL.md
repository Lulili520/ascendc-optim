---
name: kernel-strategy
description: 为 CANNBench OpenRSI 的 planning 阶段分析 AscendC Direct Launch 源码，生成一份可验证的优化策略，或在缺少可实施改进时返回空策略。
---

# 规划一轮算子优化

读取阶段输入及[源码策略方法](references/source-strategy-method.md)。输入中的 `host_files`、`kernel_files`、`device`、`op` 和 `cannbench` 是本轮事实来源。只读父版本，只有既有 `op_kernel/` 源码中的实际修改点可列为 targets。

1. 先用 bottleneck 概览和逐例统计确定待解释现象，检查置信程度、反例及缺失证据。报告只用于提出问题，须回到源码验证。逐条恢复从插件入口到输出写回的路径。用 `public_shapes` 检查动态形状、类型和属性，用 `local_case` 对应输入核算完整工作量。不能按公开用例特判。
2. 先确定数学主体、独立输出和跨 tile 状态。按方法文件完成八项审计和全类别扫描。核对 `knowledge_contract` 中的通用条目与架构约束，来源链接仅供溯源。缺少契约的发现标记为 unresolved，继续检查其他路径。
3. 若有 `replan_feedback`，排除已被直接证据否定的设计。用 `memory_context` 的复核问题检查假设，所有修改仍需当前源码、容量和工作量证明。参考控制器核验过的 `performance_context`，对照初版、最佳版和历史尝试的逐例收益与退化，识别超限原因。禁止自行读取历史实验、其他算子、Golden、构建配置或校验器源码，禁止递归搜索 SDK。
4. 读取[策略协议](references/proposal.md)。对照 search 的退化例、预测偏差与已测组合，比较可行方向。只选择一个主假设，关联修改共享统一资源与同步设计。不能证明收益路径时保留空选择和下一项复核条件。
5. 在 output 写 proposal.json。非空时在 planning_output 写 planning.json。执行 validation_commands 中的校验，格式或引用错误最多复检三次。控制器生成兼容文件。禁止修改源码或运行设备验证。
