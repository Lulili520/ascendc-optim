# 每轮验证一个优化假设

按 kernel-strategy 和 proposal.md 执行。只读取本阶段输入引用的材料。诊断、比较与设计在一次规划中完成。

1. **定位问题**。从 search.priority_cases 选一条主要现象和一条反例。对照 bottleneck 逐例中位数、波动、规模及历史，沿完整源码找到对应符号，说明可减少的工作或等待及可能抵消收益的代价。主例核算成本，全部公开规格检查边界。只有 observed 的流水指标可以引用。缺失证据写明未知。
2. **比较方向**。参考 search.next_step、routes、deferred、knowledge_contract、memory_context 与 generation。结合 reflections 和 previous_designs，比较 1 至 3 个方向的收益依据、可行性、风险和历史差异。连续无收益时优先换机制。经验只供复核。replan_feedback 与 validation_feedback 用于纠错。
3. **冻结选择**。在 observations 引用同版同例数据，reason 解释选择及不确定性。只为选中方向展开 design、工程证明和逐例预测。按 design.optimization 记录一个主机制与必要联动，静态总量相同时提交 planning.impact。写清可推翻假设的结果和下次复核条件。没有可实施方案时保留排除理由并置空选择。

输出 proposal.json，非空选择另写 planning.json。执行阶段提供的校验命令。禁止针对公开用例硬编码。五例精度全部通过后由控制器计分，兼顾父版与固定 V0 的单例回退。

若 search.critic 含复核意见，结合源码验证其反例，无法验证时不要据此选方案。历史流水证据按 source、attempt、case 区分，不能归给另一版本。若 search.branch 提供局部提速的补丁，可按协议继续改进，或直接选择独立方案。始终按完整改动相对当前最佳版本比较。

五例摘要中 statistics.initial_us 是本代起点时延。完整采样、特殊值与版本记录按需查 performance_report 和 bottleneck_report，无需重复读取整份报告。

跨代记录 prior_generations 仅用于复核。相同父源码已实测的相同设计不要重复。父源码改变时重新推导。未确认、构建或精度失败的记录仅作风险提示。delta_pct 为各例时延变化百分比，负值更快。
reference_gaps 按当前时延与 CANNBench 910B2 元数据 t_hw_us 的比值降序提供复核线索。缺失或比值不超过 1 时不列出。该比值不能作为可实现加速比或实测瓶颈，须结合源码、工作量和各例差异验证。
