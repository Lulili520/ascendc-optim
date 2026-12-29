# OpenRSI 算子实验设计 v2

> 仅供复核历史实验。当前协议见 [V3 实验设计](design.md)。

每轮回答三个问题。哪些开销有直接证据？选哪个改动才能区分不同解释？什么结果会让我们放弃它？

## 一轮如何推进

| 阶段 | 决策依据 | 留下的记录 |
|---|---|---|
| 核验父版本 | 源码、设备、形状、协议和五次原始测量 | performance_context.json |
| 瓶颈分析 | 逐例时延、波动、规模、历史、硬件与反例 | [bottleneck.json](bottleneck.md) |
| 排列复核顺序 | 超限次数、预测偏差、父版时延以及已实测组合的表现 | planning.input.json 中的 search |
| 比较机制 | 每个方向的收益路径、代价及完整性约束 | proposal.json |
| 冻结设计 | 一个主假设及必要关联改动，列明数学、资源、同步证明 | planning.json、experiment.json |
| 实施 | 保持源码边界，预查同类错误，拒绝重复源码 | implementation.json |
| 验证 | 同源精度、五例时延、最大单例回退 | evidence/、reflection.json |
| 更新 | 用有证据的结果更新最佳版本并保留反证 | accepted/、下一轮 search |

模型只交付 proposal.json 与非空设计的 planning.json。控制器将结构化证据、前后差异与约束投影到原有设备接口，自动生成 strategy.json 与 prediction.json。策略仍须通过静态校验。控制器对提案计算内容摘要，代末复核提案、预测、测量与结论的一致性。字段见[策略协议](../../skills/kernel-strategy/references/proposal.md)。

## 在有限预算中探索

每轮保留 1 至 3 个待比较的方向。先检查同例回退与预测不符，再比较历史上整组改动的采纳率、超限率和相对各自父版的几何平均加速比。展示样本数，避免把组合收益归给某个单独动作。候选安全性和设备验收仍由硬性规则决定。

连续两轮未采纳时，提示比较替代方向。search.deferred 最多带入三个尚未选中的机制，需用当前源码重新检查。没有可实施改动时 choice 为 null，仍保留观察、排除理由和下一项复核条件。同一父版本上的重复设计可在实施前发现。代际任务还会在设备提交前拦截与起点或本次已测结果指纹完全相同的源码。

每轮用全部既有反思统计优先级，模型输入保留最近六次反思摘要与精简的逐例历史。原始数据完整归档。一个算子的经验不会直接进入本代其他算子的上下文。

## 观察和计分隔离

默认只读取已核验的官方采样，提取 Kernel 耗时占比、调用数、block 数、耗时波动与父子采样范围是否交叠。极差与范围交叠不是统计显著性检验。官方组件的 AiCoreNone 未采集流水计数器。

代际实验可选 `--diagnostics`。每算子对首个成功计时的候选，选父版本时延最大的代表例，在该卡正式计时完成后额外执行一次 PipeUtilization。复用精度输入和动态库，共用设备锁。原始文件位于设备工作区 diagnostic/kernel_details.csv，回执保留摘要与原始 CSV。校验源码、测量身份、用例和全部五份计时记录的 Kernel 名称、Block 数及引擎序列。只有匹配且有可识别计数器时才展示 observed。缺失、采集失败或不匹配均不得补零。该诊断仅描述该候选和该形状，没有父版同口径计数器时不能声称流水利用率提高。

时延验收固定使用官方五次调用各自的全部 Kernel 总时长中位数。五例配对加速比几何平均严格大于 1，且无单例时延增幅超过 5% 才采纳。诊断时长不进入该公式。

## 经验与 Agent 评估

本算子内，已识别的 LocalTensor 索引、lambda 参数、实施记录和流水证明错误转成复核提示。新错误保留直接诊断。代末按算子族汇总相同错误特征，由两个不同算子支持且没有冲突的提示可进入候选记忆。存在冲突时暂停该提示。校验器不会被模型直接改写。

每代按 60 个算子各 10 轮核算。空策略计轮，编译修复单列。代末报告空策略比例、有实测的轮次比例、已测候选接受率、预测命中率、重复错误、改善算子数和每轮 Token 用量。下一代报告相对于上一代的差值。保持原有整代接受条件。源码继承影响收益，代际结果不能单独证明 Agent 贡献。

## 版本和验证

新实验使用独立输出目录和新版运行包。原实验控制器及知识指纹保持原样。预览不启动优化或采集。

```bash
./cannbench.sh generations --dry-run --cycles 1 --diagnostics
```

旧批次停止时已经过真机评测的 20 份方案在临时目录中重组为新格式，通过原有静态检查，保留原始工作量证明和修改目标。新补充的备选方向和反证仅用于格式演示，不能视作旧实验预注册。新版搜索效果、额外采集成本和计数器可用性仍需后续真机评估。

## 官方资料

- [昇腾社区的流水优化说明](https://www.hiascend.com/developer/techArticles/20240819-1)讨论双缓冲适用条件及小输入代价。
- [MindStudio 的算子分析说明](https://www.hiascend.com/en-sg/document/detail/en/mindstudio/2610/visualization_tool/MindStudioInsight/docs/en/user_guide/system_tuning.md)说明性能数据与采集选项的关系。
- [TorchNPU ProfilerLevel](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu-profiler/torch_npu-profiler-ProfilerLevel.md)给出性能采集级别。远端以实际安装的接口为准。
