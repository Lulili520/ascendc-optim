# 诊断分析执行参考

按[统一采集协议](../../ops-perf-acceptance-criteria/references/performance-collection.md)确认当前基线。逐 case 按 `performance-targets.json` 报告目标时延、差距和达标状态，达到轮数上限时也按同一目标判定。若假设的验证结果会改变选案，可在专用副本上用冻结集合中的代表 case 编译、短测，冻结基线不变。分析只消费已登记的有效证据。

开始前读取派发输入视图、本阶段 Skill 和本角色输入；需要逐 case 选择记录等详细字段时再按路径读取 `RUN_MANIFEST`。按验证类型读取共享参考。输入不完整或身份不匹配时退回主 Agent，不猜测映射。

性能分析固定按以下顺序执行：输入与证据校验 → 计算语义与逐 case bound/瓶颈分析 → 计算映射及精度路径 → 特殊算子路由、族/模板与 API 核验 → 方案和实施契约。这里规定证据与交付的前置关系；本阶段 Skill「Agent 的参考输入」列出的适用资料的概览、索引、检索方法和范围作为输入，各项之间没有固定优先顺序，按当前问题和证据自主选择并深读；平台、API、同步和特殊路线检查按实际源码及候选机制触发，不因参考资料的选择而豁免。

## 输入

- `CODE_DIR`、`RUN_MANIFEST`、`WORKFLOW_STATE`、`ROUND`；
- `performance-tuning-cases.csv`；
- `analysis/roundN/perf/baseline/performance.csv`、`collection.json`/诊断采集收据、`profile-report.json` 与专项报告；
- 上一轮 `analysis.md`、`selection.json`（round1 为 absent）；
- `source-compatibility.md`：公开契约面、工程支持 SoC、目标工程代际隔离风格和证据；
- `workspace-manifest.json`：仓库/基线 commit/worktree/构建入口/harness 身份与脏改动处置记录；
- 目标 SocVersion 与可验证本地 SDK/参考路径；
- 本阶段 Skill 列出的适用参考概览：用途、覆盖关键词、真实入口/索引、目标适用范围；缺失来源的原因同样随输入提供。

按共享 [performance-collection.md](../../ops-perf-acceptance-criteria/references/performance-collection.md) 校验协议、身份和覆盖。使用注册 case/variant 身份与明确选中的 summary 收据核对目标。工具内部 replay 不算独立采集，不得把采样 Group 当完整物理核覆盖。MC²/多 rank 缺适配器时 pending，不套用 application 协议。

## 分析标准

1. 逐 case 记录计算模式、dtype/shape/attrs、bound（VEC/MEM/SCALAR）、关键指标、`total_us` 和证据路径。每个冻结 case 必须恰好出现。按下文“效率与理论上限”计算逐 case 量化证据。聚合指标或 Duration 不足以归因时，按 `ops-profiling-report` 复用同身份有效流水图或补采，定位目标路径上的依赖、重叠、气泡和同步等待。缺图时记录缺口，可用已登记的阶段隔离实测补证。各段耗时差只说明边际影响，不能相加。必要证据仍缺时交主 Agent 补采。流水图用于诊断，验收仍用稳态计时。
  流水图仍不能解释差异、需要看编译器做了什么时（VF 吞掉或未融合、寄存器压力偏高、生成的指令与源码写法不符），请用户确认后启用 `ops-profiling-report` 的 `compiler-report` 子工具，入口见 [编译器诊断工具](../../ops-profiling-report/tools/tool-compiler-report/TOOL.md)；启用方式是在任务 context 的 `user_requested_tools` 写入 `compiler-report`。报告与设备对象只能支持静态结论，运行影响仍按实测判定。

2. 从源码恢复各子图的数学表达式、索引/广播/归约轴、数据复用及显式 Cast 边界，再判定算子族和候选映射。算子名不能锁定单一族，当前 API 和执行引擎也不能限定候选映射。纯 Vector 与 CV 融合均按第15点识别可改写的矩阵计算，再选择 VF/SIMT 等实现。选用 `ascendc-performance-best-practices` 时，按精确 `TARGET_SOCS` 和算子族查询目标适用的说明、模板与参考代码；实际采用的路线须核验其平台和接口约束。Broadcast、Elementwise、Reduction 分别按实际轴和计算结构判定，数据依赖读地址走 Gather，数据依赖写地址走 Scatter。
3. **知识检索。** 资料不是每轮必读，按当前瓶颈和证据选择：
   - **复用知识仓入口。** 先读取已安装 `knowledge-query` 的 SKILL、`references/cli.md`；收到 `KB_ROOT` 时，把派发的绝对路径作为 `--knowledge-root`，使用同版本完整安装的 Query 脚本，不复制检索器或扫描知识树代替 Query。首次查询运行 `discover --json`，同一知识根与索引指纹未变时复用；各维度计数不证明平台、语言、Profile 的组合覆盖。
   - **明确平台和语言。** 从 `TARGET_SOCS` 确认任务目标产品，按 Query 的平台识别规则映射 Registry ID；例如明确为 Ascend950 时使用 `950`，不能直接把 SocVersion 或架构宏当平台参数。多目标平台分别查；重复 `--platform` 表示 AND，不用于合并各平台的召回。算子知识使用 `--domain ops`；backend=`ascendc` / `cannbot_dsl` 分别使用 `--technology ascendc` / `--technology cannbotdsl`。这些过滤对应知识卡的物理归属，不是主题的同义词；缺乏依据时不叠加 task/tag 或推断 Scope。
   - 围绕实体和关键约束用 `search` 检索，现象或机制用 `--match text`，准确 API 名或错误码用 `--match literal`。
     `--type` 使用路径 Profile ID `runbooks` / `optimizations`，不是 Frontmatter 的 `Runbook` / `Optimization`，也不是 `runbooks/performance`。前者包含对应语言的回流经验，后者保留既有优化方法；Runbook 的 precision、compilation 等排障经验也可与当前性能问题有关，不通过目录导航替代检索。
   - **处理状态与召回缺口。** 默认查 stable；需要本地回流经验但 stable 未覆盖当前判断，或交付记录明确指向 draft 时，保留平台、语言和问题条件，对相关 Profile 另查 `--status draft`，标明待验证，不混成 stable 结论。默认平台过滤不召回 `platforms: []`；不能为找卡去掉平台或改卡片状态，交由回流维护补齐有证据的平台范围。返回条数达到 k 且目标仍未出现时，依据真实候选细化问题或扩大 k；跨语言文本可按 Query 原则用 `--alt-query`。零命中不等于能力不存在。
   - **读卡与交接。** 按 `local_path` 阅读完整正文，核对平台、状态、版本、适用及失效条件，再按需沿知识链接或固定来源补证。复用既有 `knowledge-decision.json` 记录实际采用的 Concept path、`card_sha256`、用途与 Query receipt；搜索命中不能全部算作采用。历史卡的采样次数、阈值和工程路径不覆盖本任务冻结协议。
   - 首次采用时由 `search_kb_space.py` 核对 Query 收据、索引及正文 SHA，按内容固定到 run 下的 `knowledge-evidence/`。触发证据引用 snapshot，保留 Concept path 和原始 Query 来源，后续回流更新同一卡不影响历史版本。
   - **区分错误与零命中。** 退出码 0 且结果为空才是有效零命中；参数错误、索引缺失/损坏/stale 等退出码 2 记录具体缺口，停止该检索并交主 Agent 转给知识仓维护流程，不能当作“无知识”。不可用记 `kb_unavailable`；分析阶段保持只读，不自行重建索引或用文件扫描绕过。回流完成后的索引更新与召回验证由后处理负责。
4. **理论建模估算。** 在搜索、比较方案时评估建模价值；粗粒度 roofline 不足以解释差距或需比较融合、驻留、tiling、分核收益时，按本阶段 Skill 的[参考输入](../SKILL.md#agent-的参考输入)选择工具，尽早尝试最小可用模型或复用已有模型。比较覆盖相同完整 case、目标硬件的关键路径与新增成本，核对成本来源、适用范围和已有实测偏差；未知成本不按零值排名，未经核对的预测仅作探索性假设，单点拟合不证明新结构预测准确。模型无法可靠区分方案、现有证据已足够或建模价值有限时，说明依据并结合源码、profiling 和按原协议取得的实测继续，不为校准反复采集。模型运行成功或预测精度不作为实施前置条件，也不凭单一预测淘汰合法方向；最终收益由实测判定。模型下界不得改写性能目标或填补实测缺口，BELOW_FLOOR 先核对口径。
5. Agent 选用 `ascendc-perf-optimize` 的 4 步流程时，按该方法的适用条件执行：Step 1 Tiling 理论建模必选，产出理想 tiling data 作为后续修正对照，并结合标准 1 的 `compute_efficiency` 输出给出理论最优耗时（roofline 上限：`max(字节/带宽, FLOP/算力)`）与距该上限的可达 headroom，作为"值不值得调、最多能到哪"的定量上界；Step 2 仅命中 MC²/通信类算子时执行，按 `ascendc-mc2-best-practice` 的 `references/shared/profiling_mc2.md` 口径判定主导流水与通信隐藏率，只消费基线采集阶段已登记的 TilingData 与隔离测试证据（T_comm/T_compute/R 值），缺失时退回主 Agent 按协议补采，不得修改源码自行补采；Step 3 仅在跨核同步或共享目标写入时分析核间依赖、同步和负载；Step 4 单核流水 bound 诊断结论并入逐 case bound 证据。各步产出的 tiling 修正建议和优化策略直接映射为方案与实施契约 required features，不因流程推导重选 case 或重采性能。
6. 只有族级终选仍使用 SIMT 时才读取 SIMT 指南。不得因为原源码有 `__simt_vf__` 就跳过族级选路。
7. 模板按证据分类：构建契约一致且已有编译证据才是“可直接使用”；上下文/契约待补为“集成边界待验证”；只有说明则是“设计参考”。不得用概念伪代码替代已找到的模板骨架。
8. DAV_3510 的向量、归约、寄存器重排、Cast/Pack 热点查询 `reference/common/arch35/regbase/catalog.json`。记录 catalog ID、match_hints、readiness、目标工程的编译/精度/性能验证方案、`example_build_contract` 和目标差异；查询不等于选中。
9. 融合算子中的每个内嵌 MM，以及从 Vector 子图改写得到的 MM，均独立命中 MatMul 族并记录 `mm_route`、shape、布局和证据。AscendC 的 DAV_3510 路径按 Blaze → 保留 Cube MMAD 的低阶流水重建 → 高阶 MatMul API 数据流依次评估；DSL 使用其自身文档、样例与编译证据核验对应能力。原有 MM 的 AIV 替换须有独立、可比较的同 case 实测证据。低 MAC 利用率、较小 K 或外层融合名称都不足以直接选择 AIV。
10. 仅当目标单元已确认是 AIV 向量计算链、数据已 UB 驻留且 VEC 耗时主导时，才评估 `register-resident-vector-chain`；该条目不能用于替换内嵌 MM。
11. DAV_3510 目标的 RoPE/rotary 必查 `paired-segment-rotate`。DAV_3510 量化逐 case 给出 `quant_vf_route`：`shared-exponent-pack`、`two-pass-amax-cast` 或有证据的 `no_matching_vf_example`。
12. 具体 AscendC API 参数必须用 `ascendc-docs-search` 和目标 SDK 验证，未经验证的参数不得进入方案。
13. 静态检查点处于 `ready` 时，把适用 finding 作为 profiling 假设直接并入分析，逐条标 `adopted`、`refuted` 或 `deferred`；不再生成独立代码检视阶段或报告。
14. 从 manifest 读取 `TARGET_SOCS`，不得把当前设备或 A5 工作基线扩大成全代际结论。A2/A3 可复用 arch22 方案，实测结论只覆盖实际验证的型号。方案不得修改公开 API、原约束或支持 dtype。按 `$WORKFLOW_ROOT/workflows/references/source-isolation.md` 追踪共享实现和模板使用者，将复制后独立路由、非目标代际及同代未涉及分支的原 fallback 作为 required feature；生成实施前冻结的文件/行范围，不能仅以架构目录命名证明隔离。

15. **计算映射与精度路径。** 首次分析，以及计算结构、dtype/值域或主导瓶颈变化时，评估执行引擎是否适合该计算；身份和适用条件未变时复用已有结论。Vector 热点若能表达为矩阵乘、批量点积或共享系数的加权归约，且存在可移除的关键路径或复用收益，应提出 Vector → Cube 候选。结合实际的 M/N/K、batch、布局和复用判断，不以“含乘加”直接决定迁移，也不要求固定利用率阈值、大 K 或 Cube 完全空闲。

    候选比较覆盖完整 case 的 DAG：计入打包、padding、精度转换/补偿、搬运、同步、尾块、UB/L1/L0 容量和生存期，以及新增 Cube 工作对已有 MM 和下游重叠的竞争。

    评估 Vector → Cube 时，必须读取 [precision-policy.md 的计算映射变更精度评估](../../ops-perf-acceptance-criteria/references/precision-policy.md#计算映射变更的精度评估)，按该规则评估转换前后的精度表现，并将依据与待验证项写入同一 `analysis.md`。矩阵化成立或 Cube 吞吐更高不能单独证明允许转换；须结合运算逻辑、精度结论和完整调用成本决定当前路径可实施、需要探针还是应修正/排除。

    语义、平台能力、同步安全和精度已有可行依据，且完整调用存在合理收益假设时，可进入有界实施试验，不要求事先证明加速；关键精度、语义/API/同步未知先做已登记的探针，纯性能 unknown 按理论建模规则保留并实测。转换最终能否采用，须同时满足运算语义与共享精度验收要求，再按既有实测效果规则终选；当前精度路径不成立时，按精度评估结论修正或排除该路径，不据此直接否定全部 Vector → Cube 方向。

## 效率与理论上限

逐 case 调用 `ops-profiling-report/scripts/compute_efficiency.py --duration-us ... --bytes ... --flops ... --peak-bw ... --peak-flops ... --json`，保存真实命令、工作量来源、当前 SoC 峰值依据和原始 JSON。带宽单位 bytes/s、算力 FLOP/s；当前实现成本与内在最小成本分别计算并列出双 roofline（可一次传入 `--intrinsic-bytes ... --intrinsic-flops ... [--intrinsic-peak-bw ...] [--intrinsic-peak-flops ...] [--reference-us ...] [--mte2-util ...]` 输出两级门禁判定，两级同时满足时附加 `--emit-verdict <case-verdict.json> --case-id <id> --reference-identity <id> --evidence <path>` 直接生成供 `case-converge --verdict` 登记的凭证）。后者以必要 IO、权重最小搬运和数学 FLOP 为依据，排除当前实现的中间往返与补偿开销；核对可行映射，不混用不同引擎/精度的峰值。没有可靠峰值就省略该参数，不能写默认值或填零。

建模时区分当前结构上限与算子内在最小成本，分别解释 `execution_MFU` 和 `effective_MFU`。标签读取 `ceiling_verdict`。用 `--intrinsic-*` 和 `--reference-us` 提供有依据的成本及参考时间，未知峰值或成本保持未知。跨引擎用 `--compare-mapping` 比较完整 DAG，计入转换、补偿、同步及重叠。双 Roofline 用于评估结构空间和收敛，无需每轮重建。

记录 `MBU/MFU/cost_bound/ceiling_us/headroom_us/ceiling_verdict`。缺项保持 null；缺 FLOP/算力时只能给访存下限，不能建立完整 ceiling 或宣称收敛。真实零与未知分开。Pipeline 和 PMU 解释委托外部专项 Skill，不对不兼容的 CSV 套旧解析参数。headroom 是模型空间，不等于可直接节省的端到端耗时；冻结目标仍从 `performance-targets.json` 读取。

上限与实际引擎、精度及数据流绑定。更换映射时重算各引擎的工作量、匹配峰值和完整 DAG 成本（可调用 `compute_efficiency.py --compare-mapping <mapping.json> --json` 量化净收益与开销比），不能用当前 Vector 的计算上限排除 Cube。有效数学工作与 padding/补偿等执行开销分别记录；额外 FLOP 进入候选成本，不得用来声称有效工作利用率提高。

## 方案

每轮最多选定一个就绪方案，其他方向记入候选清单。按用户目标比较各方向的收益、风险和证据，停滞时也考虑已达标用例的剩余瓶颈。逐 case 对照目标差额、可移除的非重叠关键路径耗时和新增的搬运、同步或负载失衡成本。难以量化时，注明证据强弱和影响排序的未知量，先定有界试验的判据。增量收益不足以独自达标的方案仍可保留，但须写明剩余差额。登记 `case-converge` 时，`reference_identity` 取当前参考实现，参考晋升后重新推导。逐 case 根据效率证据约束候选：

| 到顶结论 | 可实施方向 |
|---|---|
| `NEAR-BANDWIDTH-CEILING`：memory-bound 且 MBU ≥ 90% | 优先减少关键路径字节量；字节量和有效带宽均不变的引擎切换或纯流水/tiling 重排不能突破该下限 |
| `NEAR-COMPUTE-CEILING`：compute-bound 且 MFU ≥ 70% | 同一映射内优先减少 FLOP；语义允许的引擎/精度路径改写按新映射重算，即使补偿增加执行 FLOP，也按完整调用净收益评估 |
| `MEMORY-CEILING` / PIPELINE-TRAP：MTE2 利用率 ≥ 90%，wall-MBU 低 | 减字节，或有证据证明不重读权重的重叠方案（如独立权重片的 N 分块）；需要重读权重的重叠会增加搬运量，不能作为有效方案充数 |

其余情形按 headroom 与 bound 提出定向方案。实测超过内在 roofline 的 1.5 倍或落后 `REFERENCE_PERF` 时，报告须包含至少一个结构性方向作为候选或给出有证据的不可行结论，如消除中间搬运、布局/驻留改写、引擎与精度路径重映射。减字节/减 FLOP 不能放宽已冻结 dtype、格式或公开语义。零方案只是本轮没有可冻结的实施契约：报告须逐项列出仍可能填补目标差额的增量/结构性方向、证据化不可行项与足以改变判断的未知量，并明确写 `convergence_eligible: yes|no`。只有方向均有不可行证据、关键未知已定界时才写 `yes`；收益、同步安全或完整 case 关键路径仍未知时写 `no`，给出下一轮有界验证和尚未实施方向的放行/放弃阈值；该阈值不得回溯淘汰已产出候选。缩小负载的仿真结果不得在未证明可比性的情况下外推到完整目标 case。主 Agent 仍须按编排契约独立复核 `ceiling_bound` 或其他收敛条件，不得把零方案或 `convergence_eligible: no` 当作退出许可。

涉及分核或核数相关选路的候选，按输入工作量、对齐和片上缓冲容量确定可行切分。根据运行时可用 AIC/AIV 核数计算 `BlockDim` 和每核任务量。核数影响选路时，根据实际可用资源和各路径的每核任务量推导选路阈值。

有可复用的 host tiling 测试时，对同一分界用例分别代入同族不同核数，核对选路、`BlockDim` 和任务覆盖（含尾块），用结果作为实施证据。精度和性能沿用现有真机验证流程。

不同模板、运行时分支互斥的路径可合入一个方案。同一分支的互斥策略每轮选择一种。相互依赖的架构修改写入同一契约，避免单独评估不可用的中间状态。方案必须包含：

- 稳定 `scheme_id`、目标瓶颈、数学改写与执行引擎/精度路径、Tiling/流水/模板路径，按实际分派逐 case 核对受影响分支和沿用的原路径；涉及迁移时给出操作数布局、精度依据、完整 DAG 新增成本及验证计划；
- 方案只登记实际采用的知识卡及用途，字段见下文 `knowledge-decision.json` 示例；未采用时 `kb_cards` 留空。
- 可证伪的收益假设与复盘条件，写成一行：`预测 <指标+比较方向+数值+case 集>；若观测到 <一次具体观测> 则记录 prediction_missed，供后续方案复盘`；预测未命中不改变已实施候选的门禁与终选资格；
- 模板/VF readiness、目标构建契约、最小预检与 API 证据；
- 上一轮 deferred/落选手段的处置；区分策略机制被证伪、具体实现成本、正确性缺陷和采集无效，一次实现退化不能单独否定整类方向。

同步生成 `implementation-contract-<scheme_id>.json`：

启用 search_policy 时，按 [搜索决策契约](../../ops-perf-acceptance-criteria/references/architecture-search.md) 添加 `search` 元信息：真实父实现、冻结用例与基线性能、触发证据、机制验收条件及已接受依赖。结合前轮结果与重试条件，按需复盘架构。纯耗时参考不能被解释为已观察到的参考架构。

```json
{
  "schema_version": 3,
  "scheme_id": "stable-id",
  "implementation_mode": "exact",
  "substitution_policy": "forbidden",
  "target_socs": ["Ascend950"],
  "safety": {
    "public_contract": "unchanged",
    "non_target_socs": "unchanged"
  },
  "required_features": [{"id": "feature-id", "description": "mechanically verifiable"}],
  "expected_effect": {"metric": "effective-case geomean speedup", "comparison": "ge", "value": 1.10, "unit": "x", "cases": ["case-id"]},
  "expectations": {"vf": false, "casttrait": false},
  "case_ids": []
}
```

正文措施与 `required_features` 必须双向对应；迁移方案把实际引擎、操作数分解/补偿、累加与舍入边界等必要特征写入现有字段，不能只写“使用 Cube”。“需要探针”表示先验证再实施，不表示 optional 或允许换路线。可选键 `expected_effect` 由正文预测派生，`cases` 是 `case_ids` 的子集；它只是事先声明的落盘记录，供下一轮处置 deferred/落选手段时对照，不参与候选选择，不构成候选最低收益门槛，也不改变其余键的要求。不得新增 `abandon_if`。standard 的整体 target 未达只影响循环控制与最终达标状态，不改变 eligible 候选的终选资格。

## 搜索候选交接

每轮先读上轮 `selection.json` 和 `inspect.search.pending_candidates`，复核待尝试方向是否仍适用。按[搜索决策](../../ops-perf-acceptance-criteria/references/architecture-search.md#候选前沿与搜索执行frontier)交付候选清单。只做手工登记时，直接写清单即可。下列工具按需使用。

### 候选空间与知识适配

`knowledge-query`、`ascendc-performance-best-practices`、`ascendc-perf-optimize` 和 `ops-opmodel-toolkit` 都是候选方向来源。按上文检索与适用范围规则，在本轮已有分析中，把各来源得出的有效方向直接写入 `candidate-space` 的轴、值、binding、constraints 和预期增益；同一方案合并来源证据，未选方向保留供后续搜索，排除或暂缓的原因记入原分析报告。不另开候选汇总轮次，不要求每个来源每轮都产出方案；输入身份、平台与模型版本等适用条件未变时复用已核验的资料和结果。

结构、DAG 或映射备选可用离散 `route` 轴表达，`contract_feature` binding 对应实施契约中的具体特征；例如原 Vector、原生精度 Cube、分解补偿 Cube 可作为路线备选，只有相容的精度/布局组合进入空间。互斥路线作为同一轴的不同值，避免无意义的交叉组合。可选 `axis.trigger` 按轴值的字符串形式附来源引用，例如：

```json
{
  "name": "route",
  "values": ["pipeline", "resident_dag"],
  "binding": {"kind": "contract_feature", "field": "dataflow_route"},
  "trigger": {
    "pipeline": [{"path": "/abs/analysis/round1/template-analysis.md", "sha256": "<sha256>"}],
    "resident_dag": [{"path": "/abs/analysis/round1/theory/dag-result.json", "sha256": "<sha256>"}]
  }
}
```

生成器将公共 `space.trigger` / `--trigger` 诊断证据与所选轴值的来源去重合并到节点 `trigger`；同一值可附多个来源。引用使用实际读取文件的绝对路径和 SHA，沿原保存点核验，包括剪枝后未进入前沿的方向。公共知识约束可继续用 `search_kb_space.py` 附到所有候选；仅支持某个方案的证据放在该值的 `axis.trigger`。适配器只核验并传递引用，不从检索关键词推断轴值或填充芯片参数：

```bash
python3 "$WORKFLOW_SCRIPTS/search_kb_space.py" \
  --space /abs/analysis/round1/axes.json \
  --knowledge /abs/analysis/round1/knowledge-decision.json \
  --manifest /abs/run/manifest.json \
  --out /abs/analysis/round1/candidate-space.json
```

`knowledge-decision.json` 引用本轮已采用的知识，示例中的平台与路径须替换为实际值：

```json
{
  "target_socs": ["Ascend950PR"],
  "kb_cards": [
    {
      "path": "<Query 返回的 Concept path>",
      "local_path": "/abs/knowledge/full-card.md",
      "card_sha256": "<Query 返回的卡片指纹>",
      "decision": "adopted",
      "purpose": "方向约束"
    }
  ],
  "receipts": [
    {"path": "/abs/analysis/round1/query-receipt.json", "sha256": "<sha256>"}
  ]
}
```

`target_socs` 与冻结 manifest 一致。适配器按原回执和 Query 索引核对采用的卡片，并把原文件的 `file_sha256` 传给候选。

### 生成、预筛与选定

```bash
python3 "$WORKFLOW_SCRIPTS/search_round.py" \
  --state /abs/run/workflow-state.json \
  --space /abs/analysis/round1/candidate-space.json \
  --parent /abs/analysis/round1/parent-identity.json \
  --trigger /abs/analysis/round1/diagnosis.json \
  --round round1 --best-us 100 \
  --history-state /abs/run/workflow-state.json --soc Ascend950 \
  --combo-stage auto \
  --out-dir /abs/analysis/round1/search --dry-run
```

`--best-us` 使用当前参考的真实耗时，100 仅为示例。`--parent` 可指向目录/源文件，Git 模式传入含 `{commit, tree}` 的 JSON；须与本轮实施契约的父身份一致。参考只采用工作流已验收的实现。

`--history-state` 从已有工作流事件和可重算的 effect summary 恢复原搜索的历史先验与轴值代理排序；可重复指定先前 run 的 state，`--soc` 替换为本轮实际平台。`acquisition.json` 保留排序与原合同/效果引用，作为选方案的输入；无实测历史时退回探索先验。历史状态和证据必须仍有效，失败、失效或已重开的记录不作为实测样本。它不写独立历史库，不把 case 数当成重复采样数。可用 `--top-k` 限制候选预算，但必须保留前沿最小数量、类型覆盖与 open 节点；约束不满足则保留原前沿并记录原因。

组合探索复用原 PR 的单轴 → 双轴 → 多轴顺序：`--combo-stage auto` 按 `roundN`/`gen.roundN` 分别取 0、1、2（第三轮及以后）；也可显式指定 `0|1|2`。候选数量不足时记录补充节点。使用同一空间的首个轴值作为 `base_factors`；跨轮比较须保留各轮真实父实现与用例证据。多轮仍由既有工作流派发、验收和停止，不因组合尚未完成延长用户预算。

生成的 `scheme_id` 带轮次前缀，同一参数组合在后续轮次是新的决策；已登记的旧 ID 保持不变。`--state` 从原工作流读取已接受且未被重新打开的依赖，`candidate-space.depends_on` 只引用这些 ID；独立 `search_candidates.py` 入口使用同一参数。

`--dry-run` 展开候选并执行所配置的模型预筛，不构建或实测候选。OpModel 提出的新 DAG、映射或调度方案须在展开前按上述规则进入空间，直接复用已有模型结果，不为登记重复建模。之后的 `search_prefilter.py` / `opmodel_rank.py` 只评估、映射和排序已有节点，不负责发现新方向。按上文理论建模的适用范围使用 L0/L1，`l0_roofline.py` 适配既有理论性能引擎（可附 `--annotate-frontier annotated.json` 将 `lower_bound_us` 与 `prefilter.l0` 含 `dominant_pipe` 写入独立输出，模型标注仅供排序与分析，显式硬下界仍可剪枝）；组合阶段也在本阶段确定。记录实际命令、生成参数、模型输入与结果，保持 unsupported 或缺证状态。

L1 模型排序默认只提供建议。启用 `--prefilter-top-k` 前，复用 OpModel 的设备排序验证：同算子与模型在至少两个 shape（含一个 large-K、非方形或 skinny 压力场景）上，Spearman 显著为正且 top-3 重合至少 2/3。analysis 核对报告对应当前模型版本、参数映射、平台和候选适用域，通过后以 `--prefilter-validation <已有校准报告>` 传入。脚本检查报告存在并将 SHA 纳入原 L1 证据链；报告内容和适用性仍由 analysis 复核，原始实测依赖沿已有保存点登记。未附报告时保留全部候选并记录原因；未映射及 open 候选始终保留。

用 `workflow_state.py search-frontier --state <state.json> --frontier <frontier.json>` 消费既有事件并排序。选定方案后，把生成的 `candidate-frontier.json` 以 `candidate-frontier-<scheme_id>.json` 名称交接，并交付唯一实施契约及其冻结 scope；候选空间、父身份、trigger 和实际生成参数作为分析依据保留。implementation 按需使用生成的 frontier 做归因。使用 holdout 时一并交接独立冻结的用例集，集合约束见共享搜索契约。

frontier 中其余节点保留为后续分析输入，本轮只派发选定方案。候选的构建、实测及选择记录由 implementation 完成；主 Agent 按原分析保存点登记 frontier 与依赖产物。

下一轮读取上一轮归因与落选方向的原始证据：实现未充分兑现收益时先定位额外开销并给出有界修正；组合退化而单项有效时拆分复测；统计未决时按冻结策略补证；只有机制证据确实反驳假设才放弃相应方向。同机制再试时分析条件变化。关闭搜索前，在现有分析报告核对候选轴与组合的实测/排除依据；生成过或被预算剪枝不算测过，未测且未有证据排除的方向保留为未决，不宣称空间耗尽。

用已有 `workflow_state.py search-frontier --state <state> --frontier <frontier> --contract <本轮契约> --out <覆盖报告>` 取得 `axis_coverage`。生成器保存剪枝前 `candidate_space` 的 SHA；统计仅采用同父实现、负载、平台、backend、机制和空间定义下，已验收且未重开的 `measured` 结果。候选生成、预算剪枝、编译/精度失败均不计作已测。

需要只查看覆盖时可加 `--no-go`。把仍值得尝试的方向留给下一轮，记录暂缓或排除的依据。未测项不阻塞登记和收尾，轴值全测过也不证明所有组合都已尝试。

## 输出与完成

- `analysis/roundN/analysis.md`（《性能分析报告》，**由诊断分析阶段产出**）：一份自洽报告，报告头标注"诊断分析阶段（ops-perf-analysis）roundN"与当轮输入基线身份，依次包含：
  - **分析流程**：基线复用/采集 → 计算语义与逐 case bound/瓶颈分析 → 计算映射及精度路径 → 特殊算子路由、族/模板与 API 核验 → 方案和实施契约，每步引用实际使用的输入、工具与采集证据；
  - 输入身份与逐 case 当前性能数据（含来源 CSV/采集批次的 `total_us` 等实测值）；
  - 逐 case 瓶颈分析、该 case 采用的方案与优化手段、预期收益（收益区间或 unknown、目标差额贡献、证据可信度、处置）及 `MBU/MFU/mte2_util/cost_bound/ceiling_us/headroom_us/headroom_pct/verdict` 与所用峰值口径；
  - 理论建模的使用依据、结论可信度及其对方案与实施契约的影响；未采用时说明替代证据。实际运行或复用时引用 `analysis/roundN/theory/` 中的模型输入、报告、Skill/wheel 版本、硬件/成本来源及搜索/trace 证据，区分理论上限、调度合法性与性能预测；
  - MC²/特殊算子路由、族/模板选路、计算映射与精度路径的采用/排除/待验证依据、检查点处置、实际采用的知识卡引用、覆盖表和风险；尚未实施的结构方向沿用原台账交接；
- 每轮一份 `analysis/roundN/candidate-frontier-<scheme_id>.json`。没有就绪方案时交 `candidate-frontier-audit.json`，说明后续可尝试方向或无方案原因。
- 仅为就绪方案交付 `analysis/roundN/implementation-contract-<scheme_id>.json` 和下述 scope。
- `analysis/roundN/source-isolation-<scheme_id>.json`：每方案一份，记录基线源码和构建输入的 SHA、最小可修改行范围及新增/复制文件映射。声明预检使用 `validate_source_isolation.py check-scope`，实际候选使用 `validate-git`。主 Agent 审阅范围能否容纳方案，登记 scope SHA 后派发实施。

分析报告只有这一份，不拆成三段保存点或重复的方案报告。

所有文件先写临时文件，校验 case 全覆盖、引用存在、契约映射完整后原子替换。完成时只返回状态、产物绝对路径和未决证据，不在对话里复制报告。
