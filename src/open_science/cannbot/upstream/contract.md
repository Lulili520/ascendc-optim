# 性能优化编排契约

本文是阶段顺序、派发、输入输出、失败路由、循环和完成条件的唯一工作流真源。各阶段 Skill 定义执行方法，`ops-perf-acceptance-criteria` 定义跨阶段验证口径；主 Agent 不加载全部阶段细则。

## 1. 事实与职责

`optimization-request.json` 保存已确认意图；`run-manifest.json` 冻结本次请求、源码、环境、集合与 SHA；`workflow-state.json` 保存阶段、证据身份、诊断与决策；`性能调优报告.md` 是持续生成的现场和终稿视图。

各阶段统一派发**当前环境的通用 subagent**，信封声明 `ROLE` 并要求加载对应阶段 Skill；阶段职责、流程与验收以各 Skill 为唯一真源：

| 阶段 / ROLE | 派发方式 | 执行 Skill |
|---|---|---|
| 基线评估 / `baseline` | 通用 subagent + 加载 `ops-perf-baseline-evaluate` | `ops-perf-baseline-evaluate` |
| 诊断分析 / `analysis` | 通用 subagent + 加载 `ops-perf-analysis` | `ops-perf-analysis` |
| 实施验证 / `implementation` | 通用 subagent + 加载 `ops-perf-implementation` | `ops-perf-implementation` |
| 后处理 / `integration` | 通用 subagent + 加载 `ops-perf-postprocess` | `ops-perf-postprocess` |

基线角色一次完成[工作区准备](../workflows/references/harness-git.md)、用例准备、构建与采集。主 Agent 负责请求、设备调度、范围、验收、选择登记、恢复和报告。独立构建与静态检查可并行。

### 运行目录布局

阶段产物按阶段命名的文件夹归档，根目录只保留 run 级文件；阶段产物、探针和日志不得散落在根目录：

```text
$OUTPUT_DIR/
├── optimization-request.json、run-manifest.json、workflow-state.json、性能调优报告.md   # run 级，脚本管理，固定在根目录
├── baseline/        预检、冻结集合 CSV、环境报告、目标证据与逐 case 目标、基线与工作区身份（workspace-manifest）、构建/harness 证据、功能基线与兼容矩阵、原实现身份
├── analysis/        roundN/（分析报告、实施契约、隔离 scope、调度模型、调优选例）
├── source-evidence/  仅保存工作区内作为证据的源码文件
├── implementation/  roundN/（探索证据、采集与 effect、终选）、最终全集验收与 final 标签（两个后端统一）
└── integration/     合并条件分路（fast-forward 等价证据或全集 gate）、安全门禁、回路由与 VERIFY_REPORT
```

## 2. 请求接入

### 语言后端

`backend=ascendc|cannbot_dsl` 属于请求/manifest 输入身份，默认 ascendc，不从 .py 后缀猜测。DSL 还冻结 `dsl.repo_root`（领域文档/样例参考）、`dsl.entrypoint`（module:callable 原公开入口）、`dsl.execution_mode=jit|aot`、`dsl.workload_scope=network_cases`。repo_root 不是候选 import 的后备路径。

DSL 默认 standard，围绕指定网络 case 优化，不自动生成 1000 条泛化库存。用户明确 generalization 才沿原模式执行；不静默切换。功能使用原 pytest/checker/golden 和必要修改边界，保持功能/性能全集与影响路径验收。网络性能 case 需冻结长度、索引/页表分布、mask、量化及 metadata 配置，不仅 shape。

先加载本阶段 Skill 和共享验证，再按 backend 选择执行步骤：AscendC 使用原阶段步骤；DSL 按本阶段 Skill 的语言路由执行（共享验证与领域边界见 ops-perf-acceptance-criteria 的 references/cannbot-dsl.md），使用原测试入口，并交付编译及实际加载证据。原测试使用 TTK 时保留 TTK；原工程包含 Native/AOT、C++ 扩展或注册入口时保留对应构建与集成检查。纯 Python/JIT 输入不要求改造成 C++ 注册工程。阶段依赖、exact/forbidden、身份、全集、抖动和恢复门禁均须满足；语言选择不允许跳过门禁。其他声明技能按本阶段实际任务使用，客户端自动预加载不改变其适用范围。

主 Agent 将 DSL 仓库与领域原文件路径、原测试、dsl-environment.json、编译依据按职责放入 INPUT_ARTIFACTS；analysis 接收适用的知识来源、最佳实践、优化方法和理论建模的概览、索引与适用范围，按 `ops-perf-analysis` 的「Agent 的参考输入」结合当前证据自主选择资料与方案，各项之间没有固定先后顺序；MC²、AscendC 静态性能检视和 AscendC API 文档检索不作为 DSL 参考输入。implementation 消费已冻结方案及其采用的证据。基线评估（工作区功能基线）、最终实施、后处理交接增加 dsl-compile-evidence.json，workflow_state.py 在 complete 时机械验证并登记编译/加载依赖。仅有源码与二进制 SHA、同名 kernel 或进程 exit 0 不能代替血缘证明。

DSL 分析生成实施契约前必须执行本阶段 [方案净收益评估](../../ops-perf-analysis/references/dsl-analysis.md)。在同一 analysis.md 逐方向/方案、逐 case × SoC 记录关键路径、新增成本、完整调用收益区间或 unknown、目标贡献、证据可信度和处置；主 Agent 审阅后再冻结 scope。ready_for_implementation 才派发实施，needs_probe 按分析阶段采集路由补齐已登记诊断，deferred 保留证据和下一动作。字段完整不证明估计正确；理论空间、单核仿真跨度或局部加速不能直接作为完整调用收益。关键未知不允许作为不可行或收敛结论，正式终选仍按实测。

原短程序可整体重排合法计算流，scope 按真实依赖和公开接口确定；不要求虚构 C++ 模板。性能收益以上板完整调用及同协议证据判定，编译/初始化成本单列。修改同文件 Python wrapper 时逐项审阅其公开契约。
先识别现有目标设备的 `NpuArch` 和具体型号，在可用设备上完成验证；`TARGET_SOCS` 和原始证据记录实际测试型号。优化适用范围按 `NpuArch` 族确定，同族代码须泛化，未测型号不得记为已验证。

主 Agent 按[启动配置表](request-intake.md)定稿请求，交给 baseline 执行依赖检查与集合冻结。环境有 fail 时禁止 freeze；warn 有理由可继续。`existing/reuse_performance` 使用确定性脚本，生成是可选动作。性能调优子集超过上限的确认提案由 baseline 返回主 Agent，确认后继续，不静默重选。仅性能对标卡不同不自动切换为 generalization。

baseline 允许在 freeze 前以 REQUEST 派发，此时 RUN_MANIFEST/WORKFLOW_STATE 为 pending；freeze 后初始化状态。后续合法 attach/confirm 必须 sync-manifest；未声明的身份变化为 stale_inputs。主 Agent 串行接入集合更新，不让多个代理并发修改 manifest。

## 3. 阶段交接

知识回流沿用冻结的 `experience_policy`，由后处理执行[知识回流步骤](../../ops-perf-postprocess/SKILL.md#知识回流按启动时的用户选择)。规则和目录约定只在该步骤维护，复用既有阶段记录与接收仓工具。

| 阶段 | 必要输入 | 输出与放行条件 |
|---|---|---|
| baseline | 已确认 request、原代码/库存、对标配置 | 基线 commit、工作区中的原实现构建/加载证据、`functional-acceptance.md`（strict/conditional）、`source-compatibility.md`、`workspace-manifest.json`、`preflight-report.json`、`环境检查报告.md`、冻结集合、`performance-targets.json`、`性能目标.md`；原实现实测另有 `execution-identity.json`；环境无 fail，目标精确覆盖性能全集 × TARGET_SOCS，功能库存就绪，原工程目标分支与用户工作树零改动（git 机械操作除外） |
| analysis | 当前可信基线、冻结目标/调优集合、已有性能证据 | 一份 `analysis/roundN/analysis.md`、本轮候选清单、就绪方案的 `implementation-contract-<scheme_id>.json` 和 source-isolation scope；每个 case 覆盖，计算映射/精度路径及方案收益与目标差额有证据对应，必要机制落入 required features，方案 exact/forbidden，知识卡引用有路径与采用/排除，主 Agent 冻结 scope；无就绪方案时交证据与下一诊断动作 |
| implementation | 冻结方案/scope、当前与原始基线、用例/目标、`analysis.md` | 每轮 attempt 的探索或验收结果、`selection.json`（含 attempt 记录）、effect 摘要、构建/加载身份和原始测试/性能证据；退出循环时另交最终功能/性能全集报告和最终保留身份（两个后端统一为 final 标签） |
| integration | 最终保留 commit 与验收证据、workspace-manifest、两个全集 | 合并条件判定（fast-forward 等价：`merge-equivalence.json` + 复用清单免重测；并发变更：重新冻结 scope + 新实现全集复验）、目标 SoC 的 `postprocess-performance-<soc>.json`、安全 gate、回路由复验、可选的代码检视报告、`VERIFY_REPORT.md`；原入口保持、非目标族不变、按后处理策略验收 |

计算映射、精度路径与理论建模在 analysis 搜索、比较方案时按分析 Skill 的[分析标准](../../ops-perf-analysis/references/analysis-execution.md#分析标准)评估并按需取证。交接复核其采用/排除依据与证据可信度，未决结构方向沿用原台账；不以性能预测模型的运行成功或预测精度作为实施放行条件。implementation 消费冻结机制并提供实际实现及验证证据；精度、安全及实测终选规则不变。

调度契约**按需开启**（新请求默认不冻结，create-request 显式 `--schedule-policy` 或 request 写入该字段才启用）：仅当候选方案涉及跨 tile、多 engine 或异步缓冲复用时才值得付出模型填写与检查成本；非异步调度类方案直接跳过。启用 `manifest.configuration.schedule_policy={"id":"schedule_contract_v1","version":1}` 时，analysis/implementation 按 [调度契约](../../ops-perf-acceptance-criteria/references/async-schedule-contract.md) 交接候选模型与检查报告。analysis 在原阶段内完成 A1 独立程序/微任务恢复、A2 数据/资源/复用与事件约束检查、A3 本轮唯一候选模型；主 Agent 核验适用性、未知项与身份后冻结。implementation 先消费契约，再核对实际生成代码和运行/序列证据。模型可行不等于 eligible，更不等于更快。同步/所有权关键未知先 probe；纯性能收益 unknown 不阻止合法候选实测。integration 的路由、编译选路或输入分支改变时，对新身份重新核验，不能把满 tile 的证据外推到未覆盖路径。旧 request/manifest 缺字段保持原门禁；新策略不重写历史状态。

阶段返回 `status`、产物绝对路径、代码/二进制 SHA、门禁结论、未决证据与下一动作。

各阶段以 `inspect.performance_standard` 读取[当前性能标准](../../ops-perf-acceptance-criteria/references/performance-jitter-policy.md)。性能统一入口为 `ops-profiling-report`；调用前只约定目标、身份、输入输出与采样计划，后端选择和依赖探测由报告入口负责。正式计时按[统一采集协议](../../ops-perf-acceptance-criteria/references/performance-collection.md)执行。报告入口无法覆盖的目标边界保持 pending。

原实现性能对标在正式功能或性能采集前先通过 execution identity 门禁：冻结源码、本次构建产物与实际加载产物必须形成可复核的同源链。登记基线 commit 和 tree。为取得实际加载路径而执行的专用身份探针不产生功能、精度或性能结论。身份不成立时只修正构建或加载路由；不得把该运行的现象归因于冻结源码。身份成立后的基线失败只在本阶段完成故障归类所需的最小复现与对照，根因搜索留给诊断或实施阶段。

派发中的事实必须引用对应身份的证据；待验证的源码路由、完成度或精度解释写成待办，不能写进 ACCEPTANCE 充当已成立前提。父子结论冲突时以冻结输入和实际证据核对差异；不得以派发文字覆盖失败 gate、改变比较器或放宽 scope。能在原授权内补齐的证据由原阶段继续，涉及契约变更才返回主 Agent 决策。

方案 scope 在实施前冻结；原工程 scope 在回写前冻结。原工程有并发变更时先处理冲突与证据差异，不能覆盖用户改动。后处理新增回路由是新候选身份，需重新冻结其范围并完整复验。

## 4. 循环与退出

standard：基线评估（定稿 + 工作区功能基线与采集）→ 每轮 analysis → implementation → 主 Agent 登记终选 → 下一轮或 integration。每轮分析和实施把策略/效果写入现有 `analysis.md` 与 `selection.json`；下一轮分析读取此前 `analysis.md` 和 `selection.json`，复用已证实机制和失败分类。这些字段不参与候选选择或验收门禁，但缺记录须在报告中如实说明原因。

**每轮候选清单**。标准和泛化调优都由主 Agent 在每轮分析保存点登记[候选清单](../../ops-perf-acceptance-criteria/references/architecture-search.md#候选前沿与搜索执行frontier)，包括同轮单派发和零方案轮次。下一轮将 `inspect.search.pending_candidates` 与上一轮选择结果交给负责分析的 Agent，复核仍未尝试的方向。清单不设脚本验收门禁。

**逐 case 收敛账本**：工作流维护机器计算的 `case_convergence` 账本（`case_ledger.py`）。每个性能保存点完成时按 `performance-targets.json` × 累计实测自动重算：case 状态为 `pending`（未测）/`headroom_open`（已测未达标）/`optimized`（逐 SoC 实测 ≤ 冻结目标）/`converged`（有绑定当前参考实现的逐 case verdict 证据）/`waived`（用户显式豁免）；verdict 绑定实现身份，参考实现晋升即降级 `stale`。下轮分析输入必须携带剩余未达标清单；账本不可用时如实报告，不得据缺席推断收敛。

主 Agent 按任务需要安排分析分工。实施代理兼做分析时，交接上一轮分析摘要、终选结果和修改范围。最终保留 commit 上的全集验收由 implementation 完成（两个后端统一为 final 标签）。baseline 也参与选择，无有效收益时保留 baseline；未实测的拼接代码不参与选择。`expected_effect`、历史 `abandon_if` 和整体优化目标不是候选淘汰条件，有有效净收益的候选即使未达目标也可保留并进入下一轮。每轮按同协议逐 case 核对实测净收益与剩余目标差额。

每轮最多冻结并实施一个方案（一个 attempt），契约内耦合的架构特性作为整体评估。允许在同一契约和 scope 内诊断、修复实现；需要改变优化方向、依赖或范围时，先记录本轮处置和保留实现，再在下一轮重新分析、冻结。诊断证据不能提升基线或替代终选。正式确认计划注册后，按原采集协议完成，不得把慢样本改称探索后择优重采。

新请求冻结 `search_policy={"id":"architecture_search_v1","version":1}`，按 [搜索决策](../../ops-perf-acceptance-criteria/references/architecture-search.md) 在既有 analysis/implementation 交接中登记契约依赖与实测结果。连续三次**可比较的候选评估**未刷新最优、决策耗尽或已测架构瓶颈提示重新分析；编译/精度失败和无效采集分别处置，统计待确认先补证，不计作无收益。每轮结束后读取 `inspect.search.next_action` 决定下一轮的分析重点。重规划从最早受影响的决策展开，保留可信实现；它不增加用户轮数、不重置泛化计数、不构成自动退出条件。实际停止仍按下文目标与完成规则。search 契约的父实现在两个后端统一用 git 模式 `{"commit","tree"}`（由 conformance 对照冻结基线 revision 核验）。

`fixed_rounds` 执行已确认轮数，默认 5 轮；`target` 使用当前用户目标 metric/comparison/value/unit，可选 max_rounds，无显式上限则不另设上限。有就绪方案时每轮一份实施契约、一个 attempt；精度或功能失败时保留原参考。性能暂时未改善的正确实现可作为下一轮探索起点，独立保留最快合格的全集版本。`target` 的性能循环只在目标达成、显式轮数/用户停止条件到达，或证据证明所有仍可能填补目标差额的合法方向均不可实施后结束。某轮零实施契约、候选退化、连续数轮无改善、缺少物理 roofline，均不单独证明“没有可信方向”；一次候选退化须先区分机制、实现、正确性和证据问题。循环停止不截断未完成的精度诊断。

**预算停止与收敛是不同的终态**：`finish --reason-code` 中 `no_material_improvement` 与 `ceiling_bound` 是**收敛声明**，受逐 case 硬门禁——账本存在任何 `pending`/`headroom_open` case、目标不可用或性能证据失效时被拒绝（退出码 2 + 未了结清单）；`budget_exhausted` 是**诚实预算停止**，用于轮数/预算耗尽且账本仍有未了结 case 的场景，终态记录由脚本附上机器生成的逐 case 汇总与未了结清单，报告措辞脚本渲染，禁止把预算耗尽报告成"优化不动"。freeze 阶段对 `fixed_rounds` 轮数与调优 case 数明显失配时输出 advisory，建议提高轮数、改 target 模式或按 shape 档位分批子 run。

**验收口径不得隐式改写**：`target` 目标携带 `scope: per_case | aggregate`，由用户显式选择，接入规则与禁令见 [request-intake.md](request-intake.md)。`scope=per_case` 下 `finish success/completed` 同受逐 case 账本硬门禁——聚合指标达标而逐 case 底线未全达标（如 4/11）不得报告 ACHIEVED；`scope=aggregate` 允许 completed，账本逐 case 结果照附作过程描述。

当目标未达且关键收益/安全性仍为 `unknown`，主 Agent 应派下一轮有界诊断或方案分析，并在状态中记录待核验假设与下一动作，不得把 `unknown` 写成 `infeasible_evidenced`、`ceiling_bound` 或用 `no_material_improvement` 结束。足以改变退出结论的未知量须先有界验证；缩小问题规模或改变关键负载特征的探针，只有证明关键路径与目标 case 可比时才可外推，否则只支持定性定位，不能据此否定完整目标场景。诊断工具无法归因时保留未知并继续寻找同身份证据；实际外部资源阻断按第 5 节记录 blocker，不冒充性能收敛。

分析后、候选实施前检查理论上限，门**分两级**且机器可检：(1)「当前结构天花板」——全部冻结调优 case 的 `verdict` 为 `NEAR-BANDWIDTH-CEILING`、`NEAR-COMPUTE-CEILING` 或 `MEMORY-CEILING`，且现 kernel 结构内没有合法可实施减量方案（方案数为 0）；(2)「算子内在天花板」——实测已逼近**算子内在最小成本 roofline**（`实测 ≤ ceiling_intrinsic_us * 1.5`；计算及引擎/精度口径按分析 Skill 的[效率与理论上限](../../ops-perf-analysis/references/analysis-execution.md#效率与理论上限)，必要成本或峰值未知时不能宣称到顶）且不落后 `REFERENCE_PERF`。**仅两级同时满足**才以 `reason_code=ceiling_bound` 结束性能探索，保留当前基线。逐 case verdict 以 `case-converge --verdict <case-verdict.json>` 登记（schema：`case_id`/`verdict`/`measured_us`/`ceiling_us`/`reference_identity`/`evidence:[{path,sha256}]`），脚本核验标签、身份绑定与证据 SHA；身份不匹配当前参考实现或证据被篡改时拒绝登记、已登记的自动降级。工具只核验覆盖、身份与文件完整性，排除论证是否充分仍由 analysis 复核。若只触及当前结构天花板、但离内在最小成本仍显著（或落后参考锚点），则当前结构天花板 ≠ 物理天花板：门不触发，本轮须先评估结构性重写方向；仅当结构性方向也经源码/建模证据判不可行后方可收敛。报告须引用逐 case 的 `MBU/MFU/mte2_util/ceiling_us/headroom/verdict`、目标 SoC 峰值口径和合法手段不可用的证据；PIPELINE-TRAP 还须排除已证明不重读权重的重叠方案。有合法候选（增量或结构性）时继续实施，不因 bound/verdict 标签单独停止；用户显式要求继续时，将覆盖理由登记到 workflow-state。

**剩余工作信封（分批续跑的官方机制）**：任意时点可用 `$WORKFLOW_SCRIPTS/workflow_state.py remaining-work --state <state> [--out <path>]` 从账本生成聚焦剩余 case 的后续 run 提案：**继承**冻结输入与基线身份、已验证机制（`mechanism.status=verified`）和已达标 case 结论；**不继承**失败先验、停滞计数与 retry 封锁（同机制可在新证据下重新尝试）。信封只是续跑提案，不是原 run 的收敛结论；用 `remaining_cases` 构造新 run 的调优集合时按身份复用基线证据，不得拼接不同实现的历史性能。超大调优集（超 `input-freezing` 上限需确认）建议按 shape 档位分批子 run，每批独立循环、共享基线。

用 `workflow_state.py structural-direction --id <稳定id> --status <status>` 跨轮记录结构优化方向。扩大授权范围前由用户决定。运行时风险（死锁/同步）不能作为 `infeasible_evidenced` 的理由，须先经 `ascendc-sync-audit` 产出缓解方案或"风险不可避免"的证据。

`ceiling_bound` 只停止性能探索：implementation 仍完成保留基线的交接和最终 demo 全集验收，随后进入 integration；完成剩余验收后再登记任务终态，是否达到用户目标据实报告。

generalization 保留既有规则：

- baseline 准备默认 1000 条性能/功能合一全集和精确覆盖的竞品证据，并在工作区中建立原实现功能基线。
- analysis 取得当前 NPU 全集性能及 ratio，每轮从 `ratio < 1.0` 中确定性选择最多 30 条；选例方法属于 analysis，计算口径属于共享验证。
- implementation 先按 geomean ratio ≥ 1.0 且 min ratio ≥ 0.6 判断候选达标，再按原有 ratio/有效性能/复杂度顺序终选；内层最多 3 轮。
- 达到内层门限、没有不达标 case 或内层到上限时，implementation 执行外层全集验证。全集未达标且未到上限时回 analysis；外层最多 2 次，恢复不清零计数。
- 无需修改时 analysis 仍交逐 case 达标/无方案证据，implementation 验证保留基线；不能跳过阶段交接。
- 最后进入 integration；涉及/不涉及路由核验继续保留，不能替代两个全集检查。最终标明 ACHIEVED 或 NOT_FULLY_ACHIEVED；未达标不能伪装完全成功。

## 5. 失败路由与全局约束

| 情况 | 路由 |
|---|---|
| 请求/环境/对标缺失或集合未就绪 | 返回 baseline；需用户决定的缺口由主 Agent 汇总询问 |
| 原始对标的源码、构建产物或实际加载产物身份不一致 | 返回 baseline 修正构建/加载路由；该身份上的运行结论全部失效 |
| 工作区、基线 commit、harness 或基线加载错误 | 返回 baseline，冻结原工程不变 |
| 采集证据缺失/失效、方案与契约不一致 | 返回 analysis；旧方案冻结范围不得被实施代理放宽 |
| 单候选新增/恶化精度失败、符合性失败或压测崩溃 | implementation 修复或淘汰该 attempt，其他候选和当前基线继续；无其他活跃方案时保留基线，下一轮重新分析 |
| 回集成接线、隔离或两类全集退化 | integration 修复接线或将真实输入条件回原代码，并复验新身份 |
| 实际外部资源 blocker | 保存证据、未决项和恢复点，由主 Agent 记录状态 |

若冻结用例语义与工作流校验脚本的输入契约冲突，主 Agent 应定位口径差异，修复脚本或证据映射后重跑原门禁；可复现且可修复的校验缺陷不得用 `workflow_error` 结束任务，也不得将未通过的门禁伪装为通过。`workflow_error` 仅用于已记录具体故障、恢复尝试与恢复点后仍无法推进的工作流故障，不代替目标未达或技术方向未知的结论。

公开 API、原约束、dtype/format 和用例/golden/阈值不变。优化与验证范围按目标 `NpuArch` 族确定，不得新增具体芯片型号专属门禁；共享实现先复制后按族路由，非目标族及未涉及模板保持原路径。前四阶段原工程只读。

精度分类使用共享验证规则：已证实 `known_baseline_failure` 且候选不恶化可 `conditional_pass`；未证实的失败不得冒充原始问题。精度诊断固定持续执行，精度诊断没有自动停止预算，不设总时长、轮次、Agent turn 或 token 上限；命令级防挂死 watchdog 只作用于单命令。候选失败或原始已知失败不得直接终止整个任务。

## 6. 派发、状态与报告

主 Agent 将可用的知识来源、最佳实践、优化方法和理论建模的概览、真实索引入口与目标适用范围作为两条 backend 的分析输入；仅在 AscendC 路径追加 MC²、静态性能检视与 API 文档检索三项，DSL 不接收这三项。缺失来源注明原因。分析 Agent 浏览适用概览后根据当前任务择优选择方案、按需深读资料，平台/API/同步及特殊路线检查独立于资料选择；实施验证消费所选方案及其实际采用的证据。

用户要求使用本地知识库，或通过 `CANNBOT_KNOWLEDGE_ROOT`、项目 `.cannbot/knowledge.env` 配置了知识仓时，在首次需要查询前从项目目录运行一次 `knowledge-query` 的 `discover --json`（用户指定仓根时传 `--knowledge-root`）。将结果中的绝对路径 `root` 作为 `KB_ROOT` 传给需要检索的阶段。未启用或用户明确关闭时省略本地检索和该字段。启用后不可用记 `kb_unavailable` 并继续。

按[通用信封](../workflows/task-prompts.md)派发，按[共享机执行纪律](../workflows/references/execution-discipline.md)填写 `RESOURCE_DISCIPLINE`。同一 `ROLE` 已有 `in_progress` 或取消中的会话时，先核对保存点与产物再决定是否补派；预计超过 2 分钟的命令建议后台执行并轮询日志。

使用 `$WORKFLOW_SCRIPTS/workflow_state.py` 管理状态，具体命令和字段按需读取 `$WORKFLOW_ROOT/workflows/references/state-reporting.md`。主 Agent 派发前 mark in_progress，验收后 complete；诊断假设/候选变化时记录 progress。阶段没有真实开始时间就保留未知，不伪造耗时。

保留 `phase.baseline/analysis/implementation/integration` 和原 round/gen 保存点。phase.analysis 记录初次交接，轮内重复诊断用细粒度键；phase.implementation 在最终全集验收后完成。每轮 complete 前登记所保留实现的本轮与累计摘要，二者引用同一候选 CSV；原始基线不能换成上一轮基线或连乘加速比。

主 Agent 依据阶段结论登记状态；持续报告由脚本重绘；每轮刷新完整实测范围，最终引用回集成后的性能与身份。恢复前 verify 检查 manifest 和 artifact SHA；失效保存点不能被当作完成。

启用知识回流且提前结束时，主 Agent 按已有材料完成知识卡评分，不为评分续跑。

中止或空返回后，先核对现有保存点和实际产物，只派发尚缺的工作。`verify` 只验证已登记文件是否改变，不证明其属于当前候选；未登记或归属不明的产物保留为未核验，不从文件存在、复制目录或工具 completed 推断完成。只有当前基线副本且无方案实现证据时，按未实施恢复。

空返回时优先续接同角色实例补交摘要与缺失文档；实例不可恢复再新派。已验收构建/采集不因缺摘要重做。用户调整轮数、阶段安排或停止目标时先登记决策；被明确暂停或移交给后续阶段的工作，在用户修改决定前不得由主 Agent自动重派。只停止性能探索而仍要求交付的，按最后可信实现安排剩余验收；明确取消整个任务的，立即停止派发、构建和设备操作，仅记录可信实现与恢复点，不追加验收或回集成。恢复信息复用现有 stage/context/progress，不另建并行状态文件。

## 7. 完成定义

- 四个阶段的交接产物齐全。request、manifest、state 的冻结配置和集合身份一致。
- 逐 case 收敛账本与报告一致：收敛类终态（`no_material_improvement`/`ceiling_bound`）要求全部冻结调优 case 处于 `optimized`/`converged`/`waived`；`scope=per_case` 目标下的 `success/completed` 同样要求账本完全了结，聚合指标达标不冒充逐 case 达标；预算停止用 `budget_exhausted` 并附未了结清单，不得与收敛互冒。
- 拟晋升候选有符合性、隔离、构建、功能与可比较性能证据；screened 仅需实际探索材料和未采用原因。
- 结构空间判定以算子内在最小成本 roofline 为普适锚点，`REFERENCE_PERF` 仅在恰有可比实现时作机会性增强、缺参考不阻塞不降级。
- 最终保留 commit（final 标签）完成功能/性能全集验收，原工程经条件化合并（fast-forward 等价或全量复验）交付，非目标芯片族与未涉及模板保持原实现。
- 目标 SoC 上的两个全集均无新增或恶化的精度失败，性能通过后处理逐例门禁。回路由和 no-op 均须有最终身份的全集证据。
- 存在冻结 GEIR 用例时，最终集成验收已完成清缓存后的四组合 GEIR 回归并全部通过；ACLNN 功能回归结果不作为 GEIR 通过证据。
- `性能调优报告.md` 与机器状态一致，逐轮/最终性能、精度异常、是否达标、未决问题和安全恢复点完整。泛化内外层计数和最终 ratio 完整。
- 正常成功、失败、等待用户或 blocker 返回前更新状态与报告；finish success 需全部四阶段完成且证据 SHA 未变，不能用对话替代落盘结果。

## 冻结效果策略

效果判定见 [性能效果判定](../../ops-perf-acceptance-criteria/references/performance-jitter-policy.md)。
