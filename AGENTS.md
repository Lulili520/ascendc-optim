# CANNBench OpenRSI 算子优化规范

控制器管理算子版本、调度 Agent 并串行执行设备验证。规划 Agent 从完整源码推导一份策略，实施 Agent 在独立子版本中落地。以精度和同一测量协议的设备时延判断是否接受新版本。

## 边界与版本

### CANNBenchLocal

- 使用 `./cannbench.sh`。CANNBench 优化统一由 OpenRSI 调度，算子名是单题或批次命令的简写。`run`、`batch`、`study` 共用下文的技能、重规划限制、每卡唯一设备验证槽和时延判定规则。主控可通过 SSH 调用设备工作进程，不请求 CANNBench 网站评测，不读取网站账号配置。社区源码、官方用例和 Golden 均只读。
- OpenRSI 在主控的实验目录保存 `attempts/`、`rsi/state.sqlite`、操作回执和最佳补丁。设备工作区为 `kernel_workspace/CANNBenchLocal/openrsi/<run_id>/case_<编号>/`。主控机可以用独立 Python 环境进行离线规划、校验、回放和测试。所有设备 Python、Torch-NPU 和 CANN 命令先执行 `source /data/lu/activate_evokernel.sh`。
- 使用 `./cannbench.sh sources <算子名>` 查看可用基线与固定提交号。OpenRSI 只允许修改子版本 `op_kernel/` 下已有的 C/C++ 源文件，插件、Python 入口、构建模板和 `repositories/` 均只读。复核和恢复须匹配来源及指纹。禁止将模拟回放纳入真机报告。详见[实验使用指南](docs/openrsi.md)。
- 工作副本中的 `op_host/` 是只读的 `op_plugin/`，仅可在 child 的 `op_kernel/` 实施。构建时恢复 Direct Launch 目录，独立加载该版本的动态库。禁止修改测试契约或针对公开用例硬编码。
- 规划读取 input.cannbench 中的全部公开形状、类型和属性，按主例核算工作量并检查五例边界。默认优化使用 910B2C 已验证的 V0 源码与每个算子固定的 5 个代表用例。指定 `--case` 或显式选择 `--source aoa`、`--source jiaqian` 可独立运行单例。硬件容量来自当前主机探测。不同主机、设备、软件环境、用例的结果不能混用。详见[本地运行说明](docs/cannbench_local.md)。

## 源码策略

项目技能入口为 `skills/<技能名>/SKILL.md`。规划和实施的领域知识位于 `knowledge/`，按阶段输入选择。经验库 `memory/` 与领域知识分别管理。

先识别计算模式、独立输出、数学主体和跨 tile 状态，再由 shape、容量、字段范围与任务数求唯一合法布局；同时比较 GM 字节、DMA 事务、Vector/Cube 调用、Scalar 迭代、task 生命周期、状态初始化、同步与写回事务，禁止用局部下降掩盖热路径工作量的数量级增长。后续固定类别顺序只用于完整扫描，不作为参数求解顺序。

Window/Pooling 先确定 Vector 数学主体和中间 Buffer，再反推 tile；禁止用最大搬运 tile 占满 UB 并保留同数量级 Scalar 热路径。已有 Cube 必须从 Host/Kernel 恢复全部 MNK，对当前和目标完整计算 A/B/C 有效字节与 A/B 重载次数；任务展平或循环换序不得破坏外层驻留。

必须使用 `kernel-strategy` skill。完整扫描所有输出路径，按纯冗余、重复 GM、碎片搬运、数学主体、已有 Cube、work unit、任务所有权和流水检查覆盖。优先解决可量化、风险受控且与已有方案有实质区别的问题。每轮验证一个主假设，必要的关联修改一并实现，其余独立方向保留为备选。按逐例预测和新证据调整下一轮方向。兼顾全部动态形状，禁止按测试用例特判。

性能类别扫描前必须完成八项内部审计：数学与 dtype/特殊值、核到输出所有权及跨核合并、每条搬运和 Vector 子地址的对齐/tail、全部活跃 Buffer/Queue/workspace 的峰值容量与生命周期、Reduction/Prefix/Window 跨 tile 状态、API 指令与 workspace、跨流水同步、Host/Kernel ABI。每个发现内部判为 actionable、unresolved 或 clean；契约不足的问题不得冻结但也不得当作 clean，并须继续扫描其他问题。采用 V3 机制清单，支持待验证的新机制，`strategy:null` 仅表示当前输入下没有确定可实施 action，不表示源码绝对没有瓶颈。

容量上界只证明方案可运行，不证明最大 tile/baseM/baseN/baseK 性能最优；增大工作块不得删除已有有效双缓冲、预取或库内部空间。逻辑 block 多于物理核不等于冗余，`SetDim(n)` 不等于必须启动 n 个 block。只减少 C++ 循环、`End`、逻辑 block、task 生命周期或状态初始化，而未减少完整 launch 的 GM/DMA、Vector/Cube工作、A/B聚合重载且无关键路径、负载或访问竞争改善依据时，策略必须为空。任何并行度变化都要按全部新增task重算热路径重载、每核串行工作和负载尾差。

按[优化机制](knowledge/optimization/taxonomy.json)选择一个主机制和必要辅助机制，记录受影响资源、瓶颈证据、预期效果及风险。九项总量相同时另外提交关键路径或竞争变化的 impact 证明。首次引入 Cube 必须核对 SDK、完整 MNK、格式、各级存储、重载、所有权、tail、同步和 ABI。无充分证据则保留为 unresolved。

控制器在每轮规划前生成 `bottleneck.json`。先核查同一测量身份的逐例时延、统计波动、历史预测和反证，再由源码推导方案。计数器缺失时不得臆测硬件利用率。

规划统一写 `strategy/proposal.json`，非空设计同时写 `strategy/planning.json`。结构、字段和反证要求见[策略协议](skills/kernel-strategy/references/proposal.md)。控制器投影生成 `strategy.json` 与非空方案的 `prediction.json`，保持主控和设备校验一致。空策略保留排除依据和缺失证据。实施只消费已冻结的选择。

## 实施与修复

必须使用 `kernel-implementation` skill。控制器创建干净 child 并冻结策略；Agent 只实施该策略，只修改 child 的 `op_kernel/` 已有 C/C++ 文件并维护实施记录，记录 `strategy/implementation.json`，不得重新诊断或扩展优化。

实施后先精度、后时延。控制器命令异常最多执行两次，仍失败则以对应阶段失败终止。child 构建失败时，控制器可依据编译器直接证据在冻结策略范围内发起最多三次 `compile_fix`。每次源码变化均重新构建和验证。性能失败不触发源码修改。

## 精度

使用 `kernel-precision`。通过 `./cannbench.sh` 验证固定用例，自定义算子与 Golden 使用同一原始输入。由 CANNBench v2.1.1 Evaluator.evaluate_case 生成输入、执行 Golden 并按算子配置和官方 relative_error 检查器判定。真机回执需匹配 precision_protocol 且 checker_passed 为真。精度报告、产物、源码指纹、退出码 0 和 precision=PASS 标记必须一致。结合报告和详细日志识别环境故障，避免把设备忙、工具缺失或空间耗尽归为内核代码错误。

## 时延

必须使用 `kernel-performance` skill，同一设备上的精度和性能采集共用一个验证槽。

### CANNBenchLocal

- 由 `./cannbench.sh` 启动。精度 PASS 后复用当前版本动态库与原始输入，通过官方 `OpRunner` 和 `PerfEvaluator` 恢复输入、升频、清缓存。试跑 1 次、预热 3 次，随后独立采集 5 次。性能阶段不运行 Golden。
- 使用官方的 `elapsed_us`，每次调用的所有 Kernel 时延先求和，5 次总耗时再取中位数。保留两位小数。原始记录保存至 `performance/samples/{0..4}/`，日志保存至 `performance/msprof.log`，结果写入 `performance/latency.json`。采样失败不得降级到单次测量。
- 仅比较相同设备、用例和计时协议下的结果。五例精度全部通过后再逐例计时。每例以五次调用总耗时的中位数计分。五例时延几何平均值须低于父版，每例相对父版和固定 V0 的增幅均不得超过 5%。降幅在 0 到 1% 之间（含 1%，不含 0）时复测一次，复测也须通过上述条件，成绩沿用首测。显式单例要求时延严格下降。

## 循环与队列

每个算子使用独立上下文，planning 与 implementation 分开 thread，算子之间不共享上下文。控制器最多并发推进 4 个算子。每张物理卡的精度和计时共用一个验证槽。跨卡用例先完成全部精度检查。

```text
核验 V0 五例基线 -> 源码策略 -> child 实施 -> 五例精度 -> 五例时延
                         ^                         |
                         +---- 剩余轮次从最佳版继续 ----+
```

独立 run 和 batch 在基线通过后默认进行 10 轮规划。正式代际实验每题 5 轮。每轮有收益才更新最佳版本。无策略、持平、变慢、精度失败或编译修复用尽都计入一轮，下一轮从最佳版本重新规划。编译修复每轮最多 3 次，不额外占规划轮数。全部规划轮次因编译或精度失败受阻时记录 implementation_blocked。基线失败、环境或计时故障、运行错误及预算耗尽可提前结束。批量失败记录阶段后继续下一算子。

## 结果与边界

单题保留 task.json、pinned.json、knowledge-lock.json、rsi/state.sqlite、attempts/、plans/、receipts/、evidence/、summary.json 和最佳补丁。批次按 queue.json 与 progress.json 恢复。长期经验只采用经发布和冻结的结构化提示，无数据时允许为空。对照实验不注入长期经验。

## 代际实验

`generations` 按一代 60 题、每题 5 轮执行。每完成一代执行一次 Agent RSI，每累计两次 Agent RSI，用这两代完整归档执行一次 Model RSI。自动审核并按有效新增样本门槛训练策略 LoRA，保留候选，不自动切换推理模型。独立短批次不计入。当前代冻结模型名和四层 Agent 输入。非空策略在 experiment 中写出可复核预测。每次修复沿用原假设。反思及候选经验仅用作待核查线索。禁止更改官方契约、设备验证器或接受规则。每代全部结束后统一评估当代 Agent，首代只建立参照。用全部 60 题的经验生成候选，下一代实际运行结束后再判定。禁止额外加跑对照，算子最佳补丁独立继承。
