---
name: ops-perf-implementation
description: 实施已选定的 AscendC / CANNBot-DSL 优化方案，完成试测、候选选择和最终回归。仅由 ops-perf-optimize 工作流派发时使用。
---

# 实施验证

在派发的 `CODE_DIR` 中实施本轮方案。输入是 `analysis.md`、`implementation-contract-<scheme_id>.json`、冻结 scope、当前基线与用例；从通用信封和 `workflow_state.py inspect` 取得路径、backend、目标 SoC 与恢复点。

修改范围、公开接口和非目标路径按契约及 `$WORKFLOW_ROOT/workflows/references/source-isolation.md` 执行。在约定工作区探索，正式测量及后续依赖的版本保存提交。

同轮单派发时，先复核 `inspect.search.pending_candidates` 和上轮选择结果，按[搜索决策](../ops-perf-acceptance-criteria/references/architecture-search.md#候选前沿与搜索执行frontier)交付本轮候选清单，交主 Agent 登记。

## 实现约束

- kernel 侧读取 tiling 必须使用 `GET_TILING_DATA` / `GET_TILING_DATA_WITH_STRUCT`（新 TilingData 结构用 `GET_TILING_DATA_WITH_STRUCT(<结构>, td, tiling)`），禁止用 `reinterpret_cast<const __gm__ <TilingData>*>(tiling)` 或等价的裸 `__gm__` 指针强转直接解引用 `tiling`。ACLNN 预编译路径传入的是有效 GM 指针，但 GE/TBE JIT 动态图路径会把 tiling 字段作为编译期常量注入，裸解引用会访问无效 GM 地址并触发 AI Core 越界（`error code = 271`）；存在冻结 GEIR 用例时该路径必须保持全绿。

## 实施循环

1. 复用基线的构建和测试入口，源码变化后优先在新目录构建，核对实际构建、安装与加载产物。按冻结的计算映射、精度路径与流水完成方案修改。契约中的 `implementation_mode=exact` / `substitution_policy=forbidden` 仅约束按冻结方案忠实实现、不替换 route，**不等同于输出逐位一致**（除非用户或算子原契约显式要求逐位一致）。对于核内按行/按元素并行改写，每核分配的工作量超过单核线程数（如每核 > 512 行）时必须使用跨步循环完整覆盖全部合法元素，禁止改写为单次 `if (lane < count)` 判断导致超界整行静默漏算。工程实际情况与方案有差异时，在契约范围内调整实现并记录原因；需要改变引擎、必要补偿/舍入特征或 scope 时交回主 Agent。
2. 用原 golden 对改动相关的代表 case 冒烟（涉及核内并行切分改写时须同时覆盖“每核工作量等于单核线程数”与“多一行/多一元素”边界并逐行/全量比对），短测性能，根据结果继续修正或保留该次探索。执行 TTK/构建时严格遵守信封中的 `RESOURCE_DISCIPLINE`。
3. 对准备保留的版本完成冻结功能子集、变更相关的序列测试、实际构建/加载身份和符合性检查；引擎迁移须核对实际生成代码的计算与精度路径，证据要求见下文候选选择参考。
4. 按当前性能标准与原版比较，分开记录探索起点和最佳合格版本。源码、构建、加载、集合和协议一致时复用已有结果。

候选选择、工具接口和最终全集验收见 [selection-and-final.md](references/selection-and-final.md)。实施产物写入 `implementation/roundN/`。主 Agent 根据交接结果登记状态并决定下一步。

## 按问题使用工具

| 当前问题 | 入口 |
|---|---|
| 功能、性能采集与效果判定 | `ops-perf-acceptance-criteria`；[精度规则](../ops-perf-acceptance-criteria/references/precision-policy.md) |
| AscendC 构建与测试 | 基线已有 harness、TTK 标准技能；数值故障使用 `ascendc-precision-debug` |
| DSL 编译、加载与测试 | [DSL 共享契约](../ops-perf-acceptance-criteria/references/cannbot-dsl.md)，原 pytest/checker/golden；保留 `dsl-compile-evidence.json` |
| 实现或 API 证据缺口 | 方案已有 `kb_cards`、已启用的 `knowledge-query`、目标 SDK 与 `ascendc-docs-search` |
| 同步、资源复用问题 | `ascendc-sync-audit`，结合变更路径的实际测试 |
| 流水、tiling 或优化写法 | `ascendc-perf-optimize`、`ascendc-performance-best-practices`；DSL 使用 `cannbot-dsl-best-practice` |

交接说明实际修改、自检命令与结果、方案偏差和未决问题，并引用源码 commit、构建/加载身份及原始测试与性能结果。

启用 compiler-report 时，按[执行证据约定](../ops-profiling-report/tools/tool-compiler-report/references/execution-evidence.md)交接已验证的故障根因。
