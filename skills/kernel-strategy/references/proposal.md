# 算子优化实验协议 v3

每轮只交付一份决策。用 input.case_ids 里的字符串编号关联实测，不得写入程序分支。非空时另交资源证明 planning.json。下列字段均必填，禁止添加字段。示意文本须替换为当前项目的事实，编号仅示范单例。

```json
{
  "version": 3,
  "observations": [{"case": "1", "signal": "父版观测值、采样波动或相对同例退化，注明局限"}],
  "alternatives": [{"mechanism": "消除哪一类开销", "tradeoff": "新增代价或不可行的条件"}],
  "choice": 0,
  "reason": "为什么该方向优先，如何区别于已试设计",
  "next_check": "若预测落空，下一轮核对什么",
  "design": {
    "optimization": {
      "primary": "data_transfer",
      "supporting": ["tiling"],
      "bottleneck": {
        "category": "dma_fragmentation",
        "confidence": "medium",
        "evidence": ["引用已核验的观测和源码证据，并注明缺失数据"]
      },
      "resources": ["MTE2", "UB"],
      "mechanism": "合并连续行的搬入",
      "expected_effects": [{"metric": "dma_bursts", "direction": "decrease"}],
      "tradeoff": "合并行需要额外的片上空间"
    },
    "task": "数学语义和合法输入范围",
    "current": "从输入到输出的当前执行路径",
    "problem": "可定位的结构开销和工作量公式",
    "solution": "主改动和不可拆分的必要联动",
    "derivation": "参数、资源与完整工作量推导",
    "boundaries": "动态边界、同步和所有权证明",
    "evidence": [{"symbol": "op_kernel/file.cpp::function", "fact": "源码事实", "cost": "静态成本公式"}],
    "edits": [{"target": "op_kernel/file.cpp::function", "before": "可定位的原结构", "after": "确定的新结构"}],
    "invariants": [{"object": "输出所有权", "constraint": "修改后仍必须成立的条件"}]
  },
  "experiment": {
    "hypothesis": "减少某项工作将影响哪些规模的输入",
    "bottleneck": "待检验的限制因素与证据强度",
    "risk": "预期在哪类输入上新增负担",
    "validation": "逐例与父版本比较，明确预期变化",
    "falsifier": "什么观测将推翻该假设",
    "effects": {"1": "faster"}
  }
}
```

- observations 至少一条。alternatives 列出 1 至 3 个不同机制。连续两轮无收益时优先比较两个不同方向，允许写出因契约不足被排除的方向。choice 使用从零计数的索引。不要把多种独立机制打包实施。
- 无可实施方案时 choice、design、experiment 都是 JSON null。其余字段完整保留，注明已排除方向和需要新增的证据，不生成 planning.json。明确标量链、窗口计算等未解决发现及阻塞原因。
- 除 optimization 外，design 只写可由源码和形状验证的事实。六个说明字段各 10 至 590 字，单行，不写标签、不写测量和猜测。机制见下文。只把直接修改的真实符号列入 edits。before 的数字须在目标正文中可定位。invariants 写约束。控制器拼接字段，正文勿嵌入分隔符 ` | ` 和 ` -> `。每条拼接后 evidence 和 edits 为 15 至 500 字，invariants 为 10 至 400 字。
- experiment.effects 必须完整覆盖 case_ids，方向只取 faster、slower 或 tie，相对当前父版。每个说明为非空单行文本，最长 600 字。实测值只放在 observations，optimization 可引用观测并写预期方向。模型不手写设备兼容字段。

## 机制与证据

从 knowledge_contract.core.taxonomy 的 mechanisms 取一个 primary 和零个或多个必要的 supporting，按名称排列辅助项，互不重复。瓶颈 category 取 routes 键，confidence 为 low、medium 或 high。resources 和 evidence 均为非空去重单行文本数组。expected_effects 每个指标只写一次，方向为 increase 或 decrease。涉及九项工作量的方向须与 planning 一致。逐例时延预测仍写 experiment.effects。

清单无法描述的新机制可用 experimental:snake_case 作为主项，冒号后为 3 到 48 位小写字母、数字和下划线，首位为字母。描述适用前提、代价与可观测反例，不得通过换名绕过 Cube、流水或同步证明。新机制只生成待验证经验。

planning 的九项总量相同必须增加 impact，其他情况可选。示意如下，按实际符号给出可复核依据。

```json
{"impact":{"metric":"peak_core_work","before":"最重核处理 12 个等长任务","after":"最重核处理 8 个等长任务","proof":"Process 的 32 个等长任务按四核轮转，每核 8 个","risk":"任务重排可能破坏输入局部性"}}
```

metric 可取 critical_path、peak_core_work、bank_contention、reuse_distance、instruction_path、peak_storage。仅减少峰值空间时还须说明解除了哪项执行限制。单引擎 available_cores 与本次同引擎探测值一致。mixed 明确 AIC/AIV 两侧核组映射。

## 可选的分支延续

仅当 search.branch 非空，且能解释如何保留局部收益并修复退化时，可在 V3 非空提案顶层添加整数 continue_from，值必须等于 branch.attempt。其余情况省略该字段。只读取输入中的差异，禁止浏览历史目录。实施将从该补丁开始。相对当前最佳父版写完整的设计、工作量和预测，edits 必须覆盖 branch.targets 和新改动。禁止针对测试数据特判。
