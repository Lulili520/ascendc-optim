# OpenRSI 知识与实验记忆

代际模式使用独立冻结副本和候选验收，见[代际实验指南](generations.md)。下文介绍普通实验的手动发布路径。

## 各层的职责

| 层 | 位置 | 更新方式 |
|---|---|---|
| Policy | [AGENTS.md](../AGENTS.md) | 项目维护者审查验证与修改边界 |
| Skill | [skills](../skills/) | 维护各阶段的方法和校验器 |
| Prompt | [prompts](../prompts/) | 单独修改规划、实施、编译修复的任务提示 |
| Knowledge | [算子知识库](../knowledge/README.md) | 维护架构、API、算法和静态工作量约束 |
| Memory | 实验目录和本机 `memory/versions/` | 用 `learn` 复核、合并、发布实验观察 |
| Context | 各轮的 `*.planning.input.json` | 组合源码、设备、用例、相关章节与复核提示 |

OpenRSI 向 Codex 显式传入技能文件的绝对路径。移动技能时需同步修改主控、设备清单、校验器和相对引用。Codex 的[自动发现目录](https://learn.chatgpt.com/docs/build-skills)独立于此加载方式。

## 从实验到下一次规划

```bash
./cannbench.sh report runs
./cannbench.sh learn runs
./cannbench.sh learn runs --publish
```

`report` 生成供人查阅的实验关系图，可独立使用。`learn` 直接从指定目录内的 OpenRSI 归档复核测量请求、精度通过标记、五对 CSV、时延、父子版本及冻结策略。请使用可信的主控实验目录。模拟回放、仅基线、固定补丁复核和没有成功测量的候选不产生性能经验。单次运行中的编译和精度反馈仍交给原重规划逻辑。

默认仅预览统计，`--publish` 才把新证据合并到当前版本。重复导入相同运行和操作不会增加票数。若归档校验失败，发布中止，当前版本不变。版本保存在本机 `memory/versions/<摘要>.json`，`memory/active.json` 指向当前版本。备份实验时请一并保留整个 `memory/` 目录。

条目按测量身份、父源码指纹和整组优化类别划分。测量身份绑定算子、用例、上游来源、设备环境和计时协议。不同参数的组合仍可能落入同一组，所以经验只用于提醒检查相关开销，不能证明单项改动的因果关系。

| 状态 | 条件 | 规划行为 |
|---|---|---|
| pending | 少于两次独立运行，或全部持平 | 不提供提示 |
| active | 至少两个不同运行 ID，全部变快或全部变慢 | 提醒核查适用条件或额外开销 |
| disputed | 同一组出现不同方向，含持平 | 停用提示，输出争议 ID |

两次一致是启发式门槛，无法证明统计显著性。默认五例须全部通过精度，版本判定遵循[五例规则](generations.md)。复测未确认的结果保留在实验记录中，不发布为方向性经验。显式单例须严格下降。新实验只接收预定义检查项，模型不读取其他实验的源码、时延或自由文本。当前采用显式发布，实验本身不会改写 Skill、Prompt、领域约束或评测规则。

## 反例与版本切换

若原先两次变快，下一次变慢，发布后这组提示转为 disputed。审查组合差异和原始证据后，可以开启独立复测。

```bash
./cannbench.sh learn --retest "$ITEM_ID"
./cannbench.sh learn runs/new-experiments --publish
./cannbench.sh learn --activate "$VERSION"
```

`ITEM_ID` 取自已发布结果的 `disputed`。复测命令立即建立新版本，把当前该组的证据标记为 retired，保留原始事实。它不启动设备。请用新运行的归档复测，重复导入已归档证据不会让它们重新计票。两次新的同向结果可以形成相反的提示。最后一条命令仅在需要回滚时使用，`VERSION` 取自已发布版本的 `version` 或 `previous`。切换后从所选版本继续合并。

## 实验隔离

新建单题或批次中的每个单题时，主控将当前经验版本及匹配条目复制到 `knowledge-lock.json`，并将其摘要写入 `pinned.json`。每轮只取父源码指纹匹配的条目。恢复使用原实验的副本。对照实验 study、基线和固定补丁验证不注入长期经验。批次中途发布新版本可能影响尚未启动的单题。

Prompt、AGENTS.md、Skill、领域知识与主控仍按内容指纹检查。若修改这些文件，恢复需回到原版本。引入经验快照前的旧实验应使用原主控恢复。

## 如何修改下一轮 Agent 的行为

- 反复漏查某项成本时，先检查 [Skill](../skills/README.md) 的操作流程和校验器。按 [Agent Skills 规范](https://agentskills.io/specification) 将触发条件放入描述，具体方法按需引用。
- 若 Agent 混淆输入、权限或交付物，调整[共用边界](../prompts/common.md)或对应阶段的提示。参考 [OpenAI 提示词指南](https://developers.openai.com/api/docs/guides/prompt-engineering/) 分开任务说明和上下文。主控按共用边界、单阶段模板的顺序组装指令，另行给出阶段 JSON 路径。
- API 或架构约束有误时，修订知识条目、版本和来源，补充选取测试。规划通过 `knowledge_contract` 接收匹配的章节。实施按冻结目标查阅文件，编译修复另附诊断表。
- 实验中的反例先进入 [Memory](../memory/README.md)。借鉴 [Reflexion](https://arxiv.org/abs/2303.11366) 将反馈用于后续尝试的思路，本项目用预先审查的复核问题传递反馈。修改问题后，已启动的单题继续使用冻结文本。规则由代码版本管理，回滚证据版本只切换实验事实。

例如某次双缓冲改动变慢，先查是否增加 UB 占用或引入等待。两个独立实验同向后，新规划可收到该问题。若发现知识把队列深度误当缓冲块数，应核对 SDK 和官方文档再修订知识。单次时延不能推翻 API 契约。

## 更新算子知识 3.0

新增专题时，先在 `knowledge/algorithm/` 说明适用域、推导、失效条件和代价，再按证据类别登记到 `manifest.json` 的 modules。官方接口引用放入 `sources.json`，标明产品和版本。为固定题库中的每个算子维护 `semantics/operators.json`，将检查项关联到题目说明。算法专题和策略输出枚举分别维护。

有反例时保留原始证据，先区分架构差异、版本差异、题目语义与工作量假设。通用规则不成立时限定适用条件或停用，补反例测试并更新版本。运行 `./cannbench.sh doctor` 检查专题、来源及题目映射，运行 `PYTHONPATH=src .venv/bin/python -B -m pytest -q tests/cannbot/test_knowledge.py` 核对真实源码选择。实验恢复仍核对整个知识目录指纹，切换版本前需留存对应工程。上述命令均不发起设备评测。
