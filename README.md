# AscendC Optim

用 `./cannbench.sh` 管理 CANNBench 算子实验。OpenRSI 负责实验预算、Agent 调度、断点恢复和结果复核。主控机运行 Codex，设备机只做构建、精度验证和时延采集。可以在一台昇腾主机上运行，也可以通过 SSH 使用远端 NPU。本地实验入口 `./cannbench.sh` 不读取网站账号。线上私有评测使用独立入口 [submit.sh](docs/submission.md)。

## 双层 RSI

[算子实验设计 v3](docs/strategy-v3.md) 说明从逐例观测、备选机制、可证伪预测到代末评估的流程。

运行 `./cannbench.sh generations --dry-run` 预览 60 个算子、各 10 轮、四卡映射和代际预算。每代 600 轮全部结束后统一评估本代，用全部 60 个算子的经验生成下一代候选。候选直接参加下一代正常优化，无额外对照。新一代继承各算子的最佳补丁和实测证据。见[代际实验指南](docs/generations.md)。

## 实时时延看板

```bash
./cannbench.sh dashboard runs/ascendc/kernel-rsi-v4 --port 8765
```

在主控机访问 [本地看板](http://127.0.0.1:8765/)。通过 VS Code Remote SSH 使用时，在端口面板转发主控机的 8765 端口。看板只读实验目录，自动跟踪最新代。首屏内嵌快照，后台每秒检查新增记录。浏览器通过 SSE 收取变化的算子和新增轮次。断线后可续传最近 128 次更新，超出记录范围或切换代时重新同步快照。也可直接指定某个 `generation_000` 目录。追加第二个路径 `latency.html` 可导出可离线打开的静态快照。

公开分享时，在主控实例的可用映射端口启动独立的脱敏服务。

```bash
./cannbench.sh dashboard runs/ascendc/kernel-rsi-v4 --port 6008 --public-view --expose
```

使用实例提供的 6008 HTTPS 地址访问。该服务免登录，任何得到地址的人均可查看算子名、状态、逐轮时延和采纳结果。仅在 `--public-view` 下允许 `--expose`。本地完整看板仍限回环地址。实例停止或映射变更时需检查服务和访问地址。

每轮写入 `reflection.json` 后，看板按源码、设备和用例核对测量回执，显示首测时延、复测值和最终采纳状态。单例为 CANNBench 的 `elapsed_us`，五例综合值为几何平均。未测轮次仅延续保留版本。第 0 代未启动算子使用匹配注册表的 V0 基线。运行阶段根据本地文件推断，停止后保留已完成的记录。看板不调度实验，不连接设备。

## 系统结构

首次优化先读[算子知识库](knowledge/README.md)。[技能](skills/README.md)定义各阶段如何执行，[提示词](prompts/)描述本次任务，[记忆](memory/README.md)存放后续实验的版本化经验。

```text
ascendc-optim/
├── skills/       规划、实施、精度和时延
├── knowledge/    版本化的初始领域知识
├── memory/       实验经验与争议记录
├── prompts/      各阶段任务模板
└── src/          OpenRSI 运行代码
```

[模块与数据流](docs/architecture.md) 说明一次实验怎样从原始源码走到最佳补丁，以及修改每条规则时应查看的代码。

```text
src/open_science/
├── cli/          命令、参数和终端输出
├── cannbench/    题库、公开用例与基线来源
├── generations/  快照、代际调度、经验归纳与整代评估
├── experiments/  单题、批量、对照实验和停止条件
├── agents/       规划、实施与版本选择
├── knowledge/    加载领域知识、筛选条目和管理经验
├── ascendc/      补丁约束、设备运行和测量复核
├── reporting/    实验摘要、最佳补丁与证据汇总
├── core/         数据契约、指标和组件接口
└── engine/       轮次、预算、状态存储和恢复
```

## 先检查源码和计划

已配置的工作区可以直接运行以下离线命令。首次从 Git 检出请先阅读[环境与源码恢复](docs/openrsi.md)。

```bash
./cannbench.sh doctor
./cannbench.sh sources Exp
./cannbench.sh list
./cannbench.sh plan --all --output runs/plans/coverage.json
./cannbench.sh batch --all --dry-run
./cannbench.sh replay
```

- [源码目录](repositories/README.md)管理四个独立的 Git 仓库。60 个算子共 1,200 个公开用例。原始来源目录包含 39 个 jiaqian 默认实现和 21 个 AOA 默认实现。910B2C 的 V0 单独固定来源，NMS 使用 AOA。用 `--source aoa` 可为全部 60 题显式选择 AOA 工程。V0 已在 910B2C 上通过每题五例，共 300 例。
- `plan` 按形状、类型、尾块和属性选择优化用例，并预留选版和复核用例。`batch --dry-run` 展示每题固定五例及源码指纹，两者均不触发 Agent。离线回放只检查测量证据和空策略停止逻辑，结果标记为 `mock`。
- [实验使用指南](docs/openrsi.md)说明远端部署、单题优化、批量续跑、跨用例复核和证据汇总。

## 950DT 线上私有评测

```bash
./submit.sh Exp             # 离线生成一个 ZIP
./submit.sh Exp --check     # 查询额度、版本和设备，不上传
./submit.sh Exp --status    # 已提交后查进度和分数
./submit.sh --first-ten     # 离线打包首批 10 题
./submit.sh --first-ten --status  # 汇总首批各组的状态
```

正式提交使用 `--send`。涉及第三方独立环境时需要明确同意。详见 [950DT 提交指南](docs/submission.md)。提交包使用锁定的 AOA 社区基线，与本地优化、断点恢复和设备评测预算相互独立。

## 在设备上运行

下列命令会使用 NPU。优化需要主控机已登录 Codex。远端执行时先按指南部署，再指定 `--host`。

```bash
# 只验证一个原始实现
./cannbench.sh baseline Exp --case 12

# 复用 V0 记录，推进一轮，再从同一个实验恢复
./cannbench.sh run Exp --steps 1 --output runs/exp
./cannbench.sh resume runs/exp

# 每个算子单独计量预算，批次中断后用原命令恢复
./cannbench.sh batch Exp SwiGlu --output runs/pair
./cannbench.sh report runs/pair
```

## 优化决策

| 阶段 | 控制器执行的操作 |
|---|---|
| [基线](src/open_science/ascendc/live.py) | 绑定上游提交号、源码、设备、环境、用例和计时协议，复核已采集的五例记录 |
| [Idea](src/open_science/agents/idea.py) | 读取完整源码、硬件及全部公开形状，冻结优化策略与静态工作量证明 |
| [Exec](src/open_science/agents/execute.py) | 在独立子版本实施策略，只改已有 `op_kernel/` 源文件，生成相对基线的补丁 |
| [设备验证](src/open_science/ascendc/npu/worker.py) | 通过唯一设备锁串行验精度和性能，保存五次原始采样及操作回执 |
| [复核](src/open_science/ascendc/evaluator.py) | 复算每次调用的全部 Kernel 总时延和中位数，验证精度标记、指纹及设备回执 |
| [Evolve](src/open_science/agents/evolve.py) | 综合提速且各例退化不超过 5% 才更新最佳版本，每轮都从当前最佳版本继续 |

基线通过后固定规划 10 轮。无策略、持平或变慢也计一轮，保留当前最佳版本。每轮最多修复编译错误 3 次，故障或预算耗尽可提前结束。代码契约见 [AGENTS.md](AGENTS.md)。主控的 `summary.json`、`best.json` 和 `best.patch` 分别记录决策、可复核补丁与源码差异。五例结果仅用于本地选版。完整一代结束后可用 [verify-all](docs/generations.md#最终复核) 复用五例并补测其余 15 例。

## CANNBench 统一入口

`./cannbench.sh` 只启动 OpenRSI。单个算子名等价于 `run`，加 `--baseline` 等价于 `baseline`。多个算子名走 `batch`。默认优化使用 910B2C 已验证的 V0 源码与每个算子固定的 5 个代表用例。指定 `--case` 或显式选择 `--source aoa`、`--source jiaqian` 可独立运行单例。简写省略输出目录时在 `runs/ascendc/` 下新建带时间戳的实验。

```bash
./cannbench.sh Exp --output runs/exp
./cannbench.sh Exp SwiGlu --case 1 --output runs/pair
```

启动时校验 V0 指纹、设备环境和已有精度与时延证据，复用通过校验的基线。第 1 轮从规划 Agent 生成优化想法开始。五例精度全部通过后再逐例计时。每例以五次调用总耗时的中位数计分。五例时延几何平均值须低于父版，每例相对父版和固定 V0 的时延增幅均不得超过 5%。综合时延下降不超过 1% 时复测一次，确认通过后采用首测成绩。单题中断后用 `./cannbench.sh resume runs/exp`，批次用原命令和原输出目录继续。

参阅[本地设备验证](docs/cannbench_local.md)。

## 知识迭代

用 `./cannbench.sh learn runs` 预览已验证的经验，追加 `--publish` 发布给后续实验。冲突提示自动停用，支持独立复测与版本回滚。参阅[知识与实验记忆](docs/knowledge.md)。
