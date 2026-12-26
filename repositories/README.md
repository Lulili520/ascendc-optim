# 算子源码仓库

四个子目录各自保留 Git 历史。父项目记录 [提交号](lock.json)、[题库文件校验表](snapshot.sha256) 和 [AOA 源码摘要](aoa.json)，忽略第三方工作树。上游源码、协议和 Golden 只读，请在实验副本中编辑。

| 目录与上游 | 在本项目的用途 |
|---|---|
| [cann-bench](https://gitcode.com/cann/cann-bench) | 官方评测器、Direct Launch 构建模板、性能采集和 Git 版 Golden 对照。实测使用[官网题库](https://cannbench.com/benchmarks/official-tasks)的 Golden 和输入 |
| [cannbench-operator-solutions](https://github.com/ai-jiaqian/cannbench-operator-solutions) | jiaqian 发布的 39 个独立实现。使用原始任务的只读快照，保留已有 Exp 基线 |
| [aoa-cannbench-auto](https://gitcode.com/yan-wenshu/aoa-cannbench-auto) | 两套各 60 题的 950DT 工程。按下文规则选择一套可定位的 Direct Launch 源码 |
| [cannbench-dsl](https://gitcode.com/PerrySkywalker/cannbench-dsl) | 950PR 的联合源码、打包脚本及上游验证资料，含 50 个原生 SIMT 和 10 个 DSL 实现。供查阅和联合打包，不接入 Direct Launch 编译链 |

## 选择基线

`./cannbench.sh sources Exp` 可显示选中的工程、原始任务号、代码位置及其他参考实现。`auto` 根据题库清单优先选择 jiaqian，其余 21 题选择 aoa。构建或测量失败后不会自动换实现。

`--source aoa` 默认选用仓库的 `AOA1.0` 子目录。下列两项采用同仓库 `AOA` 子目录，实际路径可在批次和测量记录中查看。

- LinearCrossEntropy 的另一套工程要求外部 `.cannbot` 目录。选中的工程随附 `csrc/compat` 下的 Blaze 和 tensor_api 头文件。
- FlashAttentionScoreGradEnhance 的两份上游通过记录分别为 18/20 和 20/20，选择记录完整的那份。此记录不代表本机实测。

## 恢复与校验

在项目根目录运行 `python repositories/restore.py`，只拉取缺失的固定提交。已有仓库的提交号不同会停止，避免覆盖本地工作。若题库目录不存在，会下载并核对官网参考包，恢复运行所需的最小文件集。已有的完整 `kernel/CANNBench/v2.1.1` 原样保留。最后运行 `./cannbench.sh doctor`。

不同社区工程的授权范围、硬件适配和通过情况各异。对外提交时请核对许可证、署名要求和竞赛规则。不要将社区原始实现或回放成绩标注为本项目的优化成果。
