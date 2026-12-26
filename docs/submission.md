# CANNBench 950DT 私有评测

[submit.sh](../submit.sh) 支持单算子和首批 10 题，目标固定为 950DT、官方标准集、私有可见。一次调用默认仅打包。私有任务用于检查构建、精度和分数，不进入公开排行榜。提交的内容为上游公开基线，未应用本机 RSI 实验的补丁。

## 以 Exp 为例

在项目根目录运行。离线打包使用 Git、Bash 和 Python，依赖[源码仓库](../repositories/README.md)中固定的 AOA 与官方评测器提交。联网命令复用当前账号的 `~/.config/benchsite/token` 和 `~/.config/benchsite/scheme`。凭据不进入源码包。可在 [CANNBench 提交页](https://cannbench.com/submit) 检查方案。

```bash
./submit.sh Exp
./submit.sh Exp --check
```

查看 `remaining` 剩余额度、`cost` 预计消耗、`cases` 标准集用例数、`online` 对应方案和评测版本的在线 950DT 数及 `independent_online` 独立环境在线数。Exp 单题预计消耗一份额度。实际消耗以网站受理回执为准。

**下面两条命令只选一条执行。** 如果所有设备都是第三方独立环境，平台要求明确同意将源码交给该环境执行。请先核对源码来源和许可，仅在接受该条件时使用第二条。

```bash
./submit.sh Exp --send
./submit.sh Exp --send --consent
```

没有在线资源时默认停止。可在所选命令末尾加 `--wait-minutes 5`，进程会在前台每分钟查询资源，发现可用资源后提交一次。未同意独立环境时不会发送授权字段。命令不会切换硬件、公开源码或提交其他题目。

```bash
./submit.sh Exp --status
```

受理后返回任务链接。查分时按任务 ID 核对版本、硬件、算子、标准集和私有可见性。完成后查看 `score_valid`、`overall_score`、`passed_cases` 和 `total_cases`。排队中或没有有效分数时，以网站任务详情为准。

## 首批 10 题

`--first-ten` 按题库顺序选出 10 个不同算子，共 200 个标准用例。每个算子预计计 1 份额度，完整批次预计共用 10 份。以下各行可单独运行。仅在授权第三方独立环境处理这批源码时执行带 `--consent` 的命令。

```bash
./submit.sh --first-ten                  # 本地生成 5 份可上传 ZIP
./submit.sh --first-ten --check          # 各组的用例数、额度与设备预检
./submit.sh --first-ten --send --consent # 逐组提交，遇到拒绝或不确定结果时停止
./submit.sh --first-ten --status         # 查已经受理的任务
```

| 组 | 算子 | 预计额度 |
|---|---|---:|
| 1 | Exp、SwiGlu | 2 |
| 2 | ApplyRotaryPosEmb、CrossEntropyLoss | 2 |
| 3 | ArgMax | 1 |
| 4 | Cummin、DynamicQuant | 2 |
| 5 | Gather、Gcd、GridSampler3D | 3 |

ArgMax 有独立的向量源码编译选项，单独构建。其他组共享一致的构建模板和 Python 初始化代码，按原样保留各自的 Kernel、插件和导出函数。使用官方 Direct Launch 模板补齐上游缺少的 `csrc/ops/CMakeLists.txt`。同组编译失败会影响该组全部算子。

恢复批次时使用同一条 `--first-ten --send` 命令和已同意的授权选项。同一包有受理回执时跳过。若有 `pending.json`，先核对网站任务和额度。单题包与多题包的摘要不同，切换命令前应确认不会重复提交同一题。

## 文件和异常处理

记录保存在 `runs/submissions/950dt/<评测版本>/<算子>/<包摘要前16位>/`。

| 文件 | 用途 |
|---|---|
| `950dt-exp.zip`、`manifest.json` | 可上传源码、上游提交号、文件清单和 SHA-256 |
| `preflight.json` | 最近一次资源和额度检查 |
| `receipt.json` | 平台受理后的任务 ID、链接和剩余额度。同一个包再次执行提交命令会返回已有回执 |
| `status.json`、`cases.json` | 查询到的任务状态、分数和逐例时延 |
| `rejection.json` | 平台明确拒绝的原因。资源恢复后可重新预检 |
| `pending.json` | 已开始请求且受理结果未知。先到[任务工作区](https://cannbench.com/workspace/jobs)核对，防止重复扣费 |

提交器只打包指定算子的公开工程、构建文件、许可与来源说明。默认使用 AOA1.0。LinearCrossEntropy、FlashAttentionScoreGradEnhance 沿用项目的 AOA 选择规则。GroupedMatmul、GroupedMatmulSwigluQuant、LactTttChunk 使用 AOA 的独立工程，避开 AOA1.0 合并头文件的控制字符问题。LactTttChunk 的打包副本还修正了两个头文件内的 Doxygen 注释转义，保留计算代码和只读仓库。ZIP 格式校验不能代替 950DT 的编译和真机验证。
