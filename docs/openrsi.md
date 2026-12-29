# OpenRSI 算子实验

跨算子进化请使用 [generations](generations.md)。下文的单题和普通批次命令独立运行。

本项目自带 OpenRSI 引擎、四个算子技能、架构知识和题库恢复工具，可独立运行。参阅[模块与数据流](architecture.md)了解从选题到验证的完整流程。

## 主控环境

本机统一使用 Python 3.12。只运行主控时也支持 Python 3.11。需要本地 Qwen 时，在项目根目录执行 [部署脚本](../deploy/README.md) 的 `setup` 即可安装全部依赖，再从恢复题库开始。本机已有 `.venv` 和完整题库时，直接从 `doctor` 开始。首次检出时执行以下命令。设备机先激活 `/data/lu/activate_evokernel.sh`，无卡主控机可以直接使用自己的 Python。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python repositories/restore.py
./cannbench.sh doctor
./cannbench.sh sources LinearCrossEntropy
./cannbench.sh list --source aoa
```

`ASCEND_RSI_PYTHON` 可指定主控解释器。设备工具使用激活脚本提供的独立解释器。主控机需要 Codex 登录才能执行真实规划和实施。离线命令、只测基线和固定补丁复核都无需模型。

## 计划和预览

算子名简写也由 OpenRSI 处理。单题进入 `run` 或 `baseline`，多题进入 `batch`，默认优化使用 910B2C 已验证的 V0 源码与每个算子固定的 5 个代表用例。指定 `--case` 或显式选择 `--source aoa`、`--source jiaqian` 可独立运行单例。使用 `--dry-run` 可预览任务。没有指定输出目录的简写会为真机实验新建时间戳目录。

```bash
./cannbench.sh plan Exp Softmax --targets 2
./cannbench.sh batch --all --dry-run
./cannbench.sh replay
```

`plan` 比较按顺序取样与按输入特征覆盖取样。默认每种方法选 2 个目标用例，在 2、6 号用例上比较候选，最终只将选中的固定补丁送到 1、3、15、19 号用例复核。三组用例相互隔离。对应真实对照实验由 `study` 重新生成并冻结同样的设计，多次运行单题实验、选版和复核，成本高于 `batch`。

## 默认五例评估

`./cannbench.sh batch --all --dry-run` 可预览 60 组用例、来源与源码指纹。主控从 `ports/910b2c/v0.json.gz` 读取 300 条实测记录，按清单恢复源码，复核官方用例、设备环境、精度回执及原始 CSV。任何一项不匹配都会阻止复用。当前设备运行包路径为 `/data/lu/ascendc-optim/device-generations-v2`，使用 `--remote-root` 或 `ASCEND_REMOTE_ROOT` 指定。

五例精度全部通过后再逐例计时。每例以五次调用总耗时的中位数计分。五例时延几何平均值须低于父版，每例相对父版和固定 V0 的增幅均不得超过 5%。降幅在 0 到 1% 之间（含 1%，不含 0）时复测一次，复测也须通过上述条件，成绩沿用首测。同卡同版本复用动态库，跨卡分别验证。失败或缺失任何一例均无法形成有效综合成绩。默认 10 轮规划，第一轮直接读取已验证的 V0 生成策略。

`summary.json` 的 `cases` 给出固定编号，`case` 是规划主例。`baseline_us` 和 `best_us` 为五例时延几何均值。`history[].panel` 保存各例设备、测量 ID、采样、变化百分比和退化标记。下一轮从 `performance_context.json` 读取历次试验与逐例变化。判定以主控综合结果为准，设备单例的 `panel_pending` 表示等待综合判定。

`baseline` 单独实测原始来源，`study` 保持用例隔离，`verify` 可在指定用例上用 V0 和最佳补丁独立复核。

## 设备连接

本机有 NPU 时无需部署。远端模式使用已有的 SSH 配置别名，要求能以 BatchMode 登录。可通过 `ASCEND_SSH_CONFIG` 指定私有配置，切勿把密钥、密码或令牌写入仓库。设备端需要 Bash、tar、sha256sum、Python 3.11 以上、CANN、Bisheng、PyTorch、torch_npu、PyYAML、NumPy、npu-smi 及 [构建依赖](cannbench_local.md)。设备上应有 `/data/lu/activate_evokernel.sh`。

以下部署命令会写入远端并校验文件。每个设备运行目录只部署一次，已有目录不覆盖。部署包包含固定的设备工具、校验器、基线源码、必要的只读头文件和官方评测依赖，不包含 Git 历史、主控模型凭据、实验日志或提交配置。默认安装到 `/data/lu/ascendc-optim/device`。切换设备代码时可用 `ASCEND_REMOTE_ROOT` 指定新的绝对路径，避免在同一张卡并发使用多个部署目录。

```bash
export ASCEND_HOST=npu910
./cannbench.sh deploy
./cannbench.sh check
```

每次也可以用 `--host npu910` 指定设备。取消环境变量后使用本机。设备进程使用进程内编号 0，实际物理卡号见测量记录的 runtime.identity.physical_npu。现有架构知识支持 910B 和 Ascend910_93 的策略阶段。950 目前只支持尝试基线，缺少 dav-3510 策略契约。部分社区实现面向 950DT，即使本机有完整源码，910B 上仍可能因指令、依赖或接口不同而无法运行。

### 限定评测用卡

当前八卡主机的 `/data/lu/activate_evokernel.sh` 核对 `npu-smi info -m` 的映射，确认逻辑卡 4、5、6、7 依次对应物理卡 6、13、14、15，再导出 `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7`。映射变化会终止激活。迁移主机时按目标机器重新核对。普通登录环境不受影响，`npu-smi` 仍能列出全部设备。

固定五例逐例沿用基线记录的逻辑卡和物理卡。其他未指定卡号的实验中，Worker 在导入 Torch 前，用算子名 SHA-256 的整数值对列表长度取余，选定一张卡。精度与性能子进程继承单卡可见范围。探测时通过 CANN 核对进程内 0 对应的主机逻辑卡号，再用 npu-smi 获取物理编号。未配置可见列表时沿用默认设备 0。保持卡池顺序不变，保证同一算子的基线、候选与复测落在同一张卡。五例调度使用物理卡独立锁，普通单例命令申请全局独占锁。

## 实验与恢复

以下示例会调用设备。`run` 自带原版验证，`baseline` 创建独立的基线实验。开始优化前无需额外执行一次 `baseline`。

```bash
./cannbench.sh baseline Exp --case 12 --source aoa
./cannbench.sh run Exp --case 12 --steps 1 --output runs/exp
./cannbench.sh resume runs/exp
./cannbench.sh batch Exp SwiGlu --output runs/pair
./cannbench.sh batch --all --baseline --output runs/baselines
```

- `--steps` 限制本次推进的轮数。`--eval-limit` 控制每题每次独立实验累计可用的评估次数，默认 41，含 1 次基线登记（固定五例不重新采集）和 10 轮各最多 4 次尝试。每轮最多修复编译错误 3 次，修复占用引擎步骤，不消耗新的规划轮次。它与网站提交额度无关。
- 单题中断后用 `resume`。恢复时校验主控代码、输入、设备、策略、测量身份与预算。固定补丁也会核对提交号、源树摘要和算子。
- 批量实验固定任务清单 `queue.json` 并逐题写入 `progress.json`。在原输出目录重跑相同命令可接续已暂停的任务。已完成和已失败的终态不会自动重跑，单题失败会保留原因并继续后续算子。对已解决环境问题的单题，请检查原实验能否恢复，或指定新实验目录。
- 只有精度通过且五次原始采样复核通过的候选才有资格参与比较。以一次调用内所有 Kernel 的耗时之和为样本，取五次样本中位数。五例模式按上述综合规则选版。独立单例模式要求时延严格低于最佳值。持平、变慢或无策略均计入 10 轮规划。

## 结果和复核

每个实验有独立的 `task.json`、`pinned.json`、`rsi/state.sqlite` 和 `attempts/`。主控机保存策略、执行记录、设备测量回执和最佳补丁。设备工作区在 `kernel_workspace/CANNBenchLocal/openrsi/<run_id>/case_<编号>/`。结果以 `summary.json` 的 `mode`、`reason`、`baseline_us`、`best_us` 和 `version` 为准。原版最佳时 `best.patch` 为空。

```bash
# 先确保 best.patch 非空，复核时保持相同的源码选择
./cannbench.sh verify Exp --case 1 --patch runs/exp/best.json
./cannbench.sh study Exp --targets 2 --output runs/exp-study
./cannbench.sh report runs
```

`report` 离线生成 `knowledge.json`，关联实验问题、策略、测量和保留决策，排除模拟回放。不会合并不同设备或用例的时延。

## 测试

各模块测试位于 `tests/` 下的同名目录，跨代调度和恢复测试位于 `tests/test_generations.py` 与 `tests/test_schedule.py`。以下命令运行全部离线测试。

```bash
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q tests
```

CPU 版 Golden 和模拟计时测试需要现有的 Torch 及评测器依赖，缺少 Torch 时该项跳过。
