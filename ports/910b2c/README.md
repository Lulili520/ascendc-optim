# CANNBench v2.1.1 的 Ascend910B2C 初版源码

本目录保存 910B2C 兼容实现。OpenRSI 默认从 v0.json.gz 恢复来源、覆盖文件清单及 300 条原始回执。源码指纹、测量身份和原始采样必须匹配。

## 代表用例回归

本次覆盖 60 个算子的固定代表用例，每个算子 5 例，共 300 例。针对原先失败的 7 例修复了 6 个算子，并在设备端重新验证其全部 30 例。其余 54 个算子使用此前同一源码指纹的 270 条实测回执。未验证全部 1200 个公开用例和隐藏用例。

| 算子 | 原失败用例 | 兼容修复 |
|---|---|---|
| AggregateHiddenGrad | 3、15 | 非对齐行宽下分别按连续输出区间写回两个梯度 |
| MhcPostGrad | 8 | 各梯度按自身的布局划分写回范围 |
| CategoricalEmbeddingBag | 5 | FP32 按 16 个位置分组求和，维持填充、均值和偏置语义 |
| AttentionResidual | 9 | FP16 入口按 half 寻址和写回，保留 FP32 中间计算 |
| MoeGatingTopKSoftmax | 13 | 取消 row_idx 已对齐行之间的多余源步长 |
| Conv2D | 5 | FP32 卷积累加引入补偿，并在分块时计入临时缓冲区 |

- measurements.csv 记录每一例的物理卡号、测量 ID、源码指纹和 5 次时延。每次汇总该调用全部 Kernel 的耗时，再取 5 次中位数，单位为微秒。不同卡和不同用例分别记录。
- measurements-910b2.csv 按固定版本 suite_manifest.json 的 910b2 题目范围排除 DynamicMxQuant 和 EmbeddingHashTableLookupOrInsert，共 290 条本地实测数据。两份表均在 Ascend910B2C 上测量，未向网站提交。
- repairs.csv 保留 7 例原失败信息、修复说明和新旧源码指纹。evidence 包保留官方精度回执、计时回执及原始采样 CSV，不含输入缓存或二进制库。
- 每组结果均按同一版本源码核对。复测修复后的版本请使用本目录内的覆盖文件。

## 生成工程

在含固定版本依赖的 ascendc-optim 工程根目录执行以下命令，目标目录须为新路径。

```bash
PYTHONPATH=src .venv/bin/python -B ports/910b2c/materialize.py runs/ascendc/export-910b2c
```

导出包的 sources 下每个算子都是独立 Direct Launch 工程。来源、版本、改动文件、指纹记录于 sources/sources.json。单独构建时进入该算子的工程目录，执行以下命令。

```bash
source /data/lu/activate_evokernel.sh
NPU_ARCH=ascend910b python setup.py cmake_build
```

## 兼容依赖及验证入口

- EmbeddingHashTableLookupOrInsert 采用相同固定提交的 AOA 子目录，NMS 使用 AOA1.0 的动态长度插件。二者均保留所选上游插件的原始内容。
- LactTttChunk 的 AOA1.0 源码缺失 launch 头文件。实测通过 CPATH 和 CPLUS_INCLUDE_PATH 引入同一提交 AOA 的原始头文件。导出时放入工程已声明的 op_kernel/include。该头文件单独记录 SHA-256，source_fingerprint 对应实测时的 Host 和 Kernel，project_sha256 覆盖导出后的完整目录。
- 设备运行包已集成 LinearCrossEntropy 的入口加载、FlashAttentionScoreGradEnhance 的 kwargs 展开、LSTM 无缓存处理和哈希表来源适配。
- check.py 在设备副本内调用官方精度和时延阶段。验证时每次使用新的工作目录，复制 check.py 和待测算子同名覆盖目录到其中，LSTM 无源码覆盖。示例使用本次机器的物理卡 15，卡号映射仅适用于该机器。设备工程须包含上述 AOA 两套对应源码及完整校验文件。

```bash
source /data/lu/activate_evokernel.sh
# 当前目录为独立设备工程根目录，PORT 指向本目录的绝对路径
trial=$(mktemp -d)
cp -r "$PORT/check.py" "$PORT/FlashAttentionScoreGradEnhance" "$trial/"
PYTHONPATH="$PWD/src" python -B "$trial/check.py" FlashAttentionScoreGradEnhance 15 19
```
