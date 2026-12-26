---
name: kernel-implementation
description: 在 CANNBench OpenRSI 已创建的子版本中实施冻结的 AscendC 策略，或按编译器直接证据修复同一策略的编译错误。
---

# 实施冻结策略

读取输入的 `strategy`、`planning` 和[实施记录规范](references/implementation-method.md)。父版本、插件、工程模板和测量输入保持只读。仅编辑 child 中已有的 `op_kernel/` C/C++ 文件和指定的 `implementation.json`。

1. 对照 targets、changes 和 guards 逐项定位修改点。按 `knowledge` 核对任务区间、地址、布局、有效长度、尾块、空间峰值、同步和 ABI。修改前在 `sdk_include_roots` 内定点查找新增或变化的 API、字段和 event，核实作用域、重载、类型、单位及架构条件。
2. `implementation` 阶段落实全部冻结修改，保留原有有效重叠。若实际 SDK 或目标符号与策略冲突，报告具体缺口，交还控制器。不得自行增加策略、修改父版本或试编译探索接口。
3. `compile_fix` 阶段从 `failure` 找到编译器直接证据，仅修复该证据涉及的签名、类型、作用域、转换或对象生命周期。保持原算法、布局及已有修复记录。每次调用只追加一次 repair，次数由控制器管理。
4. 写入真实修改文件及对应目标，执行 `validation_commands` 中的实施校验。不得用注释或等价改写伪造修改。编译、精度和时延交由设备进程执行。

先核对 prevention 的同类失败检查项以及 experiment 中的风险与反证条件。用当前 SDK 和冻结的修改目标复核。经验只能指导核验，不得据此扩大改动。
