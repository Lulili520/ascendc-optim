# 本机 Qwen3.8-27B

在项目根目录运行。默认使用物理 GPU 1，模型目录为 `/root/autodl-tmp/models/Qwen3.8-27B`。按 [vLLM 部署示例](https://recipes.vllm.ai/Qwen/Qwen3.8-27B) 启用 BF16、纯文本、Qwen 推理和工具解析。默认上下文 131072，最多同时处理 4 条序列，实际并发受 KV 缓存容量限制。

当前机器的 FlashInfer 采样器编译时出现 CUDA 头文件冲突，因此默认使用 vLLM 原生采样器。脚本设置的 CUDA 路径只对服务进程及其子进程生效。

OpenRSI、看板、测试与 Qwen 共用项目根目录的 `.venv/`。首次安装需要 Python 3.12、pip、可用的 NVIDIA 驱动和网络。脚本会创建或复用 `.venv`，按 `pyproject.toml` 中的 `test` 和 `qwen` 依赖组安装。

```bash
./deploy/qwen38.sh setup
source .venv/bin/activate  # 仅在需要直接使用 python 时执行
```

服务数据默认写到 `../services/qwen38/`。设置 `QWEN_HOME` 可更改数据目录，Python 环境始终位于项目的 `.venv/`。

```text
services/qwen38/
├── cache/         安装、编译和临时文件
├── logs/          服务日志
└── run/           PID 文件和控制锁
```

## 128K 四并发

以下命令从项目根目录执行，单卡和双卡选一种。已有服务占用 8000 端口时，先确认它可以中断，再用 `./deploy/qwen38.sh stop` 停止原来的普通实例。切换四并发模式时请用原模式对应的 stop 命令。启动脚本会等待服务就绪并检查日志中的 KV 缓存容量，容量不足会返回错误并保留服务供排查。

| 模式 | 启动并等待就绪 | 停止 | 每卡配置 |
|---|---|---|---|
| 单卡 | `./deploy/qwen38.sh single start` | `./deploy/qwen38.sh single stop` | GPU 1，8000 端口，4 序列，显存比例 0.92 |
| 双卡 | `./deploy/qwen38.sh dual start` | `./deploy/qwen38.sh dual stop` | GPU 1 用 8000，GPU 0 用 8001，各 2 序列，显存比例 0.86 |

双卡模式启动两个独立实例。客户端需给 `http://127.0.0.1:8000/v1` 和 `http://127.0.0.1:8001/v1` 各分配两个请求。脚本不修改 OpenRSI 调度。两张卡都要有足够空闲显存。启动预检不会自动停止其他任务。

将下面的 `dual` 换成 `single` 可检查单卡模式。压力测试会占用大量算力，仅在服务空闲时手动执行。每个窗口包括输入和输出。

```bash
./deploy/qwen38.sh dual status
./deploy/qwen38.sh dual smoke    # 4 个短请求
./deploy/qwen38.sh dual stress   # 每请求 129024 输入 + 2048 输出，核对解码重叠和抢占
```

## 普通单实例启动与验证

```bash
./deploy/qwen38.sh start
./deploy/qwen38.sh wait
./deploy/qwen38.sh test
```

服务只监听 `http://127.0.0.1:8000/v1`，模型名为 `Qwen3.8-27B`。可用 `./deploy/qwen38.sh status` 查看状态，`./deploy/qwen38.sh logs` 查看日志，`./deploy/qwen38.sh stop` 释放 GPU。退出日志跟踪不会停止服务。

## 将本地模型接入 OpenRSI

默认 Codex 和 Qwen 共用低权限工作进程。本机已经安装低权限执行账号。新机器需在 Linux x86-64 上以管理员身份执行一次 `./deploy/setup_agent.sh`。脚本创建锁定的无登录账号 `openrsi-agent`，把本机 Codex、同版本的 codex-code-mode-host 和 rg 安装到 `/opt/openrsi-agent/bin/`。升级 Codex 后重新执行安装。默认通过 npm 安装的 rg 定位 Codex 原生程序，也可设置 `CODEX_BIN` 指定它。

```bash
./cannbench.sh agent-check                   # 默认 Codex
./cannbench.sh agent-check --profile qwen38  # 本地 Qwen
./cannbench.sh generations --profile qwen38 --dry-run
```

前两条检查账号、执行文件、Landlock 和 Shell 读写边界。默认配置只核对主控认证是否存在，不验证令牌有效期。Qwen 另查服务通告的模型与窗口。第三条预览任务规模。以上命令均不发起推理或设备评测。正式实验见[实验指南](../docs/generations.md#本地-qwen-执行)。

### 权限与限制

- 主控清空附加组并切换到无登录账号。工作进程应用 Linux Landlock 和 no_new_privs 后才能执行 Codex，隔离失败即停止。主控终端、SSH 密钥、网站凭据、Codex 登录文件、插件和 MCP 配置均不转交工作进程。
- 所有阶段由工作进程统一设置 Codex 的 `danger-full-access`，避免在受限容器内重复创建 Namespace。不要直接在主控终端使用该参数。Critic 和代末归纳只接收文本和可选的输出 schema，关闭 Shell 工具，不挂载源码。
- 默认模型读取主控 `CODEX_HOME` 或 `~/.codex` 中的模型名、推理强度和文件登录信息，也支持 OpenAI API Key。每次调用单独启动仅监听回环地址的认证转发服务，限制模型及 Responses 路径。工作进程只获临时会话凭据。登录过期时需在主控刷新登录，转发服务不自行刷新。Qwen 直连本机服务，不查询主控登录。
- 每次调用使用独立临时副本。规划阶段仅回收 proposal.json 和 planning.json，实施及编译修复仅回收 child 已有的 C/C++ 源文件与 implementation.json。拒绝符号链接、多重硬链接、特殊文件和超过 8 MiB 的单个输出。主控继续执行原有校验，只有设备评测通过后才能更新最佳版本。
- 该方案限制文件访问，不隔离网络。进程可访问网络，不能将它当作处理不可信多租户代码的容器。RSI 的 Qwen 后端固定为本机 8000 端口，未做双实例请求分发。
- 主控和推理服务共用项目的 `.venv`。低权限副本中的静态校验使用 `/usr/bin/python3` 和标准库，避免授予对 `/root` 的目录访问权。

### 单独测试对话

```bash
./deploy/qwen38.sh codex '不要调用工具，只回复 LOCAL_OK。'
```

此命令通过同一低权限工作进程进行一次本地文本对话，不开放项目目录，不启动算子迭代。

### 自定义普通实例参数

可在启动前设置环境变量。自定义端口、上下文长度或运行目录时，在同一个终端保持这些变量一致。显存不足时可先降低上下文长度和并发量。

```bash
export GPU=1 PORT=8000 MAX_MODEL_LEN=65536 MAX_NUM_SEQS=2
./deploy/qwen38.sh start
./deploy/qwen38.sh wait
```
