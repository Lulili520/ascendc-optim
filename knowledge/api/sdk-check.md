# SDK 声明核对

1. 使用阶段输入给出的 SDK 头文件目录。设备机执行命令前激活指定环境，离线主控只检索已同步的声明。
2. 修改源码前，从当前 SDK headers 定位策略新增或改变的每个 API、字段和符号；逐项确认精确作用域/所属对象、参数顺序与类型、dtype、mask/count/stride 单位、原地限制和架构宏。包括 event 常量在内的符号不得凭记忆添加 `AscendC::` 或其他命名空间。
3. 实施后按修改文件检查局部对象的“声明/获取 → 使用 → last-use/释放”闭环；删除或移动 Buffer、Tensor 或临时量后，不得保留旧标识符引用。
4. 在 `implementation.json` 中记录已核对的 API/header/调用形式；编译器已否定的形式不得再次生成。
5. 用设备文件的可靠容量和拓扑求解参数。硬件 profile 与 headers 冲突时以 headers 为准；未知架构不得套用其他 profile。
