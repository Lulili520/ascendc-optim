# 队列深度与缓冲块数

按 CANN 社区版 9.0 核查以下两项，实施时确认目标 SDK 的实际重载与架构限制。

- [TQue](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0137.html) 的模板参数 depth 约束连续入队、出队操作。画出每个队列的 EnQue / DeQue 顺序，检查最大积压量。
- [TPipe::InitBuffer](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0110.html) 的队列重载用 num 分配缓冲块，len 表示每块字节数。num 为 1 时单缓冲，为 2 时双缓冲。按每块实际对齐后的长度计入峰值容量。

例如每轮交替入队和出队，depth 可以为 1，同时 num 为 2。此时每个队列计两块存储。逐块标出 AllocTensor、生产、EnQue、DeQue、最后消费及 FreeTensor，检查下一轮复用前的依赖。只有一个 tile 时没有相邻 tile 可重叠。多 tile 时还需给出真实可重叠的搬运和计算区间。

## 事件与复用

逐队列按逻辑位置和流水方向列出峰值未释放块数、尚未出队的块数、手动事件占用及库内部资源。DeQue 后到 FreeTensor 前仍占用缓冲。按目标产品与队列位置核查事件上限，不能仅凭 UB 尚有空余就增加队列。分阶段复用先证明全部消费者结束。事件获取、设置、等待、释放按 API 生命周期配对，避免与库内事件相撞。

CANN 社区版 9.0 的 TQue 文档给出 Atlas A2 同一 TPosition 的 8 个事件 ID 上限。以 VECIN 为例，同时分配的队列缓冲块总数至多 8，全部双缓冲时至多 4 个这样的队列。此处按块计数，不按 depth 计数，也不能据此假设任意方向的手动事件都另有 8 个空闲名额。
