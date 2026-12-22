# 现有 SGLang Qwen4 的 Prefill Graph 补测

## 新目标与事前验证

使用 campus-target 已有的 RTX 5090 D、`Qwen4-35B-A3B-NVFP4-Abliterated` 和配套 DFLASH 草稿权重。SGLang 源码为 `8f304aa56a51ce6bedacc4461ce5a2f2082794c3`，工作树差异指纹见[冻结文件](data/prefill_graph_frozen.json)。权重走本地路径，Hugging Face 与 Transformers 使用离线模式。

先对整条路径做功能检查。原生 HTTP 服务在 `breakable` 后端捕获 1024-token 桶，三条冷前缀 1024-token 请求各增加一次 Prefill Graph 计数。1536-token 请求增加的是 Prefill Eager 计数。独立 Engine 功能进程跳过启动 Prefill 捕获，由第一条注册的 1024-token 请求在申请 KV 之前调用原有 `ModelRunner.init_prefill_cuda_graph`。此前三个 1536-token 请求均走 Eager，两个 1024-token 请求各完成 55 段 replay。该次只核对状态和正确执行路径。未用其实机日志中的启动或捕获时间选预测参数。

## 冻结与配对

- 三臂使用相同的 NVFP4 权重、FP4 KV、Exact-V、DFLASH、HiCache。实验统一使用 8192 context／KV token 上限、2048 chunk 上限，关闭 overlap 调度，GPU 仅供当前进程。三组轮换三种进程启动位置。每臂独立重新加载模型。
- Ready 取父进程启动工作进程至本地 `sglang.Engine` 构造返回。每臂 Ready 后做三次 1536-token Eager 预热，再串行发 16 次 1024-token 请求。采用区组内配对的相同输入，测量从 Engine API 请求到首个 greedy token 返回，校验 prompt tokens 与零 KV 命中。测量阶段省略 HTTP 和外部分词。
- Eager 关闭 Prefill Graph。预先捕获在启动时调用原捕获函数，按需捕获在首条匹配请求进入隔离 Scheduler 时调用同一个底层捕获函数。捕获计时包括同步完成。测量前后检查 Graph 段计数，启动与按需各应捕获一次。报告 PyTorch allocated／reserved 高水位，其范围是 allocator，驱动附加占用不在内。
- 按每个区组的累计首 token 时间评分。预捕获加一次捕获时长，按需首请求自然包含捕获。用 **6～8 次**作为 APXInf 公共比值迁移的待检验假设。冻结的是相对于单次稳态节省的反转条件。该假设未给出针对 Qwen4 的绝对 TTFT 或捕获时间标定。
- 两个 Graph 策略均需在第 6～8 次出现中位曲线的持续正节省，且 5 次至少两组不胜，8 次至少两组获益。三臂的 48 个逐请求首 token 必须一致。若无反转，只报告观察至第 16 次。

[运行器](../../review/sglang_prefill_graph_live.py) · [评分与预测入口](sglang_prefill_graph.py)
