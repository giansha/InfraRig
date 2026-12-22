# Qwen4／SGLang 固定 Prefill Graph 实测

**6～8 次命中的冻结假设在这套负载上未获支持。** 两种 Graph 策略在三组配对中的第 8 次和第 16 次均未抵消捕获开销。Graph 的稳态首 token 延迟降低约 35%，所以启动频率和单进程内兼容请求数仍会改变选型。第 16 次之后没有采样。

[冻结协议](PREFILL_GRAPH_PROTOCOL.md)与[预测](data/prefill_graph_frozen.json)提交于 `be30a70`，随后才开始计时。功能检查已独立确认 1024-token Graph replay、1536-token Eager 和首请求推迟捕获。每次实测中，Graph 臂的 1024-token 请求实际 replay 55 个段。Eager 臂无 Prefill replay。三组分别轮换启动位置，48 个区组内输入的首 token 在三臂全部一致，144 条实际测量请求均为冷 KV。

## 分阶段耗时和显存

| 指标 | Eager | 启动时预捕获 | 首请求按需捕获 |
|---|---:|---:|---:|
| 进程启动到 Engine ready，中位数（s） | 63.315 | 70.132 | 67.571 |
| 捕获，中位数（ms） | 0 | 1,529.825 | 680.508 |
| 首请求 TTFT，中位数（ms） | 200.137 | 57.572 | 749.708 |
| 稳态 TTFT，中位数（ms） | 82.123 | 53.013 | 53.440 |
| PyTorch 峰值 allocated（MiB） | 25,386.8 | 25,510.9 | 25,411.9 |
| PyTorch 峰值 reserved（MiB） | 25,596 | 26,000 | 25,964 |

稳态取每个进程第 2 至 16 条的中位数，再跨三个进程取中位数。峰值覆盖 worker 启动到最后一次 Prefill 的 allocator 高水位。SGLang 的模型加载、CUDA 初始化与其它启动工作也进入 ready 时间。预捕获的 ready 在 62.596 至 74.177 s 间波动，只有捕获区间自身适合衡量 capture 成本。

两个 Graph 策略的重放耗时接近，启动捕获却分别花了 1.516 至 1.575 s，按需捕获花了 0.680 至 0.708 s。三臂均在 Ready 后做三次 1536-token Eager 预热。启动时捕获发生在这三条请求之前，按需捕获在其之后。实测比较了这两种实际时序，无法把两组捕获差额分配给具体初始化、预热或内存状态。

## 反转边界

相对 Eager 的配对累计节省，单位 ms。预捕获另计捕获一次，按需的首请求计时已包含它。

| 兼容请求数 | 预捕获，配对中位数 | 按需捕获，配对中位数 |
|---:|---:|---:|
| 5 | −1,263.859 | −448.119 |
| 6 | −1,233.713 | −418.449 |
| 7 | −1,205.277 | −390.264 |
| 8 | −1,175.578 | −361.057 |
| 16 | −941.512 | −130.713 |

这轮需修正的是跨系统迁移的 **捕获成本与单次节省之比**。约 29 ms 的每请求稳态节省不足以在 6～8 条请求内摊销实际捕获。预先捕获对已经 Ready 的客户端能减少首请求 TTFT，按需捕获把这笔延迟压在首条匹配请求上。用较低的稳态 TTFT 选策略时，仍需同时看服务寿命、启动预算与峰值显存。

数据来自现有 RTX 5090 D 上的本地推理引擎，计时为 Engine API 到首 token。统一使用 1024-token 冷前缀、batch 1、Exact-V、FP4 KV、DFLASH、HiCache、SGLang Breakable Graph 和 8192-token 实验池。没有启用 HTTP；这个边界也未覆盖长上下文或并发流量。

## 重跑评分

```powershell
python -m experiments.qwen.sglang_prefill_graph --frozen experiments/qwen/data/prefill_graph_frozen.json --measurements experiments/qwen/data/prefill_graph_live.jsonl
```

[九个独立进程的记录](data/prefill_graph_live.jsonl) · [隔离运行器](../../review/sglang_prefill_graph_live.py)
