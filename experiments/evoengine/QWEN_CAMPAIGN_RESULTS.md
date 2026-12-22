# Qwen4 多桶实验规划对照结果

在 RTX 5090 D、已有 Qwen4／SGLang 权重、固定两桶和单在途请求条件下，**InfraRig 选对了优先补测候选，高估了收益幅度**。1536 预捕获在三个区组都降低了平均 TTFT，且都低于 Eager。它相对 Profile 净忙时代理首选 1024 按需的实测改善为 **20.70%～22.17%**，中位数 **20.88%**。三组全部落在冻结 **30.67%～35.74%** 区间以下。

| 三个独立进程的中位数 | Eager | 启动预捕获 1536 | 首次按需捕获 1024 |
|---|---:|---:|---:|
| 平均 TTFT（ms） | 632.00 | 500.19 | 633.79 |
| P95 TTFT（ms） | 2,415.13 | 1,904.07 | 2,407.97 |
| 捕获（ms） | 0 | 1,519.14 | 614.82 |
| 进程启动到 Ready（s） | 60.35 | 56.44 | 59.73 |
| 200 ms 采样板卡显存峰值（MiB） | 26,944 | 26,944 | 26,944 |
| PyTorch allocated 高水位（MiB） | 25,129.99 | 25,283.99 | 25,155.10 |
| PyTorch reserved 高水位（MiB） | 25,406 | 25,938 | 25,756 |

启动预捕获在三组都满足冻结的 **1,800 ms 捕获、500 MiB 采样板卡增量**约束。进程到 Ready 受基础初始化波动影响，不能从表中的中位数推断捕获加快了启动。PyTorch reserved 高水位在三个区组都增加 **532 MiB**，高于 500 MiB。若部署预算按 allocator 保留量定义，这个候选需更大的余量。采样板卡峰值相同也无法排除采样间隙中的瞬时增量。

240 个配对首 token 全部一致。逐请求检查 1536 预捕获只重放 1536，1024 按需只重放 1024，其他长度回到 Eager。共 720 条计时请求，功能探针使用相同本地权重，精确长度准入仅在隔离实验进程中生效。就绪后按外部到达时间测量平均 TTFT，短期冷启动延迟和真实在线组批仍属于其他负载口径。磁盘上的编译缓存沿用同一个现有环境。

1536 桶的单请求服务时间在 Eager 和预捕获臂的跨组中位数约为 **83.13 → 67.52 ms**。冻结标称场景用了 **115 → 75 ms**，把每次节省从约 15.6 ms 高估为 40 ms。32 条长请求同时到达，节省会沿 FIFO 传播到后面的请求。这个机制正确解释了排序，过大的单次服务节省则推高了预测收益。

EvoEngine 本地提交 `a008d02` 已用原生计划入口摄入 InfraRig 建议，计划记录摘要为 `96f1fc2a187bd6166cf2c59a376055b0fdfc70dce125227df930b1e40accbf0c`，早于第一条计时。计划与外部结果分开保存。EvoEngine 的受信任验收继续依据原有 TASK 和 gate，这一轮的结果支持把建议用于类似的突发负载规划和试验排序。预测区间仍需标明参数来源和证据等级。

## 重跑评分

```powershell
python -m experiments.evoengine.qwen_campaign_round --forecast experiments/evoengine/qwen_campaign_frozen.json --measurements experiments/evoengine/qwen_campaign_measured.jsonl
```

[冻结协议](QWEN_CAMPAIGN_PROTOCOL.md) · [冻结预测](qwen_campaign_frozen.json) · [九进程测量切片](qwen_campaign_measured.jsonl)
