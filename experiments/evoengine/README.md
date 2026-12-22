# 固定长度 Prefill Graph 离线接入验证

后续接入试验把固定长度扩展为两个桶，比较同一份 Profile 代价在不同到达时序下如何改变实验优先级，并接通 EvoEngine 的实验计划记录。[多桶接入试验](CAMPAIGN_HANDOFF.md)

这次验证只比较一个可缓存的固定长度 Prefill 路径。预先捕获与按需捕获都是实验工作区策略，仿真复用 InfraRig 的 FIFO、虚拟计时与作用域统计。输出含可供 EvoEngine 实验计划使用的收益区间、计时边界、状态协议和证伪条件。研究工作区可以脱离 EvoEngine 与 GPU 重跑。

## 证据与计时口径

| 公开记录 | Eager | 热 Graph | 捕获 | 用途 |
|---|---:|---:|---:|---|
| Qwen3-4B / SM100，64 / 128 / 256 tokens | 15.356 / 15.540 / 15.501 ms | 3.790 / 4.245 / 5.000 ms | 缺失 | 核对热路径的测量边界 |
| APXInf Qwen3.8-27B / RTX 4090，64 层 first-1K 窗口 | 1,271.803 ms | 1,126.272 ms | 1,155.905 ms | 提供迁移假设使用的局部节省和捕获成本 |
| 同一 APXInf 案例，服务 TTFT | 1,755.751 ms | 1,587.710 ms | 948.058 ms | 已知结果，用于回溯重放与核对局部锚点迁移 |

APXInf 服务的公开记录为 5/5 条输出一致，峰值显存增加 1,010 MiB，测后仍有 3,807 MiB 空闲。SM100 的 warmup 发生在侧流上，共运行三轮后捕获。源码在固定长度首次未命中时捕获，缓存达到上限时退回 Eager。SM100 的捕获代价无法从 warmup 次数精确反推出。原始逐请求样本、匹配的逐算子 Roofline ledger 和 APXInf 按需捕获的首请求观测在这次核查的公开版本中都没有找到。 [公开记录](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/recipes/prefill-bucket-graph-capture.md) · [捕获实现](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/enginetailor/models/qwen3/graph_decode.py)

仿真在同一 boot 时间轴上注入相同的到达序列。Eager 每次付 $E$。预先捕获在 boot 排入一项 $C$，命中付 $G$。按需捕获让第一条匹配请求先等待 $C$，之后沿用同一个 Graph。两种 Graph 策略的冷捕获成本设为相同是本次情景假设。$C$ 作为热重放之外的增量计入，未匹配请求使用相同的 Eager 代价代理。显存增量是已观测的额外资源要求，低于该余量时不能依据这组数据认定 Graph 可部署。此次没有模拟 Decode 争用、异构长度的实际 Eager 时长、框架预热与 JIT 的分项成本。

## Profile＋Roofline 对照

EvoEngine 的 Roofline 根据 FLOP、字节量、可达吞吐、发射与并行度下界估计局部余量。Graph 也可能改变 KV 镜像复制等实际工作，上游公开资料不足以重跑这一目标完整的逐算子 Roofline。此次复现其可核对的 **Profile 发射间隙判断**。first-1K 在候选之前记录到 183.949 ms 的间隙。仅在“收益来自回收这部分间隙”的假设下，用 0–183.949 ms 做单次节省包络。以服务 Eager 延迟为分母，相当于热路径节省 0–10.48%。候选之后记录的 30.105 ms 间隙仅用于诊断。 [Profile 对照](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/recipes/ceiling-estimates-expire-when-the-tip-moves.md) · [Roofline 实现](https://github.com/infinigence/EvoInf-EvoEngine/blob/5ab02e98c8e6e06452df409c43460bf6a6223231/enginetailor/roofline.py)

把 screen 的捕获成本 1,155.905 ms 给两种方法使用。Profile 包络下，最乐观 7 次命中回本，节省下界是 0，因此没有有限的保证回本请求数。8 次命中的净忙时收益区间是 **−8.23% 至 +2.25%**，零落在区间内。这个区间建立在间隙归因和捕获代价迁移上，没有统计覆盖率。

如果进一步采用 screen 实测的 145.531 ms 节省，将其从已知服务 Eager 延迟扣除，热态 TTFT 估计为 1,610.220 ms，对照服务公开值 1,587.710 ms，差 22.510 ms。迁移估计的热态收益为 8.29%，服务公开结果为 9.57%。screen 捕获成本高于服务实测 207.847 ms。两项偏差一起使回本点从 **6 次误估为 8 次**。修改服务 Graph 的公开结果与候选 Profile 后，迁移预测和 Profile 区间必须保持相同。这个检验确认了输入隔离，案例本身仍是已知结果的回溯。

## 三种策略何时反转

令 $\Delta=E-G$，设 $H$ 是一个进程寿命内可重放的请求数。Graph 要减少总忙时，需要 $H\Delta>C$。服务锚点的比值 $C/\Delta=5.642$，首个严格获益点为 6 次。若总请求数是 10，需要至少 6 次命中。若进程生命周期内没有命中，按需捕获不付 $C$，预先捕获仍付一次。

| 同一批外部请求 | 迁移参数与服务参数所得结果 |
|---|---|
| boot 时 5 次全部命中 | Graph 忙时收益 −4.88% 至 −1.23% |
| boot 时 6 次全部命中 | Graph 忙时收益 −2.68% 至 +0.57%，模型随证据锚点反转 |
| boot 时 8 次全部命中 | Graph 忙时收益 +0.06% 至 +2.82%，平均 TTFT 收益 −6.34% 至 −2.43%。预先捕获与按需捕获此时走相同关键路径 |
| boot 后按 4 秒间隔到达的 8 次命中 | 预先捕获的平均 TTFT 收益 +8.29% 至 +9.57%，按需捕获仅 +0.06% 至 +2.82%。两种策略支付的总忙时相等 |
| boot 时先来一条不匹配请求，4 秒后第一次命中 | 按服务数据，预先捕获的两条 TTFT 为 2,703.809 / 1,587.710 ms，按需为 1,755.751 / 2,535.768 ms。两边均值相同，代价落在不同请求上 |

表中的范围取两组公开锚点生成的场景结果，表示已知 screen 到 service 的偏差可能怎样传递。它们既不涉及独立样本，也没有发生概率含义。对同时到达的 $N$ 个冷请求，捕获要改善平均 TTFT，需要 $\Delta(N+1)/2>C$。两组参数对应 **11 次和 15 次**才胜出。按需首条命中以服务锚点反推为 **2,535.768 ms**，比 Eager 慢 44.43%，实际按需代价仍待测。

**最小验证的裁决。** 总忙时回本用一行公式即可得到。给 Profile 或表格同样的 $C$ 和 $\Delta$，会得到同一个阈值。InfraRig 此时的增量是把相同的代价放回请求时间轴，独立核对服务就绪、回退路径、平均 TTFT 与整批完工，输出可回放的结果。现有公开数据能支持条件边界和策略弃权，无法验证目标零标定的区间覆盖率、冷请求尾延迟和相同实机预算下节省了几次试验。若继续往实机验证走，最有区分力的是同一固定长度、同一正确性门槛下记录 **独立进程的首次按需捕获** 与 **已预捕获的首次请求**，分开记 boot 到 ready、捕获、首 token 和余量。

## 重跑

```powershell
python -m experiments.evoengine.study
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.evoengine.study --backend simpy
```

[公开数据切片](observations.json) · [工作区](graph.py) · [评分入口](study.py) · [边界测试](../../tests/research/test_evoengine_prefill.py)
