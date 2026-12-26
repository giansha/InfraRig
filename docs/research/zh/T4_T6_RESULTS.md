[English](../en/T4_T6_RESULTS.md)

# T4–T6 参考结果与复核入口

**0.2.0.dev6 支持在同一次 Launch 内调度异质工作组。首轮独立盲测没有达到可靠选型的精度。** 下列实验分别检查表达能力、已知负优化和未见形状。三者的证据不可互换。

在仓库根目录运行，默认读取离线切片，无需 CUDA、Agent 或远程服务。

```powershell
python -m experiments.grouped.study
python -m experiments.qwen.pv_study
python -m experiments.grouped.reveal
```

## T4 · 同一逻辑任务，多种物理实现

[工作区](../../../experiments/grouped/study.py)复用 [EP 交换与路由](../../../examples/moe_ep.py)，将投影作为参数传入。原生、Python、合成 NPU 与可选 TileSight 后端使用相同的输入和完成协议。热路由用 256 token、Top-2、每个分片 128 B，专家 2 和 6 同在 rank 2。这里用 64×64 投影检验装配，不能与原示例 4096 B 负载直接比较。

[逻辑矩阵任务](../../../infrarig/library/matmul.py)可用单元素的 GroupedMatmul 表达单 GEMM。工作区向 materialize 传入返回硬件与计划的函数，检查产品、数值约定、有效 FLOP 和设备摘要。计划 v1 可重复同一组成本。v2 将第 0 组放在 phases，其余 G−1 组放在 other_groups。所有组共用同一放置规则和空间需求，分别持有租约、执行和释放。Model JSON 仍为 v1。每个 rank 只挂一个计算调度器，避免把同一设备的粗粒度计算池再用于并发工作。

在原有 TileSight 环境中将[固定提交](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf)加入 PYTHONPATH，运行 `python -m experiments.grouped.study --tilesight`。H200_SXM 使用上游微基准预设，证据计为已标定。其 core 字段为 H100。以下均为合成验证。

| 探针 | 观察及处理 |
|---|---|
| G1 直接支持 | 四位专家的分片数 64/64/64/64 与 253/1/1/1 产生 4 和 7 个 M 块。各自在一次 Launch 里用 WorkUnits 声明顺序 |
| G2 直接支持 | M=N=64 的块、K=128、每步 K=64。后者有效 MMA 4,194,304 FLOP，实际发射 7,340,032。末块 A 每步有效 128 B，事务 8192 B |
| G3 需适配 | 扁平 M 的 B[k,n] 混淆不同专家，原生两次均只读 1S。以 (expert,n) 标识权重，S=16,384 B。全未命中为 4S 和 7S，冷启动后完全复用均为 4S |
| G4 需适配 | 等大块、仅一块容量、串行全相联 LRU 的 AAAABCD 与 ABACADA 分别未命中 4 和 7 次。这是外加情景，未验证实际 GPU 缓存替换 |
| G5 需适配 | [适配器](../../../infrarig/library/tile_grouped.py)按组重绑访问，独立定价后交给 DES。T3m 加第二组 1 ns 收尾，含 10 ns 启动后，两组按 11+20000/3 和 20010 ns 顺序完成 |

仅覆盖 FP16 输入与输出、FP32 累加、单 N 条带、对齐 K、每域一组。多条带 TileSight、不同组占用不同空间、运行中改价尚未支持。触发 Unpriced 时受信工作区补齐价格表并从头重放，JSON 本身不能执行代码。gpu_w4 和 npu_w4 用同一份 4096 个半字节加 256 个 Scale 字节，分别模拟重叠和串行 DMA、向量展开与矩阵计算，只验证可移植性。

## T5 · 历史回溯

[来源切片](../../../experiments/qwen/data/pv.json)及[提取器](../../../experiments/qwen/pv_extract.py)记录 SGLang 8f304aa5、5090 D、Qwen4-35B-A3B-NVFP4、DFLASH、HiCache 和测量文件摘要。原始环境可运行 `python -m experiments.qwen.pv_extract <fp4-pv-prefill目录> <qwen4_serving_sim目录>`。微基准按 7 次 CUDA Event 中位数计，实际分配 32768 个物理槽，524288 是逻辑长度。冷请求 TTFT 各只有一次记录。

[解析模型](../../../experiments/qwen/pv.py)保留 union 前的 scatter 与 compact 带宽下界。QK、Softmax、V 变换与 PV 位于同一个 union kernel。QK 有两个 Q 分量，FP4 PV 计算两份 P 与两份 V 的四个乘积。Exact-V 和 FP4 的 BN 为 32 和 64，每 CTA 动态共享内存为 45920 和 39488 B，循环同步点分别为 3 和 2。TileSight 只交叉核算 MMA 计价，流水采用封闭解析近似。服务侧从 v3 串行背景剥离 GQA，按各 chunk 的实际长度与前缀重新定价十层。未测的尾块 split-K 使用代理，保留原有前端和发射假设。

| 口径 | 524288 微基准 ms，Exact / FP4 | 509359 冷 TTFT s，Exact / FP4 |
|---|---:|---:|
| B0 固定效率 | 0.306 / 0.221 | 31.836 / 31.625 |
| B1 精度与 Wave | 0.270 / 0.216 | 31.746 / 31.611 |
| B2 重排、量化与多分量 | 0.270 / 0.406 | 31.746 / 32.086 |
| B3 流水与驻留 | 0.341 / 0.660 | 31.922 / 32.717 |
| 历史实测 | 0.579 / 3.338 | 29.165 / 32.608 |

B2 开始判对减速方向。B3 扫描 108 个组合都未反转，但 FP4 算子低估约 80%。TTFT 差值只解释 0.795/3.443 s，绝对误差小有分项抵消。需分离寄存器、屏障、重排与量化吞吐、真实 union 分布。FP4 相对输出 L2 误差 1.1105%，两个服务长度均命中 3/3，未据此判定质量等价。

## T6 · V2 独立揭晓

先在 63a6356 [隔离负载](../../../experiments/grouped/HOLDOUT.md)，7269664 提交[冻结预测](../../../experiments/grouped/frozen.json)、[基准源码](../../../experiments/grouped/benchmark.cu)和[评分规则](../../../experiments/grouped/PROTOCOL.md)，f8d8789 保存[首次结果](../../../experiments/grouped/observed.json)。本机 RTX 4070 Laptop，FP32 SIMT，N=128、K=256。每组 21 轮，每轮一次含 64 个 Launch 的 CUDA Graph，除以 64。输出逐元素通过 CPU 对照。

| 专家行数 | M=4 预测 / 实测 μs | M=8 | M=16 |
|---|---:|---:|---:|
| 79/77/73/71 | 6.569 / 22.272 | 4.491 / 22.160 | 4.556 / 21.296 |
| 263/19/11/7 | 6.512 / 17.728 | 4.491 / 18.272 | 4.556 / 17.274 |

- 六点 MAPE 为 73.53%，固定效率为 83.91%。情景范围覆盖 1/6，基线 0/6。严格中位数排序的 Kendall τ-b 分别为 +1/3 和 −1/3，基线全并列，相关系数未定义。
- 实测四对差异超过判据，模型判断两对，命中一对。M=8 与 16 预测均在 3% 内并列，唯一推荐覆盖率为 0/2，选型损失未定义。基线也没有唯一推荐。两组相对 MAD 均小于 0.23%。
- 中心情景每点构图和求解 49–174 ms，322–1234 次事件交付，峰值 160–616 组。最大资源下界在 M=4/8 为 L2，在 M=16 为共享内存。没有计数器证据确认真实瓶颈。
- 每种负载单独启动进程，不能把两组的时间差直接归因于路由。后续用新留出点交错运行两种负载，记录频率和图调度间隔，区分共享内存广播、指令发射和固定开销。保留首轮失败。尚无 Qwen4、Strata 或跨机器的盲测结论。

事后复测和 5090 D 计数器分析见 [T6 误差诊断](T6_DIAGNOSIS.md)。该诊断使用已揭晓数据，保留原始盲测分数。

<a id="review"></a>

## 事后复盘 · 哪些细节改变了判断？

以下复算使用已知数据，未改变盲测分数。它们为[下一阶段](../../zh/ROADMAP.md#sufficiency)提供对照基线。

- **Strata 的总量与重叠需要不同粒度。** [v1 观测](../../../experiments/strata/data/observations.json)按 39 个 Token 平摊两条路径的缺页关联等待，66.4746 − (189.995 + 229.133) / 39 ≈ 55.7277 ms，与[无等待情景](../../../experiments/strata/study.py)一致。这个减法依赖固定残差和等待全部消除的假设。运行 `python -m experiments.strata.refine`，从 fork_join 到 submit_burst，v2 重叠误差从 100% 降至 1.67%，Forward 误差从 1.56% 变为 1.85%。
- **T5 的方向与幅度分开看。** 在 524288 上下文沿用 [B3 的 108 组假设](../../../experiments/qwen/pv_study.py)，B1/B2/B3 分别有 0/96/108 组预测 FP4 更慢。B2 其余情景最多快 0.72%。这些组合没有概率权重。[509359 的背景预测](../../../experiments/qwen/data/pv.json)移除 GQA 后仍为 31.170 s，已超过 Exact-V 实测 29.165 s。沿用串行加法时，只改 GQA 无法消除这项偏差。
- **T6 的求解与输入分开看。** 单 Launch、单 Wave、无外部竞争。按[冻结假设](../../../experiments/grouped/forecast.py)取全卡 L2 周期、最忙 SM 的计算与共享内存周期、依赖链周期三者最大值，再换算时间并加发射开销。两种负载 × 三种分块 × 三种情景均与冻结 DES 耗时相差不到 0.000001 ns。该等式只复核这 18 个输出，不能推及动态回填、逐域释放或真实精度。
- **相同成本输入会掩盖实现差异。** [5090 D 热态均衡负载](T6_DIAGNOSIS.md)中，原始实现 M=16 最快，提前预取后 M=4 最快。若对同一 M=4 的 4.064 与 11.448 μs 只能给一个正预测，最小可能的最坏相对误差为 $(11.448-4.064)/(11.448+4.064)≈47.6\%$。这个下界仅针对这两个点共用预测的假设。

在仓库根目录用 Python 运行[复算片段](../en/T4_T6_RESULTS.md#recheck)，可独立核对 T6 时间差和 T5 各级扫描。
