[English](../en/SUFFICIENCY.md)

# 模型充分性研究 · 消融、机制对照与独立盲测结果

本文汇总[路线图](../../zh/ROADMAP.md#sufficiency)中三项模型的充分性研究，严格区分已揭晓数据上的回溯评分、仿真假设下的边界扫描，以及事前冻结后的独立实机盲测结果（见[独立盲测总表](#phase3-gates)）。[T6 首轮盲测](T4_T6_RESULTS.md)的原始六点 MAPE 保持 73.53% 归档基线不变。

## 研究一 · 哪项机制能解释实现差异？

[实验](../../../experiments/grouped/sufficiency.py)按[原诊断](T6_DIAGNOSIS.md)取两个热窗口各自中位数的均值。2 台设备 × 2 个负载 × 3 种实现构成 12 组选型，每组比较 M=4/8/16，共 36 点。以预测最低时间的 3% 为并列带，有多个候选时弃权。选型损失按所选实测耗时除以实测最短耗时减一，只计算唯一选择。以下均为事后诊断。

| 逐级假设 | 36 点 MAPE | 唯一选择 | 已选组最大损失 |
|---|---:|---:|---:|
| 有效工作与理想 L2 流量 | 82.33% | 0/12 | 未定义 |
| 实际分块、填充、共享服务和最忙 SM | 67.79% | 6/12 | 13.42% |
| 再加入加载依赖、有限在途量和同步 | 39.53% | 4/12 | 0% |
| 再允许 15 次跨块加载与计算重叠 | 40.04% | 4/12 | 0% |

两个 0% 都只覆盖原始实现。后两级对其余 8 组全部弃权。4070 上保留冻结与固定效率预测，并用交错热态数据另评分。当前 [TileSight 分组适配](../../../infrarig/library/tile_grouped.py)限定 H200、FP16 和单 N 条带，本例是 FP32 SIMT 多条带，暂无同口径对照。

中心情景沿用每次发射 1 μs，4070 取 36 SM、1.98 GHz，5090 D 对照只改为 170 SM、2.4 GHz。假设原始实现逐次等加载，暂存和预取最多同时等待 4 笔，每轮加载延迟 256 周期。上述假设用于区分机制，未从编译产物确认。扫描延迟 64/128/256/512 周期、在途宽度 1/2/4/8。程序另报每点 CPU 求值开销，不含 I/O、构图或人工分析。

**关键失败可以从公式直接解释。** 5090 D 均衡预取实测 M=4 最快，16 种情景中没有一次选中。该负载的 M=4/8/16 局部服务下界分别为 1792/1536/1408 周期，L2 下界也随 M 下降。每线程加载次数为 5/3/2，在相同宽度和延迟下，预取后的依赖链同样不会随 M 上升。取最大值后 M=4 不可能单独最快。继续调整三者共有的加载延迟也不能恢复这个排序。

[CTA 重测](PREFILL_CTA_DIAGNOSIS.md)中，均衡预取的 M=4/8/16 分别启动 616/312/160 个 CTA，每 CTA 有 2/4/8 个 Warp，总数接近（1232/1248/1280）。无 NCU 重测为 4.064/4.224/4.320 μs。M=4、8 在回放中均覆盖 170 个 SM，仅靠覆盖率难以解释两者差距。每个 SM 累计接到的 CTA 数不能证明同时驻留数。两套 NCU 指标甚至给出不同的计时排序。

下一轮依次检验空间覆盖、独立 CTA 的就绪工作量和指令与数据服务上限。保持源码、编译产物与计时边界可比，逐项检查 CTA 内屏障、可交错的独立工作及编译后的加载分组。实际发射率、就绪 Warp 和频率用于诊断。事前预测只用允许的静态输入或显式情景。

<a id="joint"></a>

### 联合选择实现与分块

对同一批数据换一个问题。每个设备与负载组合有 9 个可选项（三种实现 × 三种 M）。在各组内保留预测耗时不超过预测最优值 1.03 倍的全部候选。下表的损失均相对该组 9 项中的**实测**最快值。最低损失衡量复测整个集合后还有多少损失，最高损失衡量从集合中任选一项的风险。

| 设备与负载 | 实测最快 | Pipeline 保留数 | 保留集合最低–最高损失 | Dependency 保留集合最高损失 |
|---|---|---:|---:|---:|
| 4070 Laptop 均衡 | Prefetch M16 | 4/9 | 0–4.52% | 4.52% |
| 4070 Laptop 倾斜 | Prefetch M16 | 4/9 | 0–4.52% | 4.52% |
| 5090 D 均衡 | Prefetch M4 | 2/9 | 3.94–6.31% | 32.29% |
| 5090 D 倾斜 | Prefetch M8 | 2/9 | 0–3.20% | 27.31% |

Pipeline 的 MAPE 略高于 Dependency，仍将 5090 D 两组的保留范围从四项缩到两项，排除了高损失的 Staged 候选。四组合计从 36 项降到 12 项（缩减 66.7%），3/4 组保留真实最优。这里计算的是候选数量，实际节省的设备时间尚未测量。5090 D 均衡组遗漏 M4，暴露了 3% 预测带的局限。

**简单策略也是必要对照。** 事后固定选 Prefetch M8 在这四组的最大损失也仅 3.94%。当前结果不足以证明解析模型优于启发式。下一轮须预先选定固定策略和等复测预算的筛选基线，分别评价唯一推荐和集合筛选。复算时按设备与负载展开 `study()[组]["models"][模型][实现]` 下的 `predicted_ns` 和 `observed_ns`，跨实现合并后再取最小值。原脚本中的 `choice` 只在单个实现内比较 M。

<a id="p0-screening"></a>

### P0 联合评分

评分程序同时报告固定实现选 M、固定 M 选实现和联合选型。四组联合选型中，Pipeline 在 3% 预测带内均保留了多个候选，唯一推荐覆盖率为 0/4。144 个候选对中，17 对实测差距落入 3% 并列带。在余下 127 对中，Pipeline 判对 106 对、判反 12 对、弃权 9 对。3% 是本轮诊断口径，尚未由独立测量的噪声确定。[评分入口](../../../experiments/grouped/evaluation.py)

| 设备与负载 | 等预算 K | Pipeline 复测后损失 | 工作量与 Wave 基线复测后损失 | 均匀随机 K 的期望复测后损失 |
|---|---:|---:|---:|---:|
| 4070 Laptop 均衡 | 4 | 0% | 0.75% | 1.39% |
| 4070 Laptop 倾斜 | 4 | 0% | 0.86% | 1.31% |
| 5090 D 均衡 | 2 | 3.94% | 6.31% | 13.19% |
| 5090 D 倾斜 | 2 | 0% | 3.20% | 10.82% |

这里的复测后损失取保留集合内实测最优。工作量与 Wave 基线同分时按候选 ID 排序，排序可能影响表中结果，程序也输出各模型的 K=1–4 曲线。随机基线精确枚举不放回的 K 项集合。固定 Prefetch M8 源于已知数据的事后诊断，仍需在冻结协议中与解析模型一起检验。固定效率只覆盖 4070 Laptop 的原实现。程序分列离线公式求解时间和保留项的设备图执行耗时加总，完整实机搜索成本还包括编译、预热和重复计时。

<a id="subcore-model"></a>

### 方向 B · Sub-core 跨 CTA 屏障隐藏与静态 SASS Scoreboard 对照

基于 [SIMULATOR_SURVEY.md](SIMULATOR_SURVEY.md) 中从 GPGPU-Sim（`shader.cc` Sub-core `i % 4` 轮转与 `barrier_set_t` CTA 屏障域隔离、`scoreboard.cc`、`abstract_hardware_model.cc` 统一 `ldst_unit` Wavefront 计数）与 Accel-Sim 抽离的结构不变量，[subcore_model.py](../../../experiments/grouped/subcore_model.py) 在**零运行期拟合**（沿用冻结的 `36 SM / 1.98 GHz`、`170 SM / 2.40 GHz`、`32 B/SM/cycle` L2、`256` 周期访存延迟与 `v3_frozen.json` 静态驻留上限 `24/12/6`）下复算 T6 全部 36 点与 V3 全部 12 点（单点 CPU 求解约 `4.2 μs`）：

| 评测维度 | 原基线（`pipeline` / V3 `physical`） | `subcore` 模型（零拟合） | 变化 |
|---|---:|---:|---|
| T6 36 点总 MAPE | 40.04% | **20.87%** | −19.17 pp |
| T6 RTX 4070 18 点 MAPE | 61.89% | **30.50%** | −31.39 pp |
| T6 RTX 5090 D 18 点 MAPE | 18.20% | **11.24%** | −6.96 pp（已低于 20% 门槛） |
| T6 联合方向判定（127 非并列对） | 106 对 / 12 错 / 9 弃权（89.83%） | **116 对 / 2 错 / 9 弃权（98.31%）** | 错判减少 6× |
| T6 联合 3% 筛选（缩减率 / 最大损失） | 12/36（66.7%）/ 6.31% | **6/36（83.3%）/ 3.94%** | 5090 D top-2 命中 `prefetch:4`（损失 `0%`） |
| V3 4070 向量实现 6 点 MAPE | 65.43% | **29.00%** | −36.43 pp |
| V3 `vector < scalar` 方向命中 | 0/6（中央值并列） | **6/6（100%）** | 全部判对 |

- **跨卡与跨实现反转机制成立。** `subcore` 首次在零拟合条件下同时给出 `5090 D original` `M=16 < M=8 < M=4`、`5090 D prefetch` **`M=4 < M=16`**（多 CTA 跨 Sub-core 隐藏 `__syncthreads()`，而 M=16 仅 0–1 CTA/SM 丧失隐藏）、以及 `4070` `M=16 < M=8 < M=4`；并通过 `parse_sass_loop()` 支持直接从静态 SASS 循环体提取 `ldg_batches`、`lds_wf` 与跨块重叠度。
- **诚实保留的剩余缺口。** 该对照仍属已揭晓数据上的回溯诊断（不替代研究三独立留出盲测）：4070 名义时钟/L2 带宽口径下绝对耗时仍偏低约 30.5%，且 5090 D 均衡预取中 `M=8 (3.65 μs)` 仍微弱领先 `M=4 (3.84 μs)`（实测 `4.06 vs 4.22 μs`，差 3.94%；`M=4` 在 top-2 内保留并实现 0% 损失）。

## 研究二 · 哪种偏差会改变服务选择？

[Qwen4 扫描](../../../experiments/qwen/sensitivity.py)读取[模型快照](../../../experiments/qwen/data/v3_burst.json)，由与 [T5 来源摘要](../../../experiments/qwen/data/pv.json)一致的 model_v3.py 和 qwen4_config.json 导出。四个请求同时到达，ID 为 r0 至 r3，前缀键 k0 至 k3，各输入 10240、输出 32。长请求只保留 r0，输入 131072。总 token 预算为 2048/4096/8192，包含 Decode。突发组准入上限 1/2，长请求固定上限 2。保留图覆盖上限 2 与随机种子 42。

固定外部请求，逐次重放调度。扰动 GPU 算子 Flow 的有效工作量，保留主机、发射与搬运。每次选全部算子或单独选 GEMM、Grouped MoE、Attention 类。±5%、±10%、±20%、±50% 是压力测试。共同扰动时两种负载的最短客户端完工配置都保持 8192/2。仅扰动 8192 配置时，下表给出上限 2 时 4096 反超的局部线性插值，程序保留相邻采样点与有符号差值。

| 负载 | 每个 Prefill 步额外主机假设 | 全部 GPU 算子 | GEMM | Grouped MoE | Attention |
|---|---:|---:|---:|---:|---:|
| 4 × 10K | 15 ms | 5.83% | 8.61% | 31.48% | 到 50% 未翻转 |
| 4 × 10K | 0 ms | 0.63% | 0.93% | 3.39% | 6.05% |
| 128K | 15 ms | 5.33% | 7.62% | 40.30% | 40.31% |
| 128K | 0 ms | 0.62% | 0.89% | 4.68% | 4.68% |

移除 15 ms 后，两种负载的 4096/2 与 8192/2 已落在 3% 并列带内。表中反转仅指严格耗时次序。优先核验实际增量主机开销及其与设备执行的重叠。另设接受长度目标 5 的对照，验证预算与剩余长度仍可能截短。`sensitivity.py` 的基线快照仍采用混合组批；禁止混合组批（`allow_mixed_batch=False`）与主机背压消融见下文[非混合组批与主机背压原型](#host-backpressure)，Mamba 仍按每请求一槽建模。

突发基线 2048/2 最后一个客户端在 2412.19 ms 完成，仿真排空为 2413.36 ms。Goodput 按同时满足 TTFT 与 TPOT 的请求数除以客户端完工秒数计算。示例门槛分别为突发 2 s 或长请求 8 s，以及每 Token 20 ms。全部 GPU 算子共同慢 20% 时，突发组 8192/2 仍最先排完客户端，但只有 2 个请求达标，4096/2 有 3 个达标。该门槛仅用于展示目标差异。

[Strata 对照](../../../experiments/strata/sensitivity.py)使用 v1 校准并移除缺页关联等待的假设。在串行层、层内计算与预取取最大值的模型下，1560 个层窗口中只有 62 个由计算决定完成时刻。计算或整个预取分支分别缩短 20%，每 Token 只减少 0.082 或 6.245 ms。该对照未覆盖跨层重叠。

<a id="host"></a>

### 多少主机开销会让两种预算脱离并列？

固定准入上限 2，令 $h$ 为每个含 Prefill 的步在前向前额外串行的毫秒数。按 `base` 与 `host0` 的客户端完工时间复算，在当前请求、步数和关键路径保持不变的区间内得到下表。时间单位为 ms。

| 负载 | 4096 完工时间 | 8192 完工时间 | $h=15$ 时固定项占时间差 | 3% 并列边界 |
|---|---:|---:|---:|---:|
| 4 × 10K | 1954.372 + 12h | 1943.498 + 6h | 90 / 100.874 ≈ 89.2% | 8.15 ms/步 |
| 128K | 6811.803 + 32h | 6780.248 + 16h | 240 / 271.555 ≈ 88.4% | 11.07 ms/步 |

边界解自 $T_{4096}=1.03T_{8192}$，已在 8/9 和 11/12 ms 的相邻仿真点核对。低于边界时两者落在并列带内。上表与前文的算子降速反转回答不同问题。若不同预算的主机等待不同，或等待与 GPU 交叠改变，应分别重放。实际应测每多一次 Prefill 暴露在关键路径上的增量。

[QSA 实机对照](PREFILL_CTA_DIAGNOSIS.md)使用 2048 分块。原路径 100 个标记范围内各有一次 4 B 拷贝和一次流同步，候选改为设备转换核，范围内同步消失。其他 API 仍出现长等待。对[未追踪的交错样本](../../../experiments/qwen/data/qsa_toggle_interleaved.json)按 `first` 分组，取 `ttft_delta_s`（候选减基线）的中位数：

| 顺序 | 候选更快 | 配对 TTFT 差值中位数 |
|---|---:|---:|
| 基线在先 | 4/5 | −931.48 ms |
| 候选在先 | 2/5 | +19.26 ms |
| 合计 | 6/10 | −192.95 ms |

每组仅五对，输入与设备状态可能混杂，频率记录不全，同路径重复生成也有差异。现有证据能确认调用依赖变化，尚不能确认顺序效应、数值等价或稳定加速。禁止用同步累计时长或上述中位数回填 $h$。下一轮应在同一负载下交错比较 4096/8192，核对实际分块、混合组批、缓存与投机接受长度，分开记录提交阻塞、设备进度和转移到下游的等待。

<a id="p0-serving"></a>

### P0 实机对照 · 4096 与 8192

在 RTX 5090 D 的隔离 SGLang 服务上切换 `chunked_prefill_size`，两端使用相同的合成输入。准入上限为 2，保留 FP4 KV、Exact-V FP16 PV、DFLASH 和 HiCache，禁用混合组批及 Prefill CUDA Graph。客户端验证 88 次请求均为冷前缀并生成 32 token。突发负载共 10 对，先跑 4096 和先跑 8192 各 5 对。8192 的第二组在同一进程完成长请求后采集，进程历史有差异。长请求共 4 对，启动顺序为 4096 后 8192。此前有未排空请求混入的试跑已剔除。[观测切片](../../../experiments/qwen/data/p0_serving.jsonl)

| 负载 | 每配置有效运行数 | 4096 完工中位数 | 8192 完工中位数 | 配对完工比 8192 / 4096 |
|---|---:|---:|---:|---|
| 4 × 10K | 10 | 2.388 s | 2.904 s | 中位 1.214，范围 1.070–1.310 |
| 128K | 4 | 32.265 s | 42.099 s | 中位 1.113，范围 0.217–3.720 |

- **突发负载。** 4096 赢了 10/10 对。两种启动顺序下 8192 分别慢 28.7% 和 11.5%（各组配对比的中位数）。4096 / 8192 的逐请求 TTFT 中位数为 1.285 / 1.642 s，客户端 TPOT 近似中位数为 14.19 / 9.68 ms，按前文门槛统计的 Goodput 近似中位数为 1.042 / 0.344 请求每秒。按输入对齐后，36/40 条生成序列完全一致，4 条存在差异。TPOT 近似包含尾部响应和客户端开销。
- **128K。** 两种配置各赢两对，4/4 条生成序列一致。服务端首轮报告的 Prefill 耗时为 54.41 / 63.41 s。之后 8192 的三次 Prefill 都在 6.70–6.74 s，其中两次从客户端首个 SSE 事件到响应结束仍花了 31.65 s 和 39.02 s。波动出现在不同时间窗口，具体依赖或物理原因仍待识别。
- **实机批次。** 按服务 PID、客户端串行运行顺序和新 token 总数核对日志，突发负载的 4096 / 8192 分别有 10–11 / 6–7 个 Prefill 批，128K 为 32 / 16 批。切片保留了每批新增序列数与 token 数。日志缺少请求级身份及 CUDA 关联，能核对批次组成，无法还原主机提交与设备工作重叠。[批次切片](../../../experiments/qwen/data/p0_serving_batches.json)
- **轨迹与时钟。** 每种分块各采了一次独立插桩突发负载，记录到 11 / 7 个 Prefill 范围。按 CUDA runtime 与 driver 关联检查，4096 的 103,229 个 kernel 中未发现完成早于关联宿主调用开始的情况，8192 的 96,019 个 kernel 中有 15,181 个违反该顺序。8192 的跨 CPU/GPU 比较因而无效。名义 1 秒的设备轮询也出现了 50.09 / 58.54 秒的采样间隔，无法据此做时钟归一化。[轨迹摘要](../../../experiments/qwen/data/p0_serving_trace.json) · [遥测覆盖](../../../experiments/qwen/data/p0_serving_telemetry.json)
- **仿真对照。** 仿真用总 token 预算，4096/8192 在突发负载下有 12/6 步含 Prefill，其中 8/2 步混合 Decode。实机使用分块上限，`max_prefill_tokens=16384` 且禁用混合组批。当前仿真预测突发负载下 8192 完工更早，与两组启动顺序下的实测方向相反。批次约束、实机接受长度和运行状态均可能影响差值，每多一步 Prefill 的关键路径主机增量仍待辨识。8.15 和 11.07 ms 仍是仿真条件下的边界。[仿真批次探针](../../../experiments/qwen/p0_reference.py)

用 `python -m review.p0_serving_score experiments/qwen/data/p0_serving.jsonl` 重跑配对和逐请求评分。采集记录保留了服务启动条件、源码身份的核查边界和目标机恢复方式。`review/p0_serving_live_preflight.md`（归档于 `dev` 分支）。

<a id="host-backpressure"></a>

### 非混合组批对齐与主机命令队列背压消融

为消除混合组批契约偏差与单一 `15 ms` 串行主机假设，运行库已为四个 batcher 补充可选参数 `allow_mixed_batch`（默认 `True` 保持旧快照兼容；`False` 强制纯 Prefill / 纯 Decode 批），并将有限深度 Host–GPU 命令队列正式沉淀为标准执行积木 `command_ring_buffer@1`（[command_queue.py](../../../infrarig/components/execution/command_queue.py)）。[host_backpressure.py](../../../experiments/qwen/host_backpressure.py) 直接复用 `command_ring_buffer@1` 与守恒 GPU 段适配器重放同一 `v3_burst.json`（零 MFU/MBU 拟合）：

| 变体（4 × 10K 突发，`cap=2`） | 4096 完工 ms（步数） | 8192 完工 ms（步数） | 8192 / 4096 | 暴露主机 ms | 同步等待 ms | 队列背压 ms |
|---|---:|---:|---:|---:|---:|---:|
| 旧混合组批 + 15 ms | 2134.37（12p/8m） | 2033.50（6p/2m） | 0.9527 | — | — | — |
| 非混合组批 + 15 ms | 2135.46（11p/0m） | 2068.08（7p/0m） | 0.9684 | — | — | — |
| 非混合 + `cmd_ring`（`D=4`，开启同步） | 2049.06（11p/0m） | 2033.08（7p/0m） | 0.9922 | 91.96 / 78.52 | 1396.3 / 1394.0 | 0.0 / 0.0 |
| 非混合 + `cmd_ring`（`D=4`，关闭同步） | 2033.03（11p/0m） | 2022.85（7p/0m） | 0.9950 | 75.93 / 68.28 | 0.0 / 0.0 | 916.6 / 920.3 |
| 非混合 + `cmd_ring`（`spec≈1.2`，开启同步） | 2381.46（10p/0m） | 2366.00（6p/0m） | 0.9935 | 161.16 / 147.72 | 1386.6 / 1384.8 | 0.0 / 0.0 |
| 实机中位数（`p0_serving.jsonl`，按 `max(req.wall_s)`） | 2383.9（10–11p/0m） | 2898.8（6–7p/0m） | 1.216 | — | — | — |

- **批次结构对齐。** `allow_mixed_batch=False, policy="prefill_first"` 将突发负载修正为 `10–11 / 6–7` 个纯 Prefill 步（`0` 混合步），与 [p0_serving_batches.json](../../../experiments/qwen/data/p0_serving_batches.json) 及 `p0_serving_trace.json` 一致；128K 长请求保持 `32 / 16` 个纯 Prefill 步（`cmd_ring` `D=4` 开启/关闭同步分别得 `6906.40/6840.45 ms` 与 `6860.03/6817.26 ms`，比值 `0.9905 / 0.9938`，`sync_wait` 从 `4538.7/4527.7 ms` 转移为 `ring_backpressure` `2984.6/2997.9 ms`）。
- **QSA 等待转移复现。** 在 `4096` 突发下关闭每段显式同步后，`sync_wait` 从 `1396.3 ms` 降为 `0`，但 `ring_backpressure` 从 `0` 升至 `916.6 ms`（`D=1/2/4/8` 分别为 `1396.3 / 1226.9 / 916.6 / 296.0 ms`），端到端真实缩短仅 `16.03 ms`（恰好等于消失的暴露主机空泡），与实机轨迹中“流同步消失、等待转移到下游 Launch/Memcpy”的现象一致。
- **消除伪偏好并隔离真实缺口。** 静态 `15 ms` 人为制造了 `8192` 快 `67–101 ms` 的伪结论；替换为拆分主机开销与 `CommandRingBuffer` 后，`8192 / 4096` 收敛至 `0.992–0.996`（3% 并列带内）。代入实测接受长度 `≈1.2` 后，`4096` 仿真为 `2381.46 ms`（实测 `2383.9 ms`），而 `8192` 仍差 **`+532.8 ms`**（实测单步 Prefill `466–600 ms` 约为 `4096` `165 ms` 的 2.8×，而非 2.0×）。这一缺口被干净隔离到 `8192` 单步 GPU/运行时非线性执行代价上，未做任何事后参数拟合。外部体系结构与分布式仿真器的源码参照边界见 [SIMULATOR_SURVEY.md](SIMULATOR_SURVEY.md)。

## 研究三 · 独立留出候选与预注册规则

P0 登记了历史暴露范围，包括原 T6、36 点诊断、CTA 计数、既往服务实验与本轮 4096/8192 组合。V3 预留相同任务下的向量化加载实现，V2 预留固定 N/K 下的两组新专家负载分布，服务级预留三个不同长度请求的冷前缀混合负载。记录了候选身份、允许证据、历史检索边界和冻结条件。新颖性仍需在冻结前核对实际候选来源与既往运行记录。[候选清单](../../../experiments/validation/holdout_manifest.json)

**先隔离留出集，再开发局部模型。** 研究二确定决定排序的调用、形状、依赖和误差预算。研究一对这些真实执行计划比较成本模型，将预测接回服务图重放。研究三分别检验以下两层，禁止用 T6 FP32 的误差倍数直接调整 Qwen4 NVFP4。

- **算子级**优先 V3。候选方向包括未测过的向量化加载、双缓冲或线程映射。核对历史覆盖，排除全部 36 个已知点。固定数学任务、正确性和计时边界，分别评估固定实现选 M、固定 M 选实现、联合筛选。V2 另留形状，V4 整体留出未看过性能的设备或框架。两张已用卡均不作新硬件留出。
- **服务级**另留 Qwen4 分块 × 混合负载或 Strata 预取窗口 × 驻留率组合。记录到达、批次、调用分布、主机提交、关键路径与逐请求结果。分别按完工时间及约定的服务质量目标评分。

揭晓前另行提交候选与源码摘要、允许证据、基线、预测、测量顺序、并列与弃权规则、质量约束、阈值及预算。交错重复测量，记录频率、离散度和异常，按设备和负载分别评分。

<a id="targets"></a>

### 盲测通用参考门限

| 任务 | 参考门限 |
|---|---|
| 算子时间与收益方向 | MAPE ≤20%，超过预定噪声和并列范围的方向判断准确率 ≥80%，同时报告可判断对数 |
| 唯一推荐 | 覆盖率 ≥60%，已推荐方案最大损失 ≤10% |
| 候选筛选 | 候选数缩减 ≥60%，保留集合中最佳方案损失 ≤5% |
| 服务级选择 | 在质量与服务约束下选型损失 ≤5% |
| 研究成本 | 分列建模、求解和保留候选复测成本，与全量实测及简单策略比较 |

各任务分别验收，具体阈值、统计口径与计算预算由各独立盲测协议在冻结前明确锁定。

<a id="direction-c-live"></a>

### 方向 C · 活体 SGLang 混部、非线性争用、QoS 闭环与故障剖面实机校验（RTX 5090 D）

在 `campus-target`（RTX 5090 D 32 GB，WSL2 `Ubuntu-Qwen4`）上复用未修改的既有 `/opt/qwen4/run_qwen4.sh`（SGLang `Qwen4-35B-A3B-NVFP4` + DFLASH + HiCache，端口 `10061`，常驻显存 `29645 / 32607 MiB`），完成四组随机交错实机测量，原始数据归档至 `experiments/colocation/data/`，离线 Schema v1 DES 校验入口为 [direction_c_live.py](../../../experiments/colocation/direction_c_live.py)：

- **C1 · `ResourcePolicy`（`shared` / `fatpipe` / `nonlinear`）**：
  - *消费卡 PCIe 单 Copy Engine 检验（C1a）*：64 MiB 双向 `H2D + D2H` 并发实测 `45.28 GB/s`（`2.964 ms`），`sharing='shared'` 预测 `44.75 GB/s`（误差 **`1.16%`**），而理想数据中心 `sharing='fatpipe'` 高估 **`+68.54%`**（`76.31 GB/s`），证实硬件策略需显式区分单/双拷贝引擎。
  - *活体 SGLang LS × 独立 BE 进程混部（C1b / C1c）*：单 BE 进程在 `0/25/50/75/100%` 配额下，LS DFLASH 步间 ITL 由 `8.55 ms` 升至 `11.99 / 13.66 / 15.18 / 15.13 ms`（部分占空比存在 `3.3%–3.6%` 跨上下文非线性折损，`NONLINEAR` 将 MAPE 由 `2.79%` 降至 `0.49%`）；3 个常驻 BE 进程逼近 32 GB 显存边界触发多上下文 WDDM/WSL2 抖动时（`k=1..4`），LS ITL 恶化至 `8.51 / 56.56 / 76.17 / 140.61 ms`，线性 `SHARED` 误差高达 **`70.71%`**，`ResourcePolicy(sharing='nonlinear')` 可在精确有理数速率内核内表达该退化曲线（拟合还原 MAPE `0.07%`，属事后表征而非留出盲测）。
- **C3a · `qos_controller@1` 四臂随机交错闭环（3 区组 × 16 s 突发-空闲周期）**：以独占基线 `8.55 ms` 事前设定 `high_watermark = 10.50 ms`、`low_watermark = 9.50 ms`、`suppress_bps = 5000`、`restore_bps = 2500`：
  - `solo_ls`：TTFT `92.4 ms`、ITL `8.59 ms`（p95 `9.16 ms`）、严重违约（`>13 ms`）`0.0%`；
  - `coloc_uncontrolled`：TTFT `143.6 ms`、ITL `15.43 ms`（p95 `16.58 ms`）、严重违约 `100.0%`、BE 完工 `13423 u`；
  - `coloc_qos_fast`（`50 ms` 延迟）：TTFT 恢复至 **`95.1 ms`**（`-48.5 ms`），严重违约压降至 **`23.7%`**（`-76.3 pp`），保留 **`69.6%`** BE 吞吐（`9341 u`）；将实测遥测快照导入 `qos_controller@1` 重放，3/3 区组逐 tick 容量轨迹 **`100.0%`** 精确一致；
  - `coloc_qos_lagged`（`1500 ms` 延迟）：3/3 区组一致出现延迟反馈过冲，p95 恶化至 **`16.17 ms`**（`+1.27 ms`），严重违约反弹至 **`36.7%`**（`+13.0 pp`），DES 重放平均容量误差 `≤ 2.7 pp`（4/6 轮达 `100%` 精确匹配）。
- **C3b · `fault_profile@1` 定时降级/断流/恢复（1024 MiB PCIe H2D，`10 → 5 → 0 → 10 GB/s`）**：健康态实测 `107.16 ms`（预测 `107.37 ms`，误差 `0.20%`），故障态实测 `182.16 ms`（预测 `182.37 ms`，误差 `0.12%`），净惩罚实测与预测均为 **`+75.00 ms`**。
- **C2 · `hier_collective@1` 单卡双层流水代理（64 MiB HBM+PCIe，零拟合）**：仅用单相独占标定（HBM `236.72 GB/s`、PCIe `23.16 GB/s`）预测 `chunks=1/2/4/8` 为 `3.522 / 3.246 / 3.119 / 3.079 ms`，实测 `3.597 / 3.164 / 3.107 / 3.125 ms`，MAPE **`1.63%`**（`chunks=4` 误差 `0.41%`）。**未验证边界**：本机为单卡 RTX 5090 D，真实多卡 NVLink + 多机 InfiniBand 2D 集合通信仍标注为待验证项。

<a id="phase3-gates"></a>

## 独立留出盲测汇总结果

以下算子、诊断、混合轨迹回放与服务/混部事前留出盲测均已完成冻结、独立实机揭晓与离线哈希/双后端复核；所有冻结文件及锁定的源代码均未事后改动：

| 验证项 | 候选 / 交付 | 关键实测与预测指标 | 结论 |
|---|---|---|---|
| **算子未见形状** | `V2-new-shapes`（RTX 4070 Laptop，`v2_graded=[113,89,59,39]`、`v2_extreme=[281,9,7,3]`） | 最大 rel MAD `0.357%`；方向 **`4/4 (100%)`**；3% 筛选集 `["16"]` 最大损失 **`0.00%`**；包络 `6/6`；求解 `0.043–0.164 s`；**中心 6 点 MAPE `27.79%`**（相对 `physical` `73.46%` 降 `-45.67 pp`，相对 `pipeline` `55.92%` 降 `-28.13 pp`）；共识弃权（`fast` 情景 `M=8/16` 并列） | **部分通过 / 诚实记录**（MAPE 超 `20%` 门限 `+7.79 pp`；事后诊断见 `v2_extreme` 在 `r=3` 触发 SM `1980→2475 MHz` 升频）。[报告](../../../experiments/grouped/V2_SHAPES_RESULTS.md) |
| **`8192` 根因隔离** | RTX 5090 D 4 份干净 `nsys 2026.1.3` 轨迹 + `2×2` 因果干预 | 全 4 份轨迹 **`0` 跨时钟域违例**；仅将 `--max-total-tokens 524288→131072`（释放 `2.28 GiB`），`8192` 突发完工 **`3140.5→2220.1 ms`（`-920.4 ms`，快于 `4096`）**，证实 `+532.8 ms` 根因为 **Windows WDDM/WSL2 隐性显存溢页/驻留驱逐**（`MOE_GG` 奇/偶 + `qsa_q_prep` 解释 `100.1%` 增量，峰值功耗反降 `-83.4 W`）。零拟合 SimGrid 风格溢出项（`V_cap=0.90×32607 MiB`）保留 `4096=2381.5 ms` 并解释 **`111.1%`** 残差（`8192=2958.2 ms`） | **PASS**。[诊断](PREFILL_8192_DIAGNOSIS.md) |
| **`v0.2B` 混合回放** | [hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py) | 精确校验 `p0-trace4096.gz`（`0` 违例），精确拒绝 `p0-trace8192.gz`（`15,181` 违例）；Schema v1 `Heap/SimPy` 等价、DAG `depends_on`、误差守恒最早分歧定位与 L1 Perfetto 导出全部通过；交叉核验干净轨迹消除 `8192_mt524288` `+592.16 ms`（`74.4%`）`step_service_delta`（`strict_0.89` 达 `-1.11 ms / 0` 分歧步） | **PASS**。[单测](../../../tests/integration/test_hybrid_trace_replay.py) |
| **混合冷前缀服务盲测** | `service-mixed-cold`（`[6144, 9216, 14336]`，`cap=2`，`max_total_tokens=524288`，`chunk ∈ {2048,4096,8192}`，`6` 随机区组 `18/18` 有效、`54/54` 冷前缀） | 实测 `2048=1473.7 ms`（Goodput `1.357 rps`）< `4096=1894.0 ms`（`+28.52%`）< `8192=1964.7 ms`（`+33.31%`）；Triton `<1 GiB` 警告 `0/6→3/6→6/6`、峰值功耗 `485.9→397.9→391.5 W` 再次印证 WDDM 溢页。冻结模型：`strict_0.89` 命中 **`3/3`（`100%`）排序、`0.0%` Regret**（选 `2048`）；`central_0.90` MAPE `16.65%`、排序 `2/3`；`optimistic_0.95`（忽略溢页）排序 **`0/3`**；跨情景共识诚实弃权且一致排除 `8192`（避免 `+33.31%` makespan / `+6.83%` goodput 损失） | **PASS（溢页机制验证 / 共识弃权）**。[报告](../../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md) |
| **混部 QoS 盲测** | `coloc-qos-unseen`（24 s 双峰潮汐 × 6 点 QoS 网格，`3` 随机区组 `24/24` 有效，最大 rel MAD `6.05%`） | 主联合 SLO（`severe<=25%` 且 `p95<=13 ms`）：`central` 与 `pessimistic` 分类准确率均达 **`100.0% (6/6)`** 且均命中实测唯一最优 **`h9.5_s6500`（`0.0%` Regret）**；`pessimistic` 的 `p95 MAE=0.184 ms`、`BE MAPE=8.96%`、`severe MAE=6.03 pp`；`h9.5` vs `h11.0` 锁低悬崖 **3/3 区组**复现（实测 BE 跳升 `11.40×` vs 预测 `9.74×`）；共识因 `optimistic` 差异诚实弃权 | **PASS（SLO 100% / 悬崖复现 / 共识弃权）**。[报告](../../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md) |
| **3D 原生 DSE 盲测** | `d3-serving-3d-dse`（RTX 5090 D 12 候选 `chunk × cap × max_total_tokens`，`[4096,8192,12288,16384]`，`out=32`，`72/72` 有效、`288/288` 冷前缀） | `K=2` makespan Regret **`0.000%`**（缩减 `83.33%`）、`s_high_spec_central` MAPE **`2.563%`**、排序 **`48/49 (97.96%)`**；无溢页区 `8192<4096`（`-2.511%`）与溢页区 `2048<8192`（`-24.533%`）双反转全命中；最大 rel MAD `6.364%` | **PASS（`5/5` 出口闸门全过）**。[报告](../../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md) |
| **多结构优化与最小探针盲测** | `v03b-multi-opt`（RTX 5090 D 6 套自回归 vs DFlash2 结构变体，`[2048,4096,8192,12288]`，`out=128`，探针 `3/3` + 揭晓 `36/36` 有效、`0/147` 缓存污染） | makespan、mean TPOT 与 goodput 的 `K=2` 短名单 Regret 均 **`0.000%`**（缩减 `66.67%`）；`H_high` MAPE **`7.599%`**、排序 **`13/13 (100%)`**；`model_diff` 0 高危告警、`SimPy` 6/6 一致、rel MAD `0.669%–4.493%`；Top-1 探针实测接受长度 `7.53` 快于冻结上限 `5.44`，触发 **`all_falsified = true`** | **部分通过（`5/6` 通过 / Gate 2 诚实失败）**。[报告](../../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md) |
| **同引擎跨模型迁移盲测** | `v03b-migration-llama`（RTX 5090 D Windows `llama.cpp`：`Qwen3.8-27B-NVFP4-MTP` → 未测 `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M`，8 套部署配置，`[1024,2048,4096,8192]`，`out=128`，探针 `3/3` + 揭晓 `24/24` 有效、`0/99` 缓存污染） | 显存可行性 **`8/8 (100%)`**（准确预警 `131K+q8_0` 与 `65K+f16` WDDM 溢出）、可行显存 MAPE **`1.47%`**；无先验物理包络全覆盖探针与留出 `6/6` makespan/TPOT，`evaluate_hypotheses` 保留 `H_mid_high/H_mid_mid`（`all_falsified=false`）；`K=2` makespan Regret **`0.263%`**、TPOT Regret **`0.000%`**、makespan 排序 **`8/8 (100%)`**；单探针闭式校准后 6 配置 makespan MAPE **`4.61%`**、TPOT MAPE **`3.47%`**，最大 rel MAD `1.242%`、`SimPy` 6/6 一致 | **PASS（`4/4` 出口闸门全过）**。[报告](../../../experiments/qwen/V03B_MIGRATION_RESULTS.md) |
| **跨引擎混合卸载迁移与盲测 Agent 对照** | `v04-strata-migration`（RTX 5090 D：SGLang `Qwen4-35B-A3B` → Windows Strata `Nemotron-3.5-Super-120B-A12B-NVFP4` `66.7 GiB`，7 配置 `slots × chunk × spec`，未见 `2048p+64g`，2 对称区组 `12/12` 有效，rel MAD `<= 2.39%`） | **显存 Gate 1 通过**：参考模型与盲测外部 Agent（仅看文档与源码）均命中 **`7/7 (100%)`** 可行性（预警 `s256` 溢流超时），可行显存 MAPE **`3.89% / 3.68%`**；双方均命中真机第 1 名 `st_s176_c2048_nospec`（`total_ms` Regret **`0.000%`**），盲测 Agent 排序 **`9/13 (69.23%)`**（除 `c256` 外 **`9/9`**），且精准预测 `--spec 3` 命中率暴跌（`84.9%→60.7%`）；**Gates 2–4 诚实失败**：暴露 64 GiB 主机内存无法锁页 59.1 GiB 专家（退化至 `~1.3 GB/s` 非锁页 `mmap`）及 `c256` 解码快 `2.07×` 两个未建模物理机制 | **部分通过（`1/4` 通过 / 诚实定位主机锁页悬崖）**。[报告](../../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) |

**剩余未验证与边界说明**：
1. **RTX 4070 Laptop 锁频复测与 `M=4/8/16` 扁平化差异**：`V2-new-shapes` 未改冻结预测，其中心 MAPE `27.79%` 仍超 `20%` 门限（`v2_graded` 名义 `1980 MHz` 下实测 `22.16/22.21/21.31 μs` 较预测更平），需后续另立锁频新协议诊断。
2. **DFLASH 合成冷前缀接受长度漂移**：`service-mixed-cold` 中冷合成 prompt 触发 `spec_accept_length = 5.49–6.40`（冻结沿用 `[80, 20] ≈ 1.2`），导致无溢页 `2048` 绝对时延偏高约 `477 ms`，但溢页增量（预测 `+440 ms` vs 实测 `+491 ms`）吻合紧密。
3. **软悬崖与真机多上下文漂移**：WDDM 驱逐呈软阈值（`4096_mt524288` 在 `V_cap=0.90` 下略低于硬阈值却已发生部分溢页），`coloc-qos-unseen` 中 `h11.0_s6500` 因 `+3.96%` 基线漂移产生连续锯齿环（`33.73%` vs `9.28%`）。真实多卡 NVLink / 多机 IB 与 V4 未见硬件仍待后续阶段验证。

## 离线重跑

```powershell
python -m experiments.grouped.sufficiency
python -m experiments.grouped.evaluation
python -m experiments.grouped.subcore_model
python -m experiments.grouped.v2_shapes_study --verify
python -m experiments.grouped.v2_shapes_reveal --score
python -m experiments.qwen.sensitivity
python -m experiments.qwen.p0_reference
python -m experiments.qwen.host_backpressure
python -m experiments.qwen.prefill_8192_diagnosis
python -m experiments.qwen.service_mixed_cold_study --verify
python -m experiments.qwen.service_mixed_cold_study --score experiments/qwen/data/service_mixed_cold_observed.jsonl
python -m experiments.colocation.direction_c_live
python -m experiments.colocation.coloc_qos_holdout --verify
python -m experiments.colocation.coloc_qos_holdout --score experiments/colocation/data/coloc_qos_holdout_observed.json
python -m experiments.qwen.d3_multi_dim_dse_study --verify
python -m experiments.qwen.d3_multi_dim_dse_study --score
python -m experiments.validation.research_v03b_benchmarks
python -m experiments.qwen.v03b_multi_opt_study --verify
python -m experiments.qwen.v03b_multi_opt_study --score
python -m experiments.qwen.v03b_migration_study --verify
python -m experiments.qwen.v03b_migration_score
python -m experiments.strata.v04_strata_migration_study --verify
python -m experiments.strata.v04_strata_migration_study --score
python -m experiments.strata.sensitivity
```
