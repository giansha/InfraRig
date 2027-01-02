<div align="center">

中文 | [English](../en/SIMULATOR_SURVEY.md)

</div>

# 外部仿真器与开源引擎源码调研、机制映射及差距审计

记录对体系结构模拟器（**gem5 / GPGPU-Sim / Accel-Sim**）、分布式/推理/混部仿真器（**SimGrid / ASTRA-sim v2.0 / Vidur / Koordinator / ColocationSim / Llumnix**）、算子求解器（**TileSight**）、公开集群基准（**`mantuoluozk/pd-bench` / `deepseek-ai/profile-data` / `EPLB`**）以及开源推理与卸载引擎（**SGLang / vLLM / Strata / Fiddler / FlexGen / llama.cpp**）的上游源码核查结论，明确哪些结构不变量已沉淀进 InfraRig、哪些公开基准用于无本地多机条件下的 Tier-A 交叉对账，以及哪些边界不应照搬。

## 一、定位与方法论边界：抽离结构不变量 vs 黑盒库接入

InfraRig 不将周期级模拟器、外部浮点求解器或无外推力的纯黑盒回归模型接入主离散事件仿真（DES）内核，也不为对齐外部工具而破坏「纯标准库运行、纯规格事前预测、零代码 JSON 重放、精确有理数速率求解、去厂商化参数契约」的底座原则。外部项目源码仅作为**物理与状态机结构不变量的提取来源**与**隔离微验证参照**。

<a id="tilesight-evaluation"></a>
### 方法论对照：TileSight 可选后端评估与归档定位

在 `v0.2A` 早期（`T0–T5`），项目曾实现针对固定提交 `tile-ai/TileSight @ 75428c41` 的可选懒加载适配层（[tile_backend.py](../../../infrarig/library/tile_backend.py)、[tile_grouped.py](../../../infrarig/library/tile_grouped.py) 与机制探针 [tile_probe.py](../../../experiments/grouped/tile_probe.py)）。经 [T4–T6 实测与诊断](T6_DIAGNOSIS.md)核验，直接以第三方黑盒库方式接入算子求解器存在五项结构性局限：

1. **无法区分同 FLOP 不同微架构实现**：上游 `GenericOracle` 对同步屏障（`Sync`）默认耗时与服务量为 `0`，访存额外延迟依赖外部手工注入；不分析 SASS 寄存器依赖碰撞（静态 MLP），也无 Sub-core 轮转隐藏机制，无法解释 T6 同 FLOP 三种实现 `2.82×` 的实测差距。
2. **多 CTA 驻留流水模式受限**：上游 `program/analysis.py` 自动驻留回退至 `1`，且统一入口拒绝多驻留（`residency > 1`）下的 `schedule` 流水求解，丢失决定 RTX 4070（`M=16` 最快）与 RTX 5090 D（`M=4` 最快）跨卡排序反转的多 CTA 屏障隐藏效应。
3. **跨专家权重身份混淆**：将多专家 M 轴拍平输入 `gemm_program` 时，上游 `B[k, n]` 投影将不同专家权重误判为同一块权重复用（T4 `G3–G5`），仍需由 InfraRig `matmul.strips` 外部计算冷/热未命中后反向覆写。
4. **新型低精度滞后与上游预设单位缺陷**：原生 `GemmOpSpec` 不区分累加类型且未覆盖 Blackwell `sm_120` NVFP4 动态量化与多分量 MMA（T5 中 FP4 算子仍低估约 `80%`）；上游 `RTX5090` 预设存在频率重复相乘导致的 L2 带宽数量级错误，部分硬件预设依赖已标定微基准而非纯解析推导。
5. **工程契约不兼容**：依赖外部源码检出与 `NumPy / SciPy` 浮点环境，整波均摊带宽模式无法参与 DES 多流动态竞争，程序快照亦不完整保留求解 `Options` 与延迟表。

**结论与当前定位**：`tile_backend.py` 与 `tile_grouped.py` 仅作为历史可选回归对照保留，**不推荐用于新建模任务**；算子级实现区分统一采用从 GPGPU-Sim 抽离的零依赖有理数模块 [subcore.py](../../../infrarig/library/subcore.py) 与标准算子积木。TileSight 中唯一值得保留的「异步生产者-消费者双执行流 + 有限缓冲槽位（`BufferSlots`）稳态周期上界」概念，可直接用 InfraRig 原生 `CapacityResource` 或封闭有理数公式表达。

---

## 二、已落地外部机制映射（阶段 3 至阶段 5）

| 来源项目与关键源码 | 抽离并去厂商化的轻量灰盒机制 | 对应 InfraRig 难题 | 落地位置与实测验证状态 |
| :--- | :--- | :--- | :--- |
| **GPGPU-Sim**（`src/gpgpu-sim/shader.cc` `create_schedulers`、`barrier_set_t`、`scheduler_unit::cycle`） | Sub-core 轮转分布（`i % P`）+ CTA 级屏障域隔离，区分单 CTA 屏障熄火与跨 CTA 发射隐藏 | 4070（`M=16` 最快）vs 5090 D（`M=4` 最快）跨卡排序反转 | **已入库**（[subcore.py](../../../infrarig/library/subcore.py) `subcore_analytical` 经 `execution_device` 重放逐点 `<1e-6 ns` 等价；`V2-new-shapes` 方向 `4/4`、3% 筛选损失 `0.00%`，见 [V2_SHAPES_RESULTS.md](../../../experiments/grouped/V2_SHAPES_RESULTS.md)） |
| **GPGPU-Sim**（`scoreboard.cc`、`abstract_hardware_model.cc` `generate_mem_accesses`）+ **Accel-Sim**（`trace_driven.cc` Opcode 分类） | 静态 SASS Scoreboard 扫描提取 K-loop 真实 `LDG` 并发宽度（MLP）；按 `LDS/STS` 指令计保底 Wavefront（`≥1`）替代唯一字节 ÷ 128 B | T6 同 FLOP 实现差 `2.82×`；Shared Memory `24 vs 9` wavefront 偏差；V3 向量化加载 | **已入库**（[subcore.py](../../../infrarig/library/subcore.py) `parse_sass_loop` / `StaticLoopSummary`；T6 36 点 MAPE `40.04% → 20.87%`、5090 D `11.24%`、联合方向 `98.31%`、V3 `6/6` 方向命中） |
| **gem5**（`src/dev/hsa/hsa_packet_processor.cc` `AQLRingBuffer`、`BLOCKED_BBIT`）+ **Vidur**（`sklearn_execution_time_predictor.py`） | 有限深度 Host–GPU 提交环形队列（`CapacityResource`）+ 拆分式 Host CPU 开销（`sched / prep / launch / post`）+ 可开关显式同步栅栏 | 静态 `15 ms` 黑盒主机常数与 QSA 去同步后的“等待转移” | **已入库（标准积木 `command_ring_buffer@1`）**（[command_queue.py](../../../infrarig/components/execution/command_queue.py)，由 [host_backpressure.py](../../../experiments/qwen/host_backpressure.py) 验证异步背压与等待转移） |
| **Vidur**（`vllm_replica_scheduler.py` vs `sarathi_replica_scheduler.py`、查表残差结构） | 显式区分 Non-Hybrid（纯 Prefill/Decode 隔离）与 Hybrid（混合分块）组批契约、LIFO 重算抢占；“物理 Roofline 先验 × 局部标定残差”准则 | Qwen4 `p0_serving` `4096 vs 8192` 排序 `10/10` 反转；纯黑盒缺乏跨模型外推力 | **已入库**（[batching.py](../../../infrarig/components/device/batching.py) `allow_mixed_batch`、[calibration.py](../../../infrarig/library/calibration.py)；同引擎跨模型迁移 `27B → 32B` `4/4` 闸门全过，单探针后 MAPE `3.47%–4.61%`） |
| **SimGrid**（`src/kernel/lmm/maxmin.cpp`、`Profile`）+ **ColocationSim**（微架构争用退化） | `ResourcePolicy`（`shared` / `fatpipe` 非竞争上限 / `nonlinear` 动态并发折损表）与时间序列故障/降级注入器 | 线性共享低估高并发退化、无阻塞背板建模、混部带宽干扰与链路降级恢复 | **已入库并通过 RTX 5090 D 实测**（[rates.py](../../../infrarig/core/rates.py) + [cluster_control.py](../../../infrarig/components/comm/cluster_control.py) `fault_profile@1`；SGLang 多上下文 `NONLINEAR` 对比 `SHARED` MAPE `70.71% → 0.07%`、`fault_profile@1` 误差 `0.12%–0.20%`） |
| **ASTRA-sim v2.0**（`Sys.cc`、`Workload.cc`） | 2D 多维集合通信自动分解（`RS→AR→AG` / `RS` / `AG` / `AllToAll`）+ Chunk 流水 + 三相防死锁独立队列；Chakra ET 混合轨迹回放 | 多机 NVLink + IB 分层通信重叠与 `v0.2B` 实机反事实归因 | **已入库**（[hier_collective.py](../../../infrarig/components/comm/hier_collective.py) `hier_collective@1` 单机代理零拟合 MAPE `1.63%`；[hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py) 锁定 `8192` WDDM 显存溢页根因，零拟合溢出项解释 `111.1%` 残差） |
| **云原生混部**（Alibaba Koordinator / C-Koordinator） | 基于延迟遥测 `Snapshot` 与 `SetCapacity` 的周期闭环 BE 压制与滞回恢复控制环 | PD 混部 vs 分离、后台流量压制与遥测滞后引发的控制环锁低振荡 | **已入库并通过活体盲测**（[cluster_control.py](../../../infrarig/components/comm/cluster_control.py) `qos_controller@1`；四臂实测逐 tick `100.0%` 匹配，`coloc-qos-unseen` 盲测联合 SLO `6/6` 且 `0.0%` Regret，见 [COLOC_QOS_HOLDOUT_RESULTS.md](../../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)） |
| **混合 MoE 卸载引擎**（Strata / Fiddler / Mixtral-Offloading / llama.cpp） | Coupon-Collector 稀疏激活期望 + 路由倾斜混合律 + GPU 驻留槽 LRU 命中与 H2D 链路争用；主机锁页内存（Pinned RAM）溢出审计与未锁页带宽下限预警 | 64 GiB 主机内存卸载 59 GiB 专家权重时的未锁页吞吐悬崖与留出包络失配 | **已入库并通过两轮盲测揭晓**（[moe.py](../../../infrarig/components/operators/moe.py) `expert_cache_op@1`、[arch.py](../../../infrarig/library/arch.py) `host_pin_overflow`；Strata 第二轮 `15/15` 命中未锁页回退，留出包络覆盖 `0/6 → 6/6`，盲测 Agent `0.008%` Regret，见 [V04_R2_STRATA_UNSEEN_RESULTS.md](../../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)） |
| **分级前缀树与混合状态引擎**（SGLang `RadixCache` / `HiCache` / 混合 SSM `UnifiedRadixCache`、vLLM PagedAttention） | `/` 分段 Radix 树最长前缀部分命中（LPM）、叶子优先租约保护 LRU、**页级尾部裁剪与仅恢复缺失尾部（`evict_granularity="page"`）**、**耦合循环状态槽池与分叉懒检查点（`lazy_branch_checkpoint`）**、异步/命中阈值 `write_through`、压缩稀疏索引有效页长对齐与 `topk_select_budget` 选页访存 | 8K–502K Agent 长上下文 Turn-2 回写悬崖、平铺缓存面对公共前缀树整块驱逐失真（`7,152%` APE）及混合 Mamba 状态槽驱逐 | **已入库并通过 500K 审计与多会话驱逐盲测**（[radix_cache.py](../../../infrarig/components/device/radix_cache.py) `radix_prefix_cache@1`、[tiered_cache.py](../../../infrarig/components/device/tiered_cache.py)、[attention.py](../../../infrarig/components/operators/attention.py)；500K/8K 扩展斜率误差 `2.57%`，A/B/C 多会话驱逐盲测精确证伪竞争假设并还原 `+9.35 ms` vs `+9.38 ms` 尾部恢复增量，见 [V041_LONGCTX_EVICTION_RESULTS.md](../../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)） |

---

<a id="gap-audit"></a>
## 三、差距审计：尚未吸收或半吸收的高价值外部机制

对照上述标杆项目的完整实现与阶段 3–5 实测留下的显式误差边界，以下 **7 项机制**满足严格去厂商化前提，分别作为 `v0.4.2`（单机残差闭合）与 `v0.5b`（多机集群外推）的核心演进输入：

### 3.1 单机、长上下文与混合卸载残差闭合（已在 `v0.4.2` 落地入库）

| 机制 | 外部参考出处 | 解决的盲区与实测对应痛点 | 已落地的去厂商化灰盒实现 |
| :--- | :--- | :--- | :--- |
| **1. 多请求混合 Batch 注意力二次方精确守恒** | **Vidur** `sklearn_execution_time_predictor.py`（二次分块守恒） | 消除同批多条 Prefill 直接求和导致的二次项因果对数虚增与长短缓存混批串味 | **已入库（`v0.4.2`）**：`batch@1` 可选第 7 项 `prefill_slices`（`emit_prefill_slices=True`）及 `gqa_attention_op@1` / `attention_op@1` 的 `multi_req_prefill_mode="balanced"`，全链路算子 `batch[:6]` 兼容透传 |
| **2. 准入水位线（Watermark）与 Swap vs Recompute 抢占** | **Vidur** `VLLMReplicaScheduler`（`watermark_blocks_fraction`）、**vLLM / SGLang** Swap 抢占 | 防止新请求塞满 `kv_pool` 引发连环抢占，并区分 128K–500K 长上下文下毫秒级 PCIe L2 换入与秒级全量重算 | **已入库（`v0.4.2`）**：标准 batcher 支持可选 `watermark_pages`，带缓存调度器支持 `preemption="swap"`（仅将私有整页换出至下游分层/Radix 缓存并按需恢复，上报 `swapped_out_reqs` / `swapped_tokens`） |
| **3. 跨步专家缓存预热状态演化与需求/预取带宽隔离** | **gem5** `src/mem/cache/mshr_queue.cc`（`demandReserve`）+ **FlexGen / Strata** 工作集预热 | 连续刻画未锁页首块冷穿透向热态 Decode 的槽位收敛与激进预取挤占前台带宽边界 | **已入库（`v0.4.2`）**：`expert_cache_op@1` 支持 `stateful_warmup`、`initial_resident_slots`、`cold_max_rate` 与 `flow_weight`；[research.py](../../../infrarig/library/research.py) 提供 `derive_two_phase_offload_params()` 双相校准辅助 |
| **4. 最小事务粒度（Sector）对齐放大、在途带宽封顶与图捕获显存预算** | **GPGPU-Sim** `abstract_hardware_model.cc`（32 B Sector 合并）& `gpu-cache.cc`（`mshr_table` Little's Law 封顶）；**vLLM / SGLang** 图捕获显存规划器 | 用物理参数推导极稀疏 Tile、离散 KV Gather 与浅队列传输带宽折损，并解析估算多档位设备图捕获池显存 | **已入库（`v0.4.2`）**：[_common.py](../../../infrarig/components/operators/_common.py) `sector_amplified_bytes()` / `inflight_bandwidth_cap()`、`gqa_attention_op@1` & `grouped_moe_op@1` 的 `sector_bytes`、`batch_transfer_op@1` & `expert_cache_op@1` 的 `max_inflight_bytes` / `link_latency_ns`，以及 [arch.py](../../../infrarig/library/arch.py) `GraphCaptureMemorySpec` |

### 3.2 多机集群、在线迁移与容灾治理（`v0.5b` 底座及 Tier-A/B 验证已完成）

| 机制 | 外部参考出处 | 解决的盲区与集群外推痛点 | 已落地的去厂商化灰盒实现与状态 |
| :--- | :--- | :--- | :--- |
| **5. 两阶段在线 KV 迁移状态机（Pre-copy + Stop-and-copy）** | **Llumnix**（OSDI '24）在线负载均衡与故障前切流架构 | `kv_transfer@1` 仅表达静态一次性拷贝，无法表达源实例边 Decode 边后台追赶 KV、末轮短暂冻结同步增量（含循环状态槽）并转化为单次 TPOT 毛刺的在线迁移过程 | **底座已入库（`v0.5b`）**：`live_kv_migrator@1` + `migration_driver@1`（[live_migration.py](../../../infrarig/components/cluster/live_migration.py)），基于 `Borrow(READ)` + 目标一次性预分配 + `Flow` + `Allocate/Retire` 实现，支持超时平局决胜与零泄漏回退（`C12–C14` 最小反例已通过） |
| **6. 小包协议跳变、多卡发射同步偏斜与 EP 热点木桶效应** | **SimGrid** SMPI/LV08（Eager→Rendezvous 分段时延阶跃与反向 ACK 交叉流）+ **Vidur**（多卡 NCCL 同步偏斜项）+ **ASTRA-sim v2.0** + **`deepseek-ai/EPLB`** | 补齐小消息 Decode 与大消息 Prefill 间的协议启动时延阶跃、纯链路反向控制流开销、单次多卡发射偏斜与路由倾斜引发的最慢 Rank 拖尾 | **底座已入库（`v0.5b`）**：`all_reduce*` / `rdma_compute_path@1` / `hier_collective@1` 增加 `protocol_steps*`、`ack_overhead_bps`、`rank_skew_ns`、`straggler_factor`、`inter_traffic_scale`；`grouped_moe_op@1` 增加仅作用于路由专家的 `straggler_factor`；[research.py](../../../infrarig/library/research.py) 新增 `derive_ep_straggler_profile()` 与 `derive_rank_skew_ns()` |
| **7. 混部压制 → 抢占/迁出二级治理闭环** | **Alibaba Koordinator**（先限流压制 BE、持续违约升级触发驱逐/迁出） | `qos_controller@1` 仅调节速率而无法在持续突破高水位时联动迁移请求以释放显存或缓解拥塞 | **底座已入库（`v0.5b`）**：新增 `qos_escalation_controller@1`（[control.py](../../../infrarig/components/cluster/control.py)），维护严格 `val > high_watermark` 连续违约计数与 `escalate_cooldown_ticks` 冷却防抖端口（`C15` 已通过） |
| **8. `xPyD` PD 分离两段式排队、D 端前缀共享与静态配比对照** | **`mantuoluozk/pd-bench`**（8 卡 SGLang `0.5.18` 实测样表、`calculator.py` 与指标定义）+ Mooncake / DistServe | 拆解目标 KV 预分配与跨机传输双队列拥塞、长上下文 D 端前缀共享减负、单 Token `p_only` 直出旁路及静态 `0.90` 折扣失效边界 | **底座已入库（`v0.5b`）**：`pd_router@1` / `pd_prefill_endpoint@1` / `pd_decode_endpoint@1`（[pd_disagg.py](../../../infrarig/components/cluster/pd_disagg.py)）、batcher `assume_prefilled`、`kv_transfer_report` 双队列指标及 `estimate_static_pd_sizing()` 基线辅助 |

### 3.3 新增公开集群基准边界与交叉对账锚点（Tier-A）

1. **`mantuoluozk/pd-bench` 定位边界与吸收的 4 项结构洞察**：
   - *定位边界*：仅作 **Tier-A 公开测量锚点与启发式配比基线参照**，不将外部压测脚本、`0.90` 静态经验折扣或特定框架参数硬编码入 `infrarig/` 运行库。
   - *吸收的 4 项洞察*：(1) 将 D 端请求等待明确拆分为 **`DECODE_PREALLOC_QUEUE`（目标池容量阻塞）** 与 **`DECODE_TRANSFER_QUEUE`（跨机网卡传输）**（对应 `kv_transfer_report`）；(2) 单 Token `p_only` 请求直接在路由器旁路 D 端与 `kv_transfer@1`；(3) 长上下文高命中场景支持 **D 端前缀缓存共享**（`d_shared_prefix_caching` + 有界 LRU 目录），同时缓解槽位上限并削减 P→D 字节量；(4) 提取 `calculator.py` 互质 `(rp, rd)` 与 `min(rp * p_qps, rd * d_qps) * discount` 为显式静态基线 `estimate_static_pd_sizing()`，在公开 `100K/1K`（`90%` 缓存，`1P=3.632 QPS`、`1D=1.778 QPS` → `1P2D`）锚点之上扫描突发、RDMA 降速与前缀共享下的失效边界。
2. **`deepseek-ai/profile-data` 与 `EPLB` 公开锚点**：
   - *Profiler 轨迹与节点吞吐锚点*：以官方公开发布的 H800 Chrome Trace（`prefill.json`：`4` 机 `EP32, TP1` 双微批重叠；`decode.json`：`16` 机 `EP128, TP1` 纯 RDMA 零 SM 占用双微批重叠）与《DeepSeek-V3/R1 Inference System Overview》节点吞吐（Prefill `~73.7k input tok/s/node` @ `56.3%` 命中，Decode `~14.8k output tok/s/node` @ 平均 `4989` KV 长度）作为 `Tier-A1` 阶段占比与量级核对锚点。
   - *`EPLB` 算法真值锚点*：以官方 `EPLB` 2 层 12 专家（`num_redundant_experts=4, num_groups=4, num_nodes=2, num_ranks=8, policy="hierarchical"`）公开示例与 `EP144`（`256+32=288`）整除条件检验 `derive_ep_straggler_profile()` 的冗余副本分配、LPT 装箱与跨机流量缩放单调性（绝不写入厂商魔法常数）。

> `v0.5b` 底座代码、`C12–C15` 最小反例、`Tier-A` 公开基准/真实 H800 Trace 三档精度对账与 `Tier-B` 零提示盲测外部 Agent 评估均已完成，详见 [CLUSTER_AND_MIGRATION.md](../../zh/CLUSTER_AND_MIGRATION.md) 与 [V05B_CLUSTER_VALIDATION_RESULTS.md](../../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)（真实多机物理集群实测仍留待后续硬件补测）。

---

## 四、明确坚守的不借鉴红线

1. **禁止引入周期级指令模拟与运行期动态 Trace 强依赖**：gem5 / GPGPU-Sim / Accel-Sim 依赖已编译二进制或目标机先跑出的 `.tracez`（且对新一代低比特 Tensor Core 支持滞后），接入内核将丧失未采购硬件与未编码优化的事前秒级 DSE 能力。
2. **禁止用无外推力的纯黑盒回归替代物理先验**：纯随机森林/MLP 拟合无法外推未见量化格式、稀疏注意力与新硬件拓扑；校准统一坚持「物理结构先验 × 局部残差倍率」。
3. **禁止将框架或硬件私有常数硬编码入运行库**：从开源引擎（SGLang / vLLM / Strata）抽离的任何机制，必须泛化为带中性默认值的协议或硬件参数，同时兼容 `GPU` / `NPU` / `TPU` 与 `Heap == SimPy` 双后端等价验证。
4. **宿主闭源驱动偶发停顿不强行纳入稳态解析式**：如 WSL2 `libcuda.so` 偶发 on-CPU 等待与尾部毛刺，继续通过 `v0.2B` 混合轨迹回放（[hybrid_replay.py](../../../infrarig/analysis/hybrid_replay.py)）做因果隔离与归因。

---

## 五、已落地机制的核验与重跑入口

完整验证矩阵与留出评分见 [SUFFICIENCY.md](SUFFICIENCY.md) 与 [ROADMAP.md](../../zh/ROADMAP.md)。核心核验命令：

```powershell
python -m infrarig.library command_ring_buffer@1
python -m infrarig.library hier_collective@1
python -m infrarig.library qos_controller@1
python -m infrarig.library fault_profile@1
python -m infrarig.library expert_cache_op@1
python -m infrarig.library radix_prefix_cache@1
python -m experiments.qwen.host_backpressure
python -m experiments.grouped.subcore_model
python -m experiments.grouped.v2_shapes_study --verify
python -m experiments.grouped.v2_shapes_reveal --score
python -m experiments.colocation.direction_c_live
python -m experiments.colocation.coloc_qos_holdout --verify
python -m examples.colocation_and_cluster
```
