<div align="center">

中文 | [English](../en/ROADMAP.md)

</div>

# InfraRig 研究与开发路线

InfraRig 让工程师和 AI Agent 在采购硬件、实现优化或部署服务前，用硬件规格、算法、实现假设和预期负载构建白盒/灰盒模型，探索设计空间（DSE）。有实机后，可沿同一模型对齐轨迹、解释偏差并检验优化。两条路线都覆盖稳态服务与请求突发、多轮闭环、长短请求混跑、链路降级和故障恢复。

> **版本号按可独立验证的能力划分。** v0.1 描述确定性内核与基础目录。后续版本均遵循「外部标杆源码核查 → 抽离去厂商化结构不变量 → 事前冻结盲测揭晓」的闭环演进（详见[外部仿真器与开源引擎调研](../research/zh/SIMULATOR_SURVEY.md)）。预测路线可在没有目标机、标定数据或 Agent 的条件下独立推进。

## 一、当前能力（0.2.0.dev6）

InfraRig 当前已具备完整的参考内核、7 层可组合标准库与用户工作区编译流水线：

- **确定性内核与双后端验证**：基于 [v0.1 核心契约](CORE_CONTRACT.md) 实现 `HeapScheduler` 与 `SimPyScheduler` 双后端等价调度、精确有理数速率求解（含 `Flow.max_rate` 单流封顶及 SimGrid 风格的 `ResourcePolicy`：`shared` / `fatpipe` / `nonlinear` 动态并发折损）、容量租约仲裁与延迟视图，通过 [C1–C9 最小反例](../../tests/integration/test_minimal_counterexamples.py) 与 [C10–C11 共享策略反例](../../tests/core/test_rate_policies.py) 验证。
- **7 层标准化模型目录**：[infrarig/library](../../infrarig/library) 提供 **62** 个版本化标准积木（含 `command_ring_buffer@1`、`hier_collective@1`、`qos_controller@1`、`qos_escalation_controller@1`、`fault_profile@1`、`live_kv_migrator@1`、`pd_router@1`、`pd_prefill_endpoint@1`、`pd_decode_endpoint@1`、`migration_driver@1`、`expert_cache_op@1`、`batch_fork@1`、`spec_batcher@1`、`radix_prefix_cache@1`）与 **7** 个构图/硬件模板（覆盖 `operator`、`execution`、`device`、`comm`、`cluster`、`workload` 六大动态结构层级与 3 尺度静态资源/硬件模板），另提供 `v0.2A` 原生有理数子核屏障提供者（[subcore.py](../../infrarig/library/subcore.py)），全部支持 `python -m infrarig.library` 机器可读查询与 `--layer` 检索。
- **第一性原理算子、异构硬件与微基准标定**：支持去厂商化的异构硬件抽象（`DeviceSpec`：`GPU` / `NPU` / `TPU` 及混部 `NodeSpec`）、可扩展量化策略（`DType` / `QuantPolicy.from_hf_config()`）、架构推导（`ModelArch` 含解耦 `moe_layers` / `dense_ffn_layers`、`moe_latent_size` 隐空间 MoE 与 `effective_kv_page_size()`、`derive_layer_params()`、`EfficiencySpec.roofline()`、全栈显存与主机锁页内存审计 `estimate_memory_budget()`）以及可复用的单层算子微基准标定工具（`CalibrationStore` / `build_bench_plan` / `run_microbench`）。
- **独立工作区与零代码导出**：工程师和 Agent 可在独立 Python 文件中使用 `Workspace`、`@subsystem` 与 `refine` / `expand` 混配粗细粒度拓扑并保留 `metadata.hierarchy`；编译产物可通过 `python -m infrarig <model.json>` 脱离原代码重放，并导出 Perfetto Trace JSON、可折叠分层 Mermaid / DOT 拓扑图与纯 SVG 泳道图（L1 可视化基础）。
- **解析性能预测、混合轨迹回放、原生约束 DSE、确定性研究工具箱与 What-If 沙盘**：`v0.2A` 提供子核屏障解析提供者（[subcore.py](../../infrarig/library/subcore.py)）与静态 SASS Scoreboard 摘要；`v0.2B` 提供 Chakra 风格的混合轨迹回放与最早分歧定位（[hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)）；`v0.3A` 提供脱离 Agent 可独立运行的双层原生约束 DSE（[CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)），支持约束 Pareto 前沿、一致排除、Minimax-Regret 短名单、1D/2D 反转边界二分扫描与多阶段瓶颈转移归因；`v0.3B` 提供面向外部 Coding Agent 与工程师的双层确定性研究工具箱、参数化概率分布无先验敏感性报告（[uncertainty.py](../../infrarig/analysis/uncertainty.py)）、第一性原理草稿显存预算（`DraftMemorySpec`）与 `python -m infrarig.research` CLI（[MIGRATION_AND_REVIEW.md](MIGRATION_AND_REVIEW.md)）；`v0.5c` 提供双层 What-If 反事实迭代沙盘（[WHATIF_SANDBOX.md](WHATIF_SANDBOX.md)），覆盖重叠感知关键路径净空、父子重叠吸收与瓶颈转移、`CalibrationEnvelope` 外推漂移护栏与 `WhatIfLedger` 台账。

**当前已验证范围与显式遗留边界。** 阶段 3 的算子未见形状、WDDM 显存溢页根因隔离、混合冷前缀服务与活体混部 QoS 盲测均已揭晓（见 [SUFFICIENCY.md#phase3-gates](../research/zh/SUFFICIENCY.md#phase3-gates)）；阶段 4 的 `v0.3A`（`5/5` 全过）与 `v0.3B`（多优化方案 6 变体 `5/6` 通过；同引擎 `llama.cpp` 跨模型迁移 `Qwen3.8-27B → DeepSeek-R1-32B` **`4/4` 出口闸门全过**，显存 MAPE `1.47%`、单探针后 makespan/TPOT MAPE `4.61% / 3.47%`、`K=2` Regret `0.263% / 0.000%`）均已收口。阶段 5 `v0.4` / `v0.4.1` 已完成四轮实机验证与两轮底座升级：(1) 两轮 RTX 5090 D Windows Strata 跨引擎混合 MoE + 零提示盲测外部 Agent 双轨前瞻揭晓（[首轮报告](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [第二轮报告](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)），主机锁页审计 `15/15` 命中使留出包络覆盖从 `0/6` 跃升至 **`6/6`**、第二轮盲测 Agent 零提示原生复用新积木并达 `0.008%` makespan Regret；(2) **8K–502K 真实 Coding Agent 长上下文实机审计**（[V04_LONGCTX_AGENT_RESULTS.md](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md)，16 次运行 0 OOM，冷启动 Prefill APE `6.5%–14.0%`、500K/8K 扩展斜率误差 `2.57%`）；(3) 落地 `v0.4.1` 去厂商化长上下文与驱逐底座（`radix_prefix_cache@1` 含页级尾部驱逐 `evict_granularity="page"` 与混合循环状态延迟分叉检查点 `lazy_branch_checkpoint`、异步/阈值 `tiered_cache@1`、稀疏索引 `topk_select_budget`、`effective_kv_page_size`、`Q8_0` 与跨 `K` `spec_accept_level_factor`）并完成 **A/B/C 多会话 KV/SSM/Radix 驱逐前瞻盲测**（[V041_LONGCTX_EVICTION_RESULTS.md](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)）。经[外部标杆差距审计](../research/zh/SIMULATOR_SURVEY.md#gap-audit)，`v0.4.2` 已补齐单机/长上下文/卸载的 4 项半吸收结构机制，阶段 6 `v0.5b`（多机集群外推、在线迁移与容灾治理）底座、Tier-A 公开基准/真实 H800 Trace 三档精度对账（Prefill/Decode 标定外推 Wall 误差 `-1.16% / +2.15%`、8 阶段 MAPE `0.71% / 2.80%`）及 Tier-B 零提示盲测外部 Agent（`100.0 / 100.0`，`0.000%` Regret）亦已全部收口（同时保留多机物理集群实测、RTX 4070 Laptop 锁频微基准与长上下文 L1 NVTX 补测边界）。

详见[项目原理](INFERENCE_SIMULATION_PRINCIPLES.md)、[工作区指南](WORKSPACE.md)、[模型库规范](MODEL_LIBRARY.md)与[外部仿真器与开源引擎调研](../research/zh/SIMULATOR_SURVEY.md)。

## 二、研究阶段与演进方向

| 阶段 | 核心研究问题 | 判断依据与主要交付 | 状态 |
|---|---|---|---|
| **0 · 研究定位** | 哪些推理系统决策值得通过仿真研究？ | 证据边界、决策损失模型与设计原则 | 已完成 |
| **1 · 执行抽象与契约** | 不同框架和硬件能否共享时间、租约、带宽与可见性语义？ | v0.1 核心语义契约与最小反例矩阵 | 已完成 |
| **2 · 通用参考内核** | 争用、取消、原地覆写和在途速率重算能否严格一致？ | 可执行参考内核、双后端差分与确定性重放 | 已完成 |
| **3 · 多尺度建模与预测验证** | 对给定决策，最简单的可用模型是什么，何时失效？ | [算子复杂度对照、系统敏感性与独立留出](#sufficiency)，分别评价收益、选型损失和成本 | **已完成（带显式遗留边界）** |
| **4 · 设计空间探索与 Agent 自主建模** | 什么条件下值得开发某项优化？哪些局部需要细化？ | 原生约束搜索、方案排序与反转边界（`v0.3A`）；面向外部 Coding Agent 与工程师的确定性研究工具箱、迁移审计与区分探针规划（`v0.3B`） | **已完成（`v0.3A` + `v0.3B`）** |
| **5 · 跨架构迁移与长上下文/卸载底座** | 历史机制、反例与实测签名能否跨模型、跨引擎、跨上下文尺度降低适配成本？ | 同引擎跨模型迁移（`4/4` PASS）、两轮跨引擎 Strata + 盲测 Agent 揭晓、`v0.4.1` 分级 Radix 驱逐底座、500K 审计及 `v0.4.2` 单机 4 项残差机制收口均已完成 | **已完成（`v0.4`–`v0.4.2`，带显式实机复测边界）** |
| **6 · 集群外推、在线迁移与容灾验证** | 对多卡/多节点部署、在线扩缩容与故障容灾决策，单机已标定先验与分布式结构机制能支持哪些结论？ | 吸收 Llumnix 两阶段在线 KV 迁移、小包协议/发射偏斜与 EP 热点拖尾、混部压制→迁出二级闭环与 `xPyD` PD 路由，已完成 Tier-A 公开基准交叉核对与 Tier-B 零提示盲测外部 Agent 评估（[CLUSTER_AND_MIGRATION.md](CLUSTER_AND_MIGRATION.md) · [报告](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)） | **底座与 Tier-A/B 验证已完成（多机实机留待后续硬件补测）** |
| **7 · 交互审阅台与在线自举优化** | 标准积木稳定后如何降低人机审阅成本，并让 Agent 利用仿真闭环安全优化承载自身推理的基础设施？ | L2/L3 交互审阅工作台（`v0.6`）；带独立验收与安全回退闸门的在线自举优化 | 中长期研究 |

## 三、版本能力规划

| 版本 | 面向使用者的核心能力 | 对应研究阶段与状态 |
|---|---|---|
| **v0.1** | 在独立 Python 工作区用 7 层标准积木与 `@subsystem` 拼装单卡与多卡拓扑，支持微基准 CSV 标定回退、JSON 独立重放及 L1 观测导出（Perfetto / Mermaid / DOT / SVG） | 阶段 2–3 · **已完成** |
| **v0.2A · 解析性能预测** | 从算法工作量、实现路径和硬件资源预测未见形状及优化的成本变化（原生有理数 [subcore.py](../../infrarig/library/subcore.py) 与静态 SASS Scoreboard）。见[架构草案](ANALYTICAL_MODEL.md) | 阶段 3 · **已完成**（保留 4070 锁频复测边界） |
| **v0.2B · 实机对照与混合轨迹回放** | 提供 Chakra 风格的混合轨迹回放（非关注段锁实测、候选段换解析模型）与按作用域定位最早分歧能力（[hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)） | 阶段 3–4 · **已完成** |
| **v0.3A · 仿真器原生约束 DSE** | 脱离 Agent 可独立运行的双层原生 DSE（[CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)）：约束 Pareto、一致排除、Minimax-Regret 短名单、1D/2D 反转边界二分与瓶颈转移归因 | 阶段 4 · **已完成**（5090 D 3D 盲测 `5/5` 全过，Regret `0.000%`） |
| **v0.3B · Agent 自主研究工具箱** | 双层确定性研究工具箱、参数化不确定性分布包络（[uncertainty.py](../../infrarig/analysis/uncertainty.py)）与 `python -m infrarig.research` CLI（[MIGRATION_AND_REVIEW.md](MIGRATION_AND_REVIEW.md)） | 阶段 4 · **已完成**（多优化 `5/6`、跨模型迁移 `4/4` 全过） |
| **v0.4 / v0.4.1 · 跨引擎卸载与分级 Radix 驱逐** | CPU/GPU 混合 MoE 专家缓存（`expert_cache_op@1`）、主机锁页内存审计、分级 Radix 前缀树（`radix_prefix_cache@1` 含页级尾裁剪与混合 SSM 分叉懒检查点）、异步/阈值分层回写与稀疏索引选页建模 | 阶段 5 · **已完成**（两轮 Strata + 盲测 Agent、500K 审计与 A/B/C 驱逐盲测已揭晓） |
| **v0.4.2 · 单机与长上下文残差闭合** | 补齐外部调研识别的 4 项单机半吸收机制：多请求混合 Batch 注意力精确二次聚合（7 元组 `prefill_slices` / `balanced`）、准入 `watermark_pages` 与 `swap/recompute` 双抢占模式、`expert_cache_op` 跨步预热与需求/预取隔离、Sector 事务对齐放大/在途带宽封顶与 `GraphCaptureMemorySpec` 解析显存预算 | 阶段 5 收官 · **已完成** |
| **v0.5a · 单机混部与故障注入** | `ResourcePolicy`（`shared` / `fatpipe` / `nonlinear`）、`qos_controller@1` 延迟遥测闭环压制与 `fault_profile@1` 定时降级/断流/恢复 | 阶段 3–4 · **单机底座已完成**（活体 SGLang 验证通过） |
| **v0.5b · 多机集群外推、在线迁移与容灾** | [CLUSTER_AND_MIGRATION.md](CLUSTER_AND_MIGRATION.md)：Llumnix 两阶段 KV 在线迁移（`live_kv_migrator@1` + `migration_driver@1`）、小包协议跳变/发射偏斜/反向 ACK 与 EP 热点木桶效应、二级压制→迁出治理（`qos_escalation_controller@1`）及 `xPyD` PD 路由家族（`pd_router@1` / `pd_prefill_endpoint@1` / `pd_decode_endpoint@1`） | 阶段 6 · **底座与 Tier-A/B 离线及盲测验证已完成**（[报告](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)；严格区分单卡外推与多机实测） |
| **v0.5c · What-If 反事实沙盘与迭代优化推演** | [WHATIF_SANDBOX.md](WHATIF_SANDBOX.md)：双层纯标准库 `WhatIfSandbox` / `WhatIfLedger`（重叠感知关键路径净空、父子重叠吸收与流翻转崖、$k$ 路超加性协同、`CalibrationEnvelope` 外推漂移护栏与 `headroom` / `whatif-report` CLI） | 阶段 6 延伸 · **已完成**（[报告](../../experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md)：H800 Prefill/Decode 推演、5090 D 零重拟合回测 `13/13` & `0.000%` Regret、零提示外部 Agent `100.0/100.0`） |
| **v0.6+ · 交互工作台与自举优化** | L2 真仿对齐审阅台与 L3 拓扑参数联动调优；阶段 7 在线推理基础设施自举调优与安全回退 | 阶段 7 · 中长期演进 |

<a id="next-milestones"></a>

## 四、已收口子里程碑记录：单机残差闭合（`v0.4.2`）与集群容灾外推（`v0.5b`）

基于[外部仿真器与开源引擎差距审计](../research/zh/SIMULATOR_SURVEY.md#gap-audit)，以下两个阶段六个子里程碑均已完成代码落地与对应验证（严格保持 **`core/` 与 `assembly/` 零侵入、纯标准库精确有理数运行、零厂商/框架魔法常数** 三条底线）；剩余硬件补测项为多机物理集群实测、RTX 4070 Laptop 锁频微基准复测与长上下文 L1 NVTX 采样：

### 第一步：阶段 5 收官 · `v0.4.2` 单机、长上下文与卸载残差闭合（已完成）

在把单节点组件复制到 8–64 卡集群图之前，先消除阶段 3–5 实测中暴露的四处单节点结构性近似：

| 子里程碑 | 吸收的外部标杆机制 | 已落地模块与积木契约 | 验收判据 |
|---|---|---|---|
| **M4.2-1 · 多请求混合组批精确注意力与抢占完备化** | **Vidur** 多请求分块二次等效聚合（$\sum p_i^2$ 因果对守恒）与 `watermark` 准入保护；**vLLM / SGLang** Swap vs Recompute 双抢占 | `batching.py`（四个标准 batcher 增加可选 `watermark_pages`、`preemption_mode="recompute"\|"swap"` 及精确因果交互对汇总/等效分块项）+ `attention.py` | 单请求完全向后等价；多请求不同前缀混合 Prefill 消除二次项虚增；128K+ 显存打满场景下 `swap` 与 `recompute` 延迟数量级与租约守恒可精确区分（`Heap == SimPy`） |
| **M4.2-2 · 跨步专家缓存预热与需求/预取带宽隔离** | **gem5** `mshr_queue.cc`（`demandReserve` 前台保底）+ **FlexGen / Strata** 工作集跨步收敛 | `moe.py`（`expert_cache_op@1` 可选跨步驻留覆盖率状态演化、冷/热双相有效速率与前台需求保底权重）+ `library/research.py` 双相校准辅助 | 零硬编码复现未锁页冷启动 Chunk 向热态 Decode 的连续命中率/吞吐过渡，在历史 Strata R2 留出切片上闭合冷热阶段不对称误差并准确判别负优化预取边界 |
| **M4.2-3 · 事务粒度放大、在途带宽封顶与图捕获显存预算** | **GPGPU-Sim** 32B Sector 对齐放大 & `mshr_table` Little's Law 带宽封顶；**vLLM / SGLang** 设备图捕获池规划 | `arch.py`（`estimate_memory_budget()` 新增可选 `GraphCaptureMemorySpec`）+ 算子/传输层可选最小事务粒度对齐与在途延迟带宽积封顶辅助推导 | 端到端显存预算无需手工拍常数即可覆盖多档位 Graph Capture 预留；小行数 MoE Tile 与浅队列 DMA 带宽折损由物理参数可解释推导；附带完成长上下文 L1 基座/斜率与锁频微基准复核 |

### 第二步：阶段 6 主攻 · `v0.5b` 多机集群外推、在线迁移与容灾治理（已完成底座与 Tier-A/B 验证）

在稳固的 `v0.4.2` 单节点与 `v0.5a` 混部底座上，补齐分布式推理与容灾最关键的通信偏斜、在线状态迁移与二级控制闭环：

| 子里程碑 | 吸收的外部标杆机制 | 已新增/扩展积木与模块 | 验收判据 |
|---|---|---|---|
| **M5b-1 · 小包协议阶跃、多卡同步偏斜与 EP 热点木桶效应** | **SimGrid** SMPI/LV08（Eager→Rendezvous 时延阶跃 + 反向 ACK 交叉流）+ **Vidur** 多卡发射同步偏斜 + **ASTRA-sim** 跨维/热点放大 | `collective.py` / `comm_ops.py` / `hier_collective.py`（支持分段协议时延阶跃、反向交叉流占比、多 rank 同步偏斜项与 `routing_skew` Straggler 热点卡流量/计算放大） | 单 rank 与零偏斜默认完全向后兼容；可定量复现小 Batch Decode MoE All-to-All 受限于启动时延/多卡偏斜、大 Batch Prefill 受限于跨机带宽与热点专家卡拖尾的瓶颈转移 |
| **M5b-2 · Llumnix 式两阶段在线 KV 迁移（`live_kv_migrator@1`）** | **Llumnix** 在线负载均衡与故障前切流（Stage 1 并发迭代 Pre-copy + Stage 2 末轮 Stop-and-copy 冻结） | 新增标准积木 `live_kv_migrator@1`（基于 `Borrow(READ)` + 共享网卡 `Flow` + 目标池 `Allocate` / 源池 `Retire`，支持辅助循环状态槽同步与超时安全回退） | 严格验证迁移期间源端 Decode 不中断、共享网卡带宽动态争用、末轮 Stop-and-copy 精确体现为单步 TPOT 毛刺、目标池满或断网时零泄漏回退源端继续执行（构造最小反例测试集） |
| **M5b-3 · 混部压制→迁出二级治理与集群级约束 DSE** | **Alibaba Koordinator** 持续违约升级驱逐/迁出 + InfraRig `v0.3A/B` 约束 DSE 与 VoI 探针规划 | `cluster_control.py`（`qos_controller@1` 可选持续违约升级触发端口）+ 集群级基准工作区（覆盖 **PD 实例配比 × TP/EP 并行度 × 突发/潮汐在线切流 × 链路降级/实例重启**） | 输出可重放的集群约束 Pareto 前沿、反转边界与最小补测探针清单；开展新一轮**零提示外部盲测 Coding Agent** 集群选型评估；在获得真实多机硬件前明确标注为「单机实测标定 + 多机解析外推」 |

---

<a id="open-issues"></a>

## 五、待解决问题与影响决策的边界场景

基于近期 RTX 5090 D 超长上下文并发 7 组真机实测与盲测 Agent 揭盲复盘（[实测报告](../../experiments/qwen/LONGCTX_ADVISOR_LIVE_REPORT.md) · [不变量消融](../../experiments/qwen/LONGCTX_INVARIANTS_ABLATION.md) · [盲测报告](../../experiments/qwen/LONGCTX_BLIND_AGENT_WHATIF.md)），当前模型在**零溢页安全配置选型与冷态风险分级**上已达到保序可用（7/7 风险分级全中、峰值显存 MAPE `0.75%`、总耗时 MAPE `6.54%`），但以下 **3 项未闭合误差** 与硬件补测项仍显式保留在待解决清单中：

| 待解决问题 | 当前观测误差与根因 | 何时开始影响决策（失效边界） | 后续处理方向 |
|---|---|---|---|
| **1. 并发 `cap=2/4` 下中间请求 TPOT 偏高** | 平均 TPOT 预测偏高 `+68% ~ +128%`；逐请求拆解显示收尾请求误差仅 `-0.1 ~ -0.3 ms`，误差集中在中间被非混合 `prefill_first` 批处理整块按住等待的请求（`+15 ~ +22 ms` 假停顿），总 GPU 工作量不变故整轮耗时仍精确 | **硬性 P99 TPOT / ITL SLA 准入判定**（例如要求每个并发请求 TPOT ≤ 10 ms）或基于单请求延迟计算 Goodput 时，会误杀可行的并发配置 | 核查 SGLang / vLLM 上游 chunked-prefill 跨请求交错调度策略，在 `batching.py` 补齐更贴近实机的 decode 抢占/交错原语并重新验证并发 TPOT |
| **2. 未做算子单流标定时的底偏** | 仅靠默认效率先验时，4 组零溢页配置呈现一致的 `-6.0% ~ -7.2%` 底偏（极差仅 `1.21` 个百分点，加速比仍准确重合） | 比较**瓶颈类型完全不同**的候选方案时（例如一个受 MoE 算力限制、另一个受稀疏注意力或 PCIe H2D 带宽限制），底偏不再是统一乘性常数，可能导致排序偏移 | 在目标机工作流中通过 `CalibrationStore` 接入单层算子与主机入口标定锚点（保持架构层零硬编码默认） |
| **3. 超软水位稳态溢页残余拖尾** | `MemorySpillRegime` 默认 `f_steady=0` 可准确预测冷启动首轮悬崖（`W0` 与 `f_cold` 5/5 严格同序），但会低估超水位配置在预热后的稳态残余拖尾（例如 `524K` 上下文稳态低估 `-13.2%`） | 用户明确允许超显存运行，且需要在**两个同属 `TRANSIENT_SPILL` 红线区的配置之间**精确对比稳态耗时谁更快时 | 在运行时引入可测的稳态保留系数（`steady_retention_bps`）并区分冷启动抖动与稳态分页拖尾（不作为默认常数写死进内核） |
| **4. 物理硬件补测边界** | 多机集群实测、RTX 4070 Laptop 锁频 `V2-new-shapes` 复测与长上下文 L1 NVTX 细粒度采样 | 声称跨机物理集群实测精度或消除 4070 升频混杂时 | 待具备对应硬件窗口后按既有冻结协议补测 |

## 六、历史对照与已完成验证汇总

<a id="first-trial"></a>

### 历史对照案例与归档

早期“单次实测预算首选”对照使用外部回调辅助接口 [first_trial.py](../archive/FIRST_TRIAL.md)（不耦合仿真内核，为保持历史冻结哈希不变而保留）；面向工作区与 Model JSON 的完整约束 DSE 能力已由 [CONSTRAINED_DSE.md](CONSTRAINED_DSE.md) 交付。

- **Strata 专家预取与 Grouped GEMM V3**：首轮 Strata 对照中两种模型均弃权，两个实测状态均无唯一赢家；Grouped GEMM 向量化 V3 两负载触发波动上限。[Strata 协议](../../experiments/strata/FIRST_TRIAL_PROTOCOL.md) · [Strata 结果](../../experiments/strata/FIRST_TRIAL_RESULTS.md) · [V3 协议](../../experiments/grouped/V3_PROTOCOL.md) · [V3 结果](../../experiments/grouped/V3_RESULTS.md)

<a id="evoengine-case"></a>

- **EvoEngine／Qwen4 双长度桶（已归档）**：冻结后实测中，InfraRig 首选的 1536-token 预捕获三组均胜过按净忙时排序首选的 1024-token 按需捕获，平均 TTFT 的配对改善中位数为 **20.88%**（低于冻结区间 **30.67%～35.74%**）。本案例作为可重放的排序和收益误差回归保留。[冻结协议](../../experiments/evoengine/QWEN_CAMPAIGN_PROTOCOL.md) · [实测结果](../../experiments/evoengine/QWEN_CAMPAIGN_RESULTS.md)

<a id="sufficiency"></a>

### 阶段 3–5 验证汇总 · 给定决策的模型充分性、DSE 与跨架构迁移

研究二定位影响服务排序的误差与主机背压，研究一验证能区分实现的最小算子物理机制（Sub-core CTA 屏障隐藏与静态 SASS Scoreboard），研究三通过独立留出盲测检验算子、服务与混部决策的泛化边界。完整消融与离线复算入口见 [SUFFICIENCY.md](../research/zh/SUFFICIENCY.md) 与 [留出清单](../../experiments/validation/holdout_manifest.json)：

1. **算子未见形状盲测（`V2-new-shapes`，RTX 4070 Laptop）**：稳定性（rel MAD `0.357%`）、方向（`4/4 = 100%`）、3% 筛选集损失（`0.00%`）与求解时间均达标；中心 6 点 MAPE 为 **`27.79%`**（高于 `20%` 门限，事后诊断发现 mid-run SM `1980→2475 MHz` 升频）且跨情景共识弃权，归入 `M4.2-3` 锁频复测项。[协议](../../experiments/grouped/V2_SHAPES_PROTOCOL.md) · [报告](../../experiments/grouped/V2_SHAPES_RESULTS.md)
2. **`8192` 单步根因隔离与 `v0.2B` 混合轨迹回放（RTX 5090 D，PASS）**：4 份 `nsys 2026.1.3` 轨迹实现 `0` 跨时钟域违例，`2×2` 因果干预证实 `+532.8 ms` 根因为 **Windows WDDM/WSL2 隐性显存溢页/驻留驱逐**（释放 `2.28 GiB` 使 `8192` 快 `-920.4 ms`；零拟合溢出项解释 **`111.1%`** 残差）；最小 `v0.2B` 工具 [hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py) 通过 `Heap/SimPy` 双后端与误差守恒验证。[诊断](../research/zh/PREFILL_8192_DIAGNOSIS.md)
3. **服务与混部事前留出盲测（RTX 5090 D，双案例已揭晓）**：`service-mixed-cold`（`strict_0.89` `3/3` 排序、`0.0%` Regret；`central_0.90` MAPE `16.65%`；跨情景一致排除 `8192`，[报告](../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md)）与 `coloc-qos-unseen`（`central`/`pessimistic` 联合 SLO **`100% (6/6)`** 且 `0.0%` Regret 命中 `h9.5_s6500`，`h9.5` vs `h11.0` 锁低悬崖 `3/3` 复现，[报告](../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)）。
4. **原生 DSE、跨模型/跨引擎迁移、500K 长上下文驱逐与多机集群外推**：阶段 4 `v0.3A`（[协议](../../experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md) · [报告](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)）与 `v0.3B`（[架构契约](MIGRATION_AND_REVIEW.md) · [多优化报告](../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md) · [同引擎跨模型迁移报告](../../experiments/qwen/V03B_MIGRATION_RESULTS.md)），阶段 5 两轮 Strata + 盲测 Agent 揭晓（[首轮](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [第二轮](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)）、8K–502K 长上下文审计（[报告](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md)）与多会话驱逐前瞻盲测（[报告](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)），以及阶段 6 `v0.5b` 多机集群/迁移/PD 路由底座（[CLUSTER_AND_MIGRATION.md](CLUSTER_AND_MIGRATION.md) · [验证报告](../../experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)，含 DeepSeek H800 Trace 三档精度对账与零提示盲测外部 Agent `100.0/100.0`）均已收口，标准目录共 **62** 个版本化积木。

<a id="predictive-track"></a>

### 持续验收准则

| 方向 | 如何判断取得进展 |
|---|---|
| v0.2A / v0.4.2 | 先冻结输入、模型、候选预测与计算预算。针对独立留出的形状、实现、混合组批或卸载状态，与粗模型基线比较延迟误差、收益方向、瓶颈和单设计点仿真时间。无法取得实测时保留待验证状态 |
| v0.2B | 同一观测可重建计时口径，能复核最早分歧和竞争解释。保留原始异常，修正后另取留出条件评分 |
| v0.3A · 约束 DSE | 在相同质量、服务约束、负载和实测预算下，与预先声明的简单规则或随机基线比较，报告一致排除、Minimax-Regret 短名单、候选缩减率、反转边界与验证成本 |
| v0.3B / v0.5b | 在相同证据与预算下，对比参考工作区与零提示外部 Agent，检验工具箱与标准积木是否降低建模或补测成本、保持决策质量，并明确区分已实测范围与集群外推假设 |

<a id="t4-t6"></a>

### v0.2A 首轮记录与原定验收目标

[T0–T3](ANALYTICAL_MODEL.md#reference) 之后已接入分组计划，完成 T5 回溯和 T6 首轮 V2 揭晓。[实测与复核入口](../research/zh/T4_T6_RESULTS.md)和[事后诊断](../research/zh/T6_DIAGNOSIS.md)区分执行、测量与模型误差（含早期可选 TileSight 后端的复用边界评估）。下表记录原定顺序，后续任务以[近期执行规划](#next-milestones)为准。

| 阶段 | 研发内容 | 完成依据 |
|---|---|---|
| T4 启动 | 核对历史测量，划出 T6 未见候选 | 记录已知集、留出边界与禁止用于开发的结果。此时只划分数据，在揭晓前另行冻结预测 |
| T4A · dev2 | [G1–G5 可表达性验证](ANALYTICAL_MODEL.md#t4-t5) | 逐项给出原生或可选后端复用、适配或未支持的证据。先验证权重身份和访问顺序，再决定是否补充缓存模型 |
| T4B/C · dev3 | Matmul 与 GroupedMatmul 跨后端替换，接入已有 EP 工作区，增加合成 NPU 对照 | 有限形状先物化重放，检查拓扑、精度、有效工作、分组释放和唯一计费。按需生成新形状另验重放。合成设备只检验可移植性 |
| T5A/B · dev4 | 从源码还原 Exact-V 与 FP4 PV 的融合、量化和流水 | 分开列出节省的工作和新增的重排、Scale、量化、多分量 MMA 及驻留代价 |
| T5C · dev5 | 已知负优化回溯 | B0–B3 消融分别报告算子和服务误差、收益方向、反转条件与未决解释。已知结果仅作回归 |
| T6 · dev6 | [冻结、独立实测与评分](ANALYTICAL_MODEL.md#blind-test) | 优先未见 Grouped GEMM 映射与路由，再验证 Qwen4 分块 × 并发，Strata 调序作迁移对照。与固定效率基线比较误差、排序、选型损失、覆盖率和仿真开销。无独立实测则待验证 |

按[模型库证据规范](MODEL_LIBRARY.md#prediction-evidence)分别报告纯解析、目标零标定和已标定路径。实际留出对象决定验证等级：

- **Exact-V 与 FP4 PV（已知回归）**。用该案例检查重排、量化与额外计算的影响。新盲测另选未见实现。
- **Prefill 分块 1024–8192 与超长上下文 8K–512K**。算子形状、发射摊销、分级 Radix 驱逐、显存工作区与队列等待如何共同改变推荐？
- **DFlash 块长与并发配比**。在不同接受长度分布和状态容量下，投机解码何时改善满足服务目标的 Goodput？

Strata 专家预取与多节点 MoE 作为结构不同的迁移与集群外推检验。已知单卡案例的拟合精度不能直接代表跨硬件或多机预测能力。

## 七、可视化与人机交互演进（L1 / L2 / L3）

以下 L1–L3 只表示可视化能力。命令行和 Python 工作区始终独立运行仿真与搜索。在 `v0.4.2` 与 `v0.5b` 标准积木契约完全稳定前，继续依托零前端依赖的 L1 标准导出，暂缓 L2/L3 Web 前端开发与阶段 7 在线自举，避免组件参数演进期的双端同步负担。

| 层次 | 交付能力 | 目标版本 | 设计原则 |
|---|---|---|---|
| **L1 · 标准观测导出与静态出图** | 导出 Perfetto / Chrome Trace JSON（含因果连线、`Visibility` 瞬时事件与按 `scope` 分组的泳道）、分层 Mermaid / DOT 拓扑图（支持 `@subsystem` 折叠与共享物理资源显示）与纯 SVG 时间线 | **v0.1（已内置）** | 零前端依赖，复用工程师熟悉的 Perfetto / Graphviz 工作流 |
| **L2 · 只读交互工作台与人机审阅台** | 本地轻量 Web 查看器：支持按 `@subsystem` 钻取框图、共享资源高亮、拓扑与 Trace 时间线联动；真仿 Trace 对比定位最早偏差；展示模型结构 Diff、竞争假设对比与补测审批 | v0.6 | 面向真仿对齐与决策审核，清晰揭示改了哪块子系统、依据何种证据 |
| **L3 · What-If 推演与图形化编排** | 支持直接在子系统框图上调整硬件/负载参数、切换局部建模粒度并即时重跑；在标准库稳定后以独立前端层支持拓扑辅助检视与 Python 工作区双向同步 | v0.6+ | 对大规模参数化拓扑坚持“代码/Agent 生成骨架、画布辅助检视与局部调优” |

## 八、贯穿各版的研究与工程准则

- **优先吸收成熟系统结构不变量**：遇到新瓶颈先按[外部仿真器与开源引擎调研](../research/zh/SIMULATOR_SURVEY.md)核查上游实现，抽离去厂商化、可证伪的精确有理数机制，拒绝凑经验常数或强耦合外部黑盒库。
- **全链路可追溯**：模型与报告须追溯到组件版本、硬件/软件配置、负载与故障条件、计时口径、标定来源及事件关联方式。
- **观测、假设、校准与验证分离**：原始观测切片、结构假设、校准拟合与留出评分严格隔离；保留竞争假设、反例与互相抵消的分项误差。
- **契约驱动演进**：遵循“契约定义 → 参考实现 → 独立证据 → 契约修订”的闭环；每项语义或结构变更都必须通过跨组件、双后端（`Heap == SimPy`）与反例回归验证。
