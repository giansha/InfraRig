<div align="center">

中文 | [English](../en/ROADMAP.md)

</div>

# InfraRig 研究与开发路线

InfraRig 让工程师在采购硬件、实现优化或部署服务前，用硬件规格、算法、实现假设和预期负载构建白盒模型，探索设计空间（DSE）。有实机后，可沿同一模型对齐轨迹、解释偏差并检验优化。两条路线都覆盖稳态服务与请求突发、多轮闭环、长短请求混跑、链路降级和故障恢复。

> **版本号是规划建议。** v0.1 描述现有基础。后续版本按可验证的能力划分，A、B 是可以并行推进的工作方向，分别验收。预测路线可在没有目标机、标定数据或 Agent 的条件下独立推进。

## 一、当前能力（0.2.0.dev6）

InfraRig 当前已具备完整的参考内核、7 层可组合标准库与用户工作区编译流水线：

- **确定性内核与双后端验证**：基于 [v0.1 核心契约](ARCHITECTURE_V01.md) 实现 `HeapScheduler` 与 `SimPyScheduler` 双后端等价调度、精确有理数速率求解（含 `Flow.max_rate` 单流封顶及 SimGrid 风格的 `ResourcePolicy`：`shared` / `fatpipe` / `nonlinear` 动态并发折损）、容量租约仲裁与延迟视图，通过 [C1–C9 最小反例](../../tests/integration/test_minimal_counterexamples.py) 与 [C10–C11 共享策略反例](../../tests/core/test_rate_policies.py) 验证。
- **7 层标准化模型目录**：[infrarig/library](../../infrarig/library) 提供 **56** 个版本化标准积木（含 `command_ring_buffer@1`、`hier_collective@1`、`qos_controller@1`、`fault_profile@1`、`expert_cache_op@1`、`batch_fork@1`、`spec_batcher@1`、`radix_prefix_cache@1`）与 **7** 个构图/硬件模板（覆盖 `operator`、`execution`、`device`、`comm`、`cluster`、`workload` 六大结构层级与 `node` 模板），另提供 `v0.2A` 子核屏障解析提供者（[subcore.py](../../infrarig/library/subcore.py)），全部支持 `python -m infrarig.library` 机器可读查询与 `--layer` 检索。
- **第一性原理算子、异构硬件与微基准标定**：支持去厂商化的异构硬件抽象（`DeviceSpec`：`GPU` / `NPU` / `TPU` 及混部 `NodeSpec`）、可扩展量化策略（`DType` / `QuantPolicy.from_hf_config()`）、架构推导（`ModelArch` 含解耦 `moe_layers` / `dense_ffn_layers` 与 `moe_latent_size` 隐空间 MoE、`derive_layer_params()`、`EfficiencySpec.roofline()`、全栈显存与主机锁页内存审计 `estimate_memory_budget()`）以及可复用的单层算子微基准标定存储与生成工具（`CalibrationStore` / `build_bench_plan` / `run_microbench`）。
- **独立工作区与零代码导出**：工程师和 Agent 可在独立 Python 文件中使用 `Workspace`、`@subsystem` 与 `refine` / `expand` 混配粗细粒度拓扑并保留 `metadata.hierarchy`；编译产物可通过 `python -m infrarig <model.json>` 脱离原代码重放，并导出 Perfetto Trace JSON、可折叠分层 Mermaid / DOT 拓扑图与纯 SVG 泳道图（L1 可视化基础）。

- **解析性能预测、混合轨迹回放、原生约束 DSE 与确定性研究工具箱**：`v0.2A` 提供子核屏障解析提供者（[subcore.py](../../infrarig/library/subcore.py)）与静态 SASS Scoreboard 摘要；`v0.2B` 提供 Chakra 风格的混合轨迹回放与最早分歧定位（[hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)）；`v0.3A` 提供脱离 Agent 可独立运行的双层原生约束 DSE（[ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)），支持约束 Pareto 前沿、一致排除、Minimax-Regret 短名单、1D/2D 反转边界二分扫描与多阶段瓶颈转移归因；`v0.3B` 提供面向外部 Coding Agent 与工程师的双层确定性研究工具箱、参数化概率分布无先验敏感性报告（[uncertainty.py](../../infrarig/analysis/uncertainty.py)）、第一性原理草稿显存预算（`DraftMemorySpec`）与 `python -m infrarig.research` CLI（[ARCHITECTURE_V03B.md](ARCHITECTURE_V03B.md)）。

**当前已验证范围与边界。** 阶段 3 的算子未见形状、WDDM 显存溢页根因隔离、混合冷前缀服务与活体混部 QoS 盲测均已完成揭晓（见 [SUFFICIENCY.md#phase3-gates](../research/zh/SUFFICIENCY.md#phase3-gates)）；阶段 4 的 `v0.3A`（`5/5` 全过）与 `v0.3B`（多优化方案 6 变体 `5/6` 通过；同引擎 `llama.cpp` 跨模型迁移 `Qwen3.8-27B → DeepSeek-R1-32B` **`4/4` 出口闸门全过**，显存 MAPE `1.47%`、单探针后 makespan/TPOT MAPE `4.61% / 3.47%`、`K=2` Regret `0.263% / 0.000%`）均已收口。阶段 5 `v0.4` / `v0.4.1` 已完成四轮实机验证与两轮底座升级：(1) 两轮 RTX 5090 D Windows Strata 跨引擎混合 MoE + 零提示盲测外部 Agent 双轨前瞻揭晓（[首轮报告](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [第二轮报告](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)），主机锁页审计 `15/15` 命中使留出包络覆盖从 `0/6` 跃升至 **`6/6`**、第二轮盲测 Agent 零提示原生复用全部新积木并达 `0.008%` makespan Regret；(2) **8K–502K 真实 Coding Agent 长上下文实机审计**（[V04_LONGCTX_AGENT_RESULTS.md](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md)，16 次运行 0 OOM，冷启动 Prefill APE `6.5%–14.0%`、500K/8K 扩展斜率误差 `2.57%`，定位 Turn-2 HiCache `write_through` `6,080 B/tok`、压缩 QSA `page_size=64` 与 QSA 斜率差距）；(3) 落地 `v0.4.1` 去厂商化长上下文与驱逐底座（`radix_prefix_cache@1` 含页级尾部驱逐 `evict_granularity="page"` 与混合循环状态延迟分叉检查点 `lazy_branch_checkpoint`、异步/阈值 `tiered_cache@1`、稀疏索引 `topk_select_budget`、`effective_kv_page_size`、`Q8_0` 与跨 `K` `spec_accept_level_factor`）并完成 **A/B/C 多会话 KV/SSM/Radix 驱逐前瞻盲测**（[V041_LONGCTX_EVICTION_RESULTS.md](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)，35 次实机请求清晰证伪 `H_wt_min1`、`H_ssm_hard_evict` 与旧平铺缓存 `7,152%` APE，揭示混合 SSM 分叉 #2 懒检查点与 PCIe Gen5 误差抵消）。已披露的未验证边界包括：RTX 4070 Laptop 锁频算子精度复核（`V2-new-shapes` 中心 MAPE `27.79%`）、`expert_cache_op` 跨块状态与双相校准、L1 命中基座/斜率精细标定与 NVTX 带宽实测，以及真实多卡 NVLink / 多机 InfiniBand 与跨机故障切流。下一阶段进入 **阶段 6（`v0.5b` 多机集群外推与在线迁移）**。

详见[项目原理](INFERENCE_SIMULATION_PRINCIPLES.md)、[工作区指南](WORKSPACE.md)与[模型库规范](MODEL_LIBRARY.md)。

## 二、研究阶段与演进方向

| 阶段 | 核心研究问题 | 判断依据与主要交付 | 状态 |
|---|---|---|---|
| **0 · 研究定位** | 哪些推理系统决策值得通过仿真研究？ | 证据边界、决策损失模型与设计原则 | 已完成 |
| **1 · 执行抽象与契约** | 不同框架和硬件能否共享时间、租约、带宽与可见性语义？ | v0.1 核心语义契约与最小反例矩阵 | 已完成 |
| **2 · 通用参考内核** | 争用、取消、原地覆写和在途速率重算能否严格一致？ | 可执行参考内核、双后端差分与确定性重放 | 已完成 |
| **3 · 多尺度建模与预测验证** | 对给定决策，最简单的可用模型是什么，何时失效？ | [算子复杂度对照、系统敏感性与独立留出](#sufficiency)，分别评价收益、选型损失和成本 | **已完成（带显式遗留边界）** |
| **4 · 设计空间探索与 Agent 自主建模** | 什么条件下值得开发某项优化？哪些局部需要细化？ | 可独立运行的约束搜索、方案排序与反转边界（`v0.3A` 已完成）；面向外部 Coding Agent 与工程师的确定性研究工具箱、迁移审计与区分探针规划（`v0.3B` 已完成，含诚实边界记录） | **已完成（`v0.3A` + `v0.3B`）** |
| **5 · 跨架构知识迁移** | 历史模型的机制、反例与实测签名能否降低新系统适配成本？ | 同引擎 `llama.cpp` 跨模型迁移（`4/4` PASS）、两轮跨引擎 Strata + 盲测外部 Agent 揭晓（留出包络 `0/6 → 6/6`）、8K–502K 长上下文 Agent 审计、`v0.4.1` 通用分级 Radix 驱逐底座及 A/B/C 多会话驱逐前瞻盲测已完成 | **已完成核心验证（带显式遗留边界）** |
| **6 · 集群外推与容灾验证** | 对异构集群的部署和容灾决策，纯解析、跨系统先验与局部标定各能支持哪些结论？ | 比较突发与潮汐负载、故障降级与切流恢复，检验反转边界与最小补测方案 | 规划中 |
| **7 · 自举优化** | Agent 能否利用仿真闭环持续优化承载自身推理的服务基础设施？ | 独立验收与安全回退，计入端到端推理与切换成本 | 长期研究 |

## 三、版本能力规划

| 版本 | 面向使用者的核心能力 | 对应研究阶段 |
|---|---|---|
| **v0.1** | 在独立 Python 工作区用 7 层标准积木与 `@subsystem` 拼装单卡与多卡拓扑（算子流水线、MoE EP、PD 分离、连续组批、分层缓存、投机解码与突发/闭环负载），支持微基准 CSV 标定回退、JSON 独立重放及 L1 观测导出（Perfetto / Mermaid / DOT / SVG） | 阶段 2–3 |
| **v0.2A · 解析性能预测** | 从算法工作量、实现路径和硬件资源预测未见形状及优化的成本变化。按决策敏感性混用不同保真度，显式报告假设、适用范围与仿真开销。见[架构草案](ARCHITECTURE_V02A.md)与[验收矩阵](ARCHITECTURE_V02A.md#acceptance) | 阶段 3 · [首轮结果](../research/zh/T4_T6_RESULTS.md) |
| **v0.2B · 实机对照与混合轨迹回放** | 导入 Profile 与 Trace，提供 Chakra 风格的混合轨迹回放（非关注段锁实测、候选段换解析模型）与按作用域定位最早分歧能力，区分结构、参数、计量口径和运行状态变化，打通算子与服务两线衔接 | **最小核心已完成**（[hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)），阶段 4 继续服务 Agent 归因 |
| **v0.3A · 仿真器原生约束 DSE** | 脱离 Agent 可独立运行的双层原生 DSE（详见 [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)）：`infrarig/analysis/dse.py`（纯约束 Pareto、一致排除、Minimax-Regret 短名单与 1D/2D 反转边界二分扫描）+ `infrarig/library/dse.py`（直接驱动 `Workspace`/`Model` 重放、`model_sha256` 缓存、瓶颈转移归因与粗到细两阶段筛选）。历史 [first_trial.py](../archive/FIRST_TRIAL.md) 仅作外部回调兼容保留 | **已完成并通过实机前瞻盲测**（RTX 5090 D 12 候选 3D 空间 `5/5` 闸门全过，Regret `0.000%`、缩减 `83.33%`、MAPE `2.563%`） |
| **v0.3B · Agent 自主研究工具箱** | 建在 `v0.3A` 与 `v0.2B` 之上的双层确定性工具箱与 CLI（[ARCHITECTURE_V03B.md](ARCHITECTURE_V03B.md)）：`infrarig/analysis/research.py`（`model_diff` 6 类风险体检、竞争假设证伪、VoI 探针排序、6 闸门审阅报告与 L1 Markdown/SVG）+ `infrarig/library/research.py`（`ModelProfile`、四级算子迁移与负迁移审计、异构多方案 `run_research_study`）+ `python -m infrarig.research` | **已完成并完成离线 + RTX 5090 D 活体揭晓**（离线探针缩减 `33.3%`、负迁移与 Diff 召回 `100%`；5090 D 6 变体揭晓 `5/6` 通过，makespan/TPOT `K=2` Regret `0.000%`、Gate 2 诚实触发 `all_falsified`） |
| **v0.4** | 跨架构复用结构、先验、反例和失效条件，验证迁移收益及负迁移成本。提供图形化拓扑编辑与工作区双向同步 | 阶段 5 |
| **v0.5a · 单机混部与故障注入** | `ResourcePolicy`（`shared` / `fatpipe` / `nonlinear`）、`qos_controller@1` 延迟遥测闭环压制与 `fault_profile@1` 定时降级/断流/恢复，已在 RTX 5090 D 活体 SGLang 上完成闭环实测验证，可直接服务阶段 3–4 的单机混部 DSE | **单卡底座已完成**（服务阶段 3–4） |
| **v0.5b · 多机集群外推与在线迁移** | 推演多卡 NVLink + 多机 InfiniBand 的 `hier_collective@1`、PD 配比、EP 负载均衡、实例重启与 Llumnix 两阶段 KV 在线迁移（Pre-copy + Stop-and-copy）。对照目标零标定与局部标定的稳健推荐及补测建议 | 阶段 6（待多机实测验证） |
| **后续版本** | 探索承载 Agent 的在线推理系统自举优化、跨版本状态延续与安全回退 | 阶段 7 |

<a id="first-trial"></a>

### 历史对照案例与归档

早期“单次实测预算首选”对照使用外部回调辅助接口 [first_trial.py](../archive/FIRST_TRIAL.md)（不耦合仿真内核，为保持历史冻结哈希不变而保留）；面向工作区与 Model JSON 的完整约束 DSE 能力已由 [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md) 交付。

- **Strata 专家预取与 Grouped GEMM V3**：首轮 Strata 对照中两种模型均弃权，两个实测状态均无唯一赢家；Grouped GEMM 向量化 V3 两负载触发波动上限。[Strata 协议](../../experiments/strata/FIRST_TRIAL_PROTOCOL.md) · [Strata 结果](../../experiments/strata/FIRST_TRIAL_RESULTS.md) · [V3 协议](../../experiments/grouped/V3_PROTOCOL.md) · [V3 结果](../../experiments/grouped/V3_RESULTS.md)

<a id="evoengine-case"></a>

- **EvoEngine／Qwen4 双长度桶（已归档）**：冻结后实测中，InfraRig 首选的 1536-token 预捕获三组均胜过按净忙时排序首选的 1024-token 按需捕获，平均 TTFT 的配对改善中位数为 **20.88%**（低于冻结区间 **30.67%～35.74%**）。本案例作为可重放的排序和收益误差回归保留。[冻结协议](../../experiments/evoengine/QWEN_CAMPAIGN_PROTOCOL.md) · [实测结果](../../experiments/evoengine/QWEN_CAMPAIGN_RESULTS.md)

<a id="sufficiency"></a>

### 阶段 3 验证汇总 · 给定决策的模型充分性研究

研究二定位影响服务排序的误差与主机背压，研究一验证能区分实现的最小算子物理机制（Sub-core CTA 屏障隐藏与静态 SASS Scoreboard），研究三通过独立留出盲测检验算子、服务与混部决策的泛化边界。完整消融与离线复算入口见 [SUFFICIENCY.md](../research/zh/SUFFICIENCY.md) 与 [留出清单](../../experiments/validation/holdout_manifest.json)：

1. **算子未见形状盲测（`V2-new-shapes`，RTX 4070 Laptop）**：稳定性（rel MAD `0.357%`）、方向（`4/4 = 100%`）、3% 筛选集损失（`0.00%`）与求解时间均达标；中心 6 点 MAPE 为 **`27.79%`**（高于 `20%` 门限，事后诊断发现 mid-run SM `1980→2475 MHz` 升频）且跨情景共识弃权，保留为锁频复测遗留项。[协议](../../experiments/grouped/V2_SHAPES_PROTOCOL.md) · [报告](../../experiments/grouped/V2_SHAPES_RESULTS.md)
2. **`8192` 单步根因隔离与 `v0.2B` 混合轨迹回放（RTX 5090 D，PASS）**：4 份 `nsys 2026.1.3` 轨迹实现 `0` 跨时钟域违例，`2×2` 因果干预证实 `+532.8 ms` 根因为 **Windows WDDM/WSL2 隐性显存溢页/驻留驱逐**（释放 `2.28 GiB` 使 `8192` 快 `-920.4 ms`；零拟合溢出项解释 **`111.1%`** 残差）；最小 `v0.2B` 工具 [hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py) 通过 `Heap/SimPy` 双后端与误差守恒验证。[诊断](../research/zh/PREFILL_8192_DIAGNOSIS.md)
3. **服务与混部事前留出盲测（RTX 5090 D，双案例已揭晓）**：`service-mixed-cold`（`strict_0.89` `3/3` 排序、`0.0%` Regret；`central_0.90` MAPE `16.65%`；跨情景一致排除 `8192`，[报告](../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md)）与 `coloc-qos-unseen`（`central`/`pessimistic` 联合 SLO **`100% (6/6)`** 且 `0.0%` Regret 命中 `h9.5_s6500`，`h9.5` vs `h11.0` 锁低悬崖 `3/3` 复现，[报告](../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)）。

在此基础上，阶段 4 的 `v0.3A`（[协议](../../experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md) · [报告](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)）与 `v0.3B`（[架构契约](ARCHITECTURE_V03B.md) · [多优化报告](../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md) · [同引擎跨模型迁移报告](../../experiments/qwen/V03B_MIGRATION_RESULTS.md)）以及阶段 5 的 `v0.4` / `v0.4.1` 跨引擎 Strata 双轨揭晓（[首轮](../../experiments/strata/V04_STRATA_MIGRATION_RESULTS.md) · [第二轮](../../experiments/strata/V04_R2_STRATA_UNSEEN_RESULTS.md)）、8K–502K 长上下文审计（[报告](../../experiments/qwen/V04_LONGCTX_AGENT_RESULTS.md)）与多会话驱逐前瞻盲测（[报告](../../experiments/qwen/V041_LONGCTX_EVICTION_RESULTS.md)）均已完成，目录已扩展至 **56** 个标准积木，后续在保持 DES 契约稳定的前提下推进 **`v0.5b`（多机集群外推与在线迁移）**，同时保持未验证边界透明。

<a id="predictive-track"></a>

### 近期验收与研究案例

| 方向 | 如何判断取得进展 |
|---|---|
| v0.2A | 先冻结输入、模型、候选预测与计算预算。针对独立留出的形状和实现，与固定效率基线比较延迟误差、收益方向、瓶颈和每个设计点的仿真时间。无法取得实测时保留待验证状态 |
| v0.2B | 同一观测可重建计时口径，能复核最早分歧和竞争解释。保留原始异常，修正后另取留出条件评分 |
| v0.3A · 约束 DSE | 在相同质量、服务约束、负载和实测预算下，与预先声明的简单规则或随机基线比较，报告一致排除、Minimax-Regret 短名单、候选缩减率、反转边界与验证成本 |
| v0.3B | 在相同证据与预算下，对比人工工作区基线，检验 Agent 是否减少建模或补测成本，同时保持决策质量 |

<a id="t4-t6"></a>

### v0.2A 首轮记录与原定验收目标

[T0–T3](ARCHITECTURE_V02A.md#reference) 之后已接入分组计划，完成 T5 回溯和 T6 首轮 V2 揭晓。[实测与复核入口](../research/zh/T4_T6_RESULTS.md)和[事后诊断](../research/zh/T6_DIAGNOSIS.md)区分执行、测量与模型误差。下表记录原定顺序，后续任务以[模型充分性研究](#sufficiency)为准。

| 阶段 | 研发内容 | 完成依据 |
|---|---|---|
| T4 启动 | 核对历史测量，划出 T6 未见候选 | 记录已知集、留出边界与禁止用于开发的结果。此时只划分数据，在揭晓前另行冻结预测 |
| T4A · dev2 | [G1–G5 可表达性验证](ARCHITECTURE_V02A.md#t4-t5) | 逐项给出 TileSight 原生复用、适配或未支持的证据。先验证权重身份和访问顺序，再决定是否补充缓存模型 |
| T4B/C · dev3 | Matmul 与 GroupedMatmul 跨后端替换，接入已有 EP 工作区，增加合成 NPU 对照 | 有限形状先物化重放，检查拓扑、精度、有效工作、分组释放和唯一计费。按需生成新形状另验重放。合成设备只检验可移植性 |
| T5A/B · dev4 | 从源码还原 Exact-V 与 FP4 PV 的融合、量化和流水，复用后端私有程序 | 分开列出节省的工作和新增的重排、Scale、量化、多分量 MMA 及驻留代价 |
| T5C · dev5 | 已知负优化回溯 | B0–B3 消融分别报告算子和服务误差、收益方向、反转条件与未决解释。已知结果仅作回归 |
| T6 · dev6 | [冻结、独立实测与评分](ARCHITECTURE_V02A.md#blind-test) | 优先未见 Grouped GEMM 映射与路由，再验证 Qwen4 分块 × 并发，Strata 调序作迁移对照。与固定效率基线比较误差、排序、选型损失、覆盖率和仿真开销。无独立实测则待验证 |

按[模型库证据规范](MODEL_LIBRARY.md#prediction-evidence)分别报告纯解析、目标零标定和已标定路径。实际留出对象决定验证等级。以下系统问题可作为候选，入选盲测前须核对历史覆盖。

- **Exact-V 与 FP4 PV（已知回归）**。用该案例检查重排、量化与额外计算的影响。新盲测另选未见实现。
- **Prefill 分块 1024–8192**。算子形状、发射摊销、显存工作区与队列等待如何共同改变推荐？
- **DFlash 块长与并发配比**。在不同接受长度和状态容量下，投机解码何时改善满足服务目标的 Goodput？

Strata 专家预取与多节点 MoE 保留为结构不同的对照，检验上述方法能否迁移。已知单卡案例的拟合精度不能代表跨硬件预测能力。

## 四、可视化与人机交互演进（L1 / L2 / L3）

以下 L1–L3 只表示可视化能力。命令行和 Python 工作区始终独立运行仿真与搜索。在 `v0.3B` 自主研究工作流稳定前，继续复用 L1 标准导出，暂缓 L2/L3 Web 前端开发与阶段 7 自举。

| 层次 | 交付能力 | 目标阶段 | 设计原则 |
|---|---|---|---|
| **L1 · 标准观测导出与静态出图** | 导出 Perfetto / Chrome Trace JSON（含因果连线、`Visibility` 瞬时事件与按 `scope` 分组的泳道）、分层 Mermaid / DOT 拓扑图（支持 `@subsystem` 折叠与共享物理资源显示）与纯 SVG 时间线 | **v0.1（已内置）** | 零前端依赖，复用工程师熟悉的 Perfetto / Graphviz 工作流 |
| **L2 · 只读交互工作台与人机审阅台** | 本地轻量 Web 查看器：支持按 `@subsystem` 钻取框图、共享资源高亮、拓扑与 Trace 时间线联动；真仿 Trace 对比定位最早偏差（v0.2）；展示模型结构 Diff、竞争假设对比与补测审批（v0.3） | v0.2–v0.3 | 面向真仿对齐与决策审核，清晰揭示改了哪块子系统、依据何种证据 |
| **L3 · What-If 推演与图形化编排** | 支持直接在子系统框图上调整硬件/负载参数、切换局部建模粒度并即时重跑（v0.3–v0.4）；在标准库稳定后以独立前端层支持拓扑编辑与 Python 工作区同步（v0.4+） | v0.3–v0.4+ | 对大规模参数化拓扑坚持“代码/Agent 生成骨架、画布辅助检视与局部调优” |

## 五、贯穿各版的研究与工程准则

- **全链路可追溯**：模型与报告须追溯到组件版本、硬件/软件配置、负载与故障条件、计时口径、标定来源及事件关联方式。
- **观测、假设、校准与验证分离**：原始观测切片、结构假设、校准拟合与留出评分严格隔离；保留竞争假设、反例与尚未区分解耦的分项误差。
- **契约驱动演进**：遵循“契约定义 → 参考实现 → 独立证据 → 契约修订”的闭环；每项语义或结构变更都应通过跨组件与反例回归验证。
