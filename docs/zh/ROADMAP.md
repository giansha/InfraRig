<div align="center">

中文 | [English](../en/ROADMAP.md)

</div>

# InfraRig 研究与开发路线

InfraRig 让工程师在采购硬件、实现优化或部署服务前，用硬件规格、算法、实现假设和预期负载构建白盒模型，探索设计空间（DSE）。有实机后，可沿同一模型对齐轨迹、解释偏差并检验优化。两条路线都覆盖稳态服务与请求突发、多轮闭环、长短请求混跑、链路降级和故障恢复。

> **版本号是规划建议。** v0.1 描述现有基础。后续版本按可验证的能力划分，A、B 是可以并行推进的工作方向，分别验收。预测路线可在没有目标机、标定数据或 Agent 的条件下独立推进。

## 一、当前能力（0.2.0.dev6）

InfraRig 当前已具备完整的参考内核、7 层可组合标准库与用户工作区编译流水线：

- **确定性内核与双后端验证**：基于 [v0.1 核心契约](ARCHITECTURE_V01.md) 实现 `HeapScheduler` 与 `SimPyScheduler` 双后端等价调度、精确有理数速率求解（含 `Flow.max_rate` 单流封顶及 SimGrid 风格的 `ResourcePolicy`：`shared` / `fatpipe` / `nonlinear` 动态并发折损）、容量租约仲裁与延迟视图，通过 [C1–C9 最小反例](../../tests/integration/test_minimal_counterexamples.py) 与 [C10–C11 共享策略反例](../../tests/core/test_rate_policies.py) 验证。
- **7 层标准化模型目录**：[infrarig/library](../../infrarig/library) 提供 **52** 个版本化标准积木（含 `command_ring_buffer@1`、`hier_collective@1`、`qos_controller@1`、`fault_profile@1`）与 **7** 个构图/硬件模板（覆盖 `operator`、`execution`、`device`、`comm`、`cluster`、`workload` 六大结构层级与 `node` 模板），另提供 `v0.2A` 子核屏障解析提供者（[subcore.py](../../infrarig/library/subcore.py)），全部支持 `python -m infrarig.library` 机器可读查询与 `--layer` 检索。
- **第一性原理算子、异构硬件与微基准标定**：支持去厂商化的异构硬件抽象（`DeviceSpec`：`GPU` / `NPU` / `TPU` 及混部 `NodeSpec`）、可扩展量化策略（`DType` / `QuantPolicy.from_hf_config()`）、架构推导（`ModelArch` / `derive_layer_params()` / `EfficiencySpec.roofline()`）以及可复用的单层算子微基准标定存储与生成工具（`CalibrationStore` / `build_bench_plan` / `run_microbench`）。
- **独立工作区与零代码导出**：工程师和 Agent 可在独立 Python 文件中使用 `Workspace`、`@subsystem` 与 `refine` / `expand` 混配粗细粒度拓扑并保留 `metadata.hierarchy`；编译产物可通过 `python -m infrarig <model.json>` 脱离原代码重放，并导出 Perfetto Trace JSON、可折叠分层 Mermaid / DOT 拓扑图与纯 SVG 泳道图（L1 可视化基础）。

**阶段 3 进入收口阶段。** v0.1 的执行语义与重放已有 C1–C11 反例验证；方向 A（`allow_mixed_batch=False` + `command_ring_buffer@1`）、方向 B（`v0.2A` `subcore_analytical` 与静态 SASS 摘要）与方向 C 单机底座（`ResourcePolicy`、`qos_controller@1`、`fault_profile@1` 及单卡 `hier_collective@1` 代理）均已完成离线回归与 RTX 5090 D 实机校验。首轮 T6 4070 盲测（MAPE 73.53%）及 EvoEngine 固定负载首选对照（[已归档](#evoengine-case)）均保留记录；`V2-new-shapes` 已事前冻结待揭晓。当前核心缺口不再是“补积木”，而是通过三道事前盲测闸门验证跨形状、服务级与混部决策泛化，真实多卡 NVLink / 多机 IB 与集群故障切流仍待验证。

详见[项目原理](INFERENCE_SIMULATION_PRINCIPLES.md)、[工作区指南](WORKSPACE.md)与[模型库规范](MODEL_LIBRARY.md)。

## 二、研究阶段与演进方向

| 阶段 | 核心研究问题 | 判断依据与主要交付 | 状态 |
|---|---|---|---|
| **0 · 研究定位** | 哪些推理系统决策值得通过仿真研究？ | 证据边界、决策损失模型与设计原则 | 已完成 |
| **1 · 执行抽象与契约** | 不同框架和硬件能否共享时间、租约、带宽与可见性语义？ | v0.1 核心语义契约与最小反例矩阵 | 已完成 |
| **2 · 通用参考内核** | 争用、取消、原地覆写和在途速率重算能否严格一致？ | 可执行参考内核、双后端差分与确定性重放 | 已完成 |
| **3 · 多尺度建模与预测验证** | 对给定决策，最简单的可用模型是什么，何时失效？ | [算子复杂度对照、系统敏感性与独立留出](#sufficiency)，分别评价收益、选型损失和成本 | **进行中** |
| **4 · 设计空间探索与 Agent 自主建模** | 什么条件下值得开发某项优化？哪些局部需要细化？ | 可独立运行的约束搜索、方案排序与反转边界。Agent 在此基础上提出候选、比较解释和设计区分实验 | 规划中 |
| **5 · 跨架构知识迁移** | 历史模型的机制、反例与实测签名能否降低新系统适配成本？ | 留出系统上“从头建模 vs 知识复用”对比（计入负迁移开销） | 规划中 |
| **6 · 集群外推与容灾验证** | 对异构集群的部署和容灾决策，纯解析、跨系统先验与局部标定各能支持哪些结论？ | 比较突发与潮汐负载、故障降级与切流恢复，检验反转边界与最小补测方案 | 规划中 |
| **7 · 自举优化** | Agent 能否利用仿真闭环持续优化承载自身推理的服务基础设施？ | 独立验收与安全回退，计入端到端推理与切换成本 | 长期研究 |

## 三、版本能力规划

| 版本 | 面向使用者的核心能力 | 对应研究阶段 |
|---|---|---|
| **v0.1** | 在独立 Python 工作区用 7 层标准积木与 `@subsystem` 拼装单卡与多卡拓扑（算子流水线、MoE EP、PD 分离、连续组批、分层缓存、投机解码与突发/闭环负载），支持微基准 CSV 标定回退、JSON 独立重放及 L1 观测导出（Perfetto / Mermaid / DOT / SVG） | 阶段 2–3 |
| **v0.2A · 解析性能预测** | 从算法工作量、实现路径和硬件资源预测未见形状及优化的成本变化。按决策敏感性混用不同保真度，显式报告假设、适用范围与仿真开销。见[架构草案](ARCHITECTURE_V02A.md)与[验收矩阵](ARCHITECTURE_V02A.md#acceptance) | 阶段 3 · [首轮结果](T4_T6_RESULTS.md) |
| **v0.2B · 实机对照与混合轨迹回放** | 导入 Profile 与 Trace，提供 Chakra 风格的混合轨迹回放（非关注段锁实测、候选段换解析模型）与按作用域定位最早分歧能力，区分结构、参数、计量口径和运行状态变化，打通算子与服务两线衔接 | 阶段 3（最小核心）–4 |
| **v0.3A · 仿真器原生约束 DSE** | 阶段 3 收口后交付不依赖 Agent 的双层原生 DSE（详见正式规格 [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)）：`infrarig/analysis/dse.py`（纯约束 Pareto、一致排除、Minimax-Regret 短名单与 1D/2D 反转边界二分扫描）+ `infrarig/library/dse.py`（直接驱动 `Workspace`/`Model` 重放、`model_sha256` 缓存、瓶颈转移归因与粗到细两阶段筛选）。历史 [first_trial.py](FIRST_TRIAL.md) 仅作为外部回调辅助保留，不作 `v0.3A` 底座 | **D0–D3 已全部完成并通过（RTX 5090 D 12 候选 3D 盲测 `5/5` 闸门全过，Regret `0.000%`、缩减 `83.33%`、MAPE `2.563%`），已解锁 `v0.3B`** |
| **v0.3B · Agent 自主研究** | 建在 `v0.3A` 与 `v0.2B` 之上：由 Agent 组合模型、提出候选与竞争假设、选择局部细化和最小补测。通过模型结构差异与证据支持人机审阅 | 阶段 4（紧随 `v0.3A`） |
| **v0.4** | 跨架构复用结构、先验、反例和失效条件，验证迁移收益及负迁移成本。提供图形化拓扑编辑与工作区双向同步 | 阶段 5 |
| **v0.5a · 单机混部与故障注入** | `ResourcePolicy`（`shared` / `fatpipe` / `nonlinear`）、`qos_controller@1` 延迟遥测闭环压制与 `fault_profile@1` 定时降级/断流/恢复，已在 RTX 5090 D 活体 SGLang 上完成闭环实测验证，可直接服务阶段 3–4 的单机混部 DSE | **单卡底座已完成**（服务阶段 3–4） |
| **v0.5b · 多机集群外推与在线迁移** | 推演多卡 NVLink + 多机 InfiniBand 的 `hier_collective@1`、PD 配比、EP 负载均衡、实例重启与 Llumnix 两阶段 KV 在线迁移（Pre-copy + Stop-and-copy）。对照目标零标定与局部标定的稳健推荐及补测建议 | 阶段 6（待多机实测验证） |
| **后续版本** | 探索承载 Agent 的在线推理系统自举优化、跨版本状态延续与安全回退 | 阶段 7 |

<a id="first-trial"></a>

### 近期优先交付 · 帮用户决定先试哪个方案

**先回答预算只够试一个方案时，该先试哪个。** 用户可在 Python 工作区给出待比较方案、负载、服务指标、容量约束和可用实测预算。InfraRig 在统一条件下重放，给出首选及理由，并指出哪些条件会让排序反转。若依据不足以区分候选，报告并列或弃权，以及最可能改变选择的未知量。建议须能脱离 Agent 重放，也可作为 EvoEngine 等工具的可选规划输入，实际验收由其独立流程完成。

首选方案建议与 **v0.2A 解析精度**并行交付，分别验收。首选比较在同一目标、负载、证据和实测预算下，与简单规则或现有规划方法对照，报告选型损失、推荐覆盖率和实际验证成本。解析线在未见形状、实现和硬件上检验延迟误差、收益幅度与仿真开销。优先细化足以改变排序或可行性的局部代价，同时保留对绝对精度的独立评分。

当前历史入口为[工作区最小接口](FIRST_TRIAL.md)、[Strata 专家预取协议](../../experiments/strata/FIRST_TRIAL_PROTOCOL.md)与[Grouped GEMM V3 协议](../../experiments/grouped/V3_PROTOCOL.md)。**注：**`infrarig/analysis/first_trial.py` 仅为早期面向 Strata / EvoEngine 的 2–4 候选外部回调比较器（不耦合仿真内核，因历史冻结哈希锁定保持不变）；真正的 `v0.3A` 原生仿真 DSE 见 [ARCHITECTURE_V03A.md](ARCHITECTURE_V03A.md)。

首轮 Strata 实测已揭晓。两种模型均弃权，两个状态都没有唯一实测赢家。Grouped GEMM 的向量化 V3 也已揭晓，两负载均触发波动上限，时延误差未较简单基线改善。[Strata 结果](../../experiments/strata/FIRST_TRIAL_RESULTS.md) · [V3 结果](../../experiments/grouped/V3_RESULTS.md)

<a id="evoengine-case"></a>

**已归档 · EvoEngine／Qwen4 双长度桶。** 冻结后实测中，InfraRig 首选的 1536-token 预捕获三组均胜过按净忙时排序首选的 1024-token 按需捕获，平均 TTFT 的配对改善中位数为 **20.88%**，低于冻结区间 **30.67%～35.74%**。该结果支持这一个固定负载下的试验排序。发布范围更广的建议仍需结构不同的独立案例。本案例保留为可重放的排序和收益误差回归，已结束补测。[冻结协议](../../experiments/evoengine/QWEN_CAMPAIGN_PROTOCOL.md) · [实测结果](../../experiments/evoengine/QWEN_CAMPAIGN_RESULTS.md)

<a id="sufficiency"></a>

### 阶段 3 当前计划 · 给定决策的模型充分性研究

**研究二先找出服务决策对哪些误差敏感，研究一并行寻找能区分这些候选的最简模型，再把算子预测接回同一服务图，由研究三独立检验。** 仍属 v0.2A/B。分别衡量耗时预测、唯一推荐和缩小实测搜索范围的价值。

[首轮消融与联合选型](SUFFICIENCY.md#joint)已在已知数据上复算。Pipeline 的 MAPE 略升，联合筛选却把 36 项缩至 12 项，保留 3/4 组实测最优。简单固定策略也表现良好，筛选优势待验证。[系统扫描](SUFFICIENCY.md#host)显示两组仿真中固定主机项贡献了约 88%–89% 的完工时间差。[实机诊断](PREFILL_CTA_DIAGNOSIS.md)确认 QSA 调用依赖变化，收益和真实分块边界仍未知。研究三的 V3 向量化已揭晓，**V2 未见行分布（`V2-new-shapes`）已基于 `v0.2A` `subcore_analytical` DES 重放完成冻结**（见 [V2_SHAPES_PROTOCOL.md](../../experiments/grouped/V2_SHAPES_PROTOCOL.md) 与 `v2_shapes_frozen.json`，待独立揭晓），SGLang 混合负载仍待冻结。

| 优先级 | 工作 | 交付与裁决 |
|---|---|---|
| P0 · 研究一 | 联合筛选已实现可重跑评分。保留固定实现选 M、固定 M 选实现两种对照 | 在已知数据上报告等复测预算下的候选数、命中、损失与成本。预注册后验证筛选价值。[联合评分](SUFFICIENCY.md#p0-screening) |
| P0 · 研究二 | 已完成 SGLang 4096/8192 突发 10 对和长请求 4 对实测；已将 `allow_mixed_batch=False` 与标准执行积木 `command_ring_buffer@1` 正式入库，并由 `host_backpressure.py` 复用完成消融 | 突发批次已对齐 `10–11/6–7`（0 混合步），QSA 等待转移已复现，消除 `15 ms` 伪偏好后 `8192/4096` 收敛至并列带（`0.992–0.996`）；剩余 `+532.8 ms` 缺口隔离至 `8192` 单步非线性代价。[实机对照](SUFFICIENCY.md#p0-serving) · [背压消融](SUFFICIENCY.md#host-backpressure) |
| P0 · 研究三 | 已审计历史覆盖，登记 V3、V2 和服务级候选 | 历史排除范围与证据资格已记录。揭晓前核对候选来源并另行冻结协议和预测。[候选清单](../../experiments/validation/holdout_manifest.json) |
| P1 · 研究一 | 已完成 GPGPU-Sim Sub-core 跨 CTA 屏障隐藏、统一 LSU Wavefront 与静态 SASS Scoreboard 模型原型（`subcore_model.py`，零拟合） | T6 36 点 MAPE 由 `40.04%` 降至 `20.87%`（5090 D `11.24%`），联合方向准确率 `98.31%`（判反 `12→2`），5090 D 预取反转 `M=4 < M=16` 且 top-2 损失 `0%`；V3 向量化 MAPE 由 `65.43%` 降至 `29.00%`（`6/6` 方向命中）。[Sub-core 对照](SUFFICIENCY.md#subcore-model) |
| P1 · 两线衔接 | 取服务中敏感的实际执行计划和调用分布，替换局部算子与 QSA 元数据依赖，重放整图 | 分离共同误差、候选差异与等待转移。扩展混合组批、投机接受、缓存恢复情景，用 Strata 预取作异构对照 |
| P2 · 对照与揭晓 | 工作量、精度及计时范围匹配时加入 TileSight 对照。优先 V3 未见实现，再做 V2 未见形状，服务级独立评分 | 按[留出与建议目标](SUFFICIENCY.md#targets)预注册后揭晓。两张已用卡不计入后续 V4 未见硬件 |
| 后续 | V4 整机或框架迁移，再验证 Agent 选择细化位置与补测的能力 | 与人工工作区在相同证据和预算下比较决策质量与总成本 |

**阶段 3 三道事前盲测闸门已完成首轮执行（M1–M4，结果汇总见 [SUFFICIENCY.md#phase3-gates](SUFFICIENCY.md#phase3-gates)）：**

1. **闸门 3.1 · 算子未见形状盲测揭晓（`V2-new-shapes`）**：稳定性（rel MAD `0.357%`）、方向（`4/4 = 100%`）、3% 筛选集损失（`0.00%`）与求解时间均达标；但**中心 6 点 MAPE 为 `27.79%`（高于 `20%` 门限）**且跨情景共识弃权（[报告](../../experiments/grouped/V2_SHAPES_RESULTS.md)），需后续另立 RTX 4070 锁频协议收口。
2. **闸门 3.2 · `8192` 单步根因与 `v0.2B` 混合轨迹回放（已通过）**：4 份 `nsys 2026.1.3` 轨迹实现 **`0` 跨时钟域违例**，`2×2` 因果干预证实 `+532.8 ms` 根因为 **Windows WDDM/WSL2 隐性显存溢页/驻留驱逐**（`mt524288 → mt131072` 使 `8192` 快 `-920.4 ms`；零拟合溢出项解释 **`111.1%`** 残差）；最小 `v0.2B` 工具 [hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py) 已合入并通过 `Heap/SimPy` 双后端与误差守恒验证。[诊断](PREFILL_8192_DIAGNOSIS.md)
3. **闸门 3.3 · 服务 / 混部级事前留出盲测（双案例已揭晓）**：`service-mixed-cold`（`strict_0.89` `3/3` 排序、`0.0%` Regret；`central_0.90` MAPE `16.65%`；共识诚实弃权并一致排除 `8192`，[报告](../../experiments/qwen/SERVICE_MIXED_COLD_RESULTS.md)）与 `coloc-qos-unseen`（`central`/`pessimistic` 联合 SLO **`100% (6/6)`** 且 `0.0%` Regret 命中 `h9.5_s6500`，`h9.5` vs `h11.0` 锁低悬崖 3/3 复现，[报告](../../experiments/colocation/COLOC_QOS_HOLDOUT_RESULTS.md)）均已完成盲测与 GPU 清理。

**阶段出口裁决（Go / Conditional Go）。** 服务与混部双线（3.2 + 3.3a/b）及 `v0.2B` 混合回放工具已具备进入阶段 4 **`v0.3A`（无 Agent 约束搜索、Pareto 前沿与反转边界扫描）**的证据基础；同时保留两项显式边界——（1）`V2-new-shapes` 绝对误差未达 `20%`（待独立锁频复测），（2）共识弃权仍需收窄灵敏度区间并分离 DFLASH 冷接受长度与 WDDM 软驱逐悬崖。在 `v0.3A` 稳定前，继续保持 DES 契约与 52 积木目录稳定，暂缓 L2/L3 前端画布与阶段 7 自举。

<a id="predictive-track"></a>

### 近期验收与研究案例

| 方向 | 如何判断取得进展 |
|---|---|
| v0.2A | 先冻结输入、模型、候选预测与计算预算。针对独立留出的形状和实现，与固定效率基线比较延迟误差、收益方向、瓶颈和每个设计点的仿真时间。无法取得实测时保留待验证状态 |
| v0.2B | 同一观测可重建计时口径，能复核最早分歧和竞争解释。保留原始异常，修正后另取留出条件评分 |
| v0.3A · 首选方案建议 | 在相同质量、服务约束、负载和实测预算下，与预先声明的简单规则或现有规划方法比较。报告先试哪个方案、何时弃权、推荐覆盖率、选型损失和验证成本，再扩展到更大的候选集和组合搜索 |
| v0.3B | 在相同证据与预算下，对比人工工作区基线，检验 Agent 是否减少建模或补测成本，同时保持决策质量 |

<a id="t4-t6"></a>

### v0.2A 首轮记录与原定验收目标

[T0–T3](ARCHITECTURE_V02A.md#reference) 之后已接入分组计划，完成 T5 回溯和 T6 首轮 V2 揭晓。[实测与复核入口](T4_T6_RESULTS.md)和[事后诊断](T6_DIAGNOSIS.md)区分执行、测量与模型误差。下表记录原定顺序，后续任务以[模型充分性研究](#sufficiency)为准。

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

以下 L1–L3 只表示可视化能力。命令行和 Python 工作区应能独立运行仿真与搜索。**在阶段 3 三道盲测闸门收口且 `v0.3A` 无 Agent 约束搜索稳定前，明确延后 L2/L3 Web 前端开发与阶段 7 自举，继续复用 L1 标准导出。**

| 层次 | 交付能力 | 目标阶段 | 设计原则 |
|---|---|---|---|
| **L1 · 标准观测导出与静态出图** | 导出 Perfetto / Chrome Trace JSON（含因果连线、`Visibility` 瞬时事件与按 `scope` 分组的泳道）、分层 Mermaid / DOT 拓扑图（支持 `@subsystem` 折叠与共享物理资源显示）与纯 SVG 时间线 | **v0.1（已内置）** | 零前端依赖，复用工程师熟悉的 Perfetto / Graphviz 工作流 |
| **L2 · 只读交互工作台与人机审阅台** | 本地轻量 Web 查看器：支持按 `@subsystem` 钻取框图、共享资源高亮、拓扑与 Trace 时间线联动；真仿 Trace 对比定位最早偏差（v0.2）；展示模型结构 Diff、竞争假设对比与补测审批（v0.3） | v0.2–v0.3 | 面向真仿对齐与决策审核，清晰揭示改了哪块子系统、依据何种证据 |
| **L3 · What-If 推演与图形化编排** | 支持直接在子系统框图上调整硬件/负载参数、切换局部建模粒度并即时重跑（v0.3–v0.4）；在标准库稳定后以独立前端层支持拓扑编辑与 Python 工作区同步（v0.4+） | v0.3–v0.4+ | 对大规模参数化拓扑坚持“代码/Agent 生成骨架、画布辅助检视与局部调优” |

## 五、贯穿各版的研究与工程准则

- **全链路可追溯**：模型与报告须追溯到组件版本、硬件/软件配置、负载与故障条件、计时口径、标定来源及事件关联方式。
- **观测、假设、校准与验证分离**：原始观测切片、结构假设、校准拟合与留出评分严格隔离；保留竞争假设、反例与尚未区分解耦的分项误差。
- **契约驱动演进**：遵循“契约定义 → 参考实现 → 独立证据 → 契约修订”的闭环；每项语义或结构变更都应通过跨组件与反例回归验证。
