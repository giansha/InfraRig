> **历史归档**：本文为 2026-12-17 的 v0.2A 早期设计讨论原稿，仅作溯源归档保留；当前正式契约见 [ANALYTICAL_MODEL.md](../zh/ANALYTICAL_MODEL.md) 与 [ROADMAP.md](../zh/ROADMAP.md)。

# InfraRig 讨论转录与交接 · 从白盒实机对照到 v0.2A

2026-12-17 · 供交叉审阅的中文整理稿 · 仓库基线 `7f27c2720ff0e702fb54e69d81d54e5e34b65d98`

本文按对话顺序整理，保留提问、证据、判断变化与未决事项。除引文外均为摘要。范围从 `8976d2d` 的 Qwen4 白盒对照开始，到 TileSight 源码审查为止。项目名和 Python 包名为 **InfraRig / `infrarig`**，本地仓库目录仍名为 InfraGYM。

## 给接手 Agent 的一分钟摘要

**本轮希望你交叉审阅 v0.2A 的架构假设，特别是算子独占预测如何进入多资源竞争。当前仍在讨论，尚未要求启动编码。**

| 状态 | 结论 |
|---|---|
| 用户已确认 | 事前性能预测与设计空间探索（DSE）和事后诊断并行。仿真引擎应能脱离 Agent、目标机 Profile 和标定库独立使用 |
| 用户已确认 | 以 Tile、多资源与流水线解析模型为主，保留纯解析和跨架构残差两条路径。将 Execution Plan 提升为一等建模对象 |
| 已落入仓库 | `7f27c27` 更新了中英文原理、路线图和模型库规范。v0.1 为当前基础，v0.2A 仍处于研究与设计阶段 |
| 本轮主审 Agent 提议 | 将 TileSight 作为可替换的 GPU 算子后端，先锁版本做适配。由 InfraRig 掌握硬件定义、动态负载、跨 Kernel 调度和物理资源身份 |
| 待评审 | 是否默认采用 TileSight、是否需要 Fork、采用何种成本契约、聚合 Flow 在什么条件下成立、如何推导未知 Mapping。尚无集成代码或实机精度承诺 |

**两个 B 容易混淆。** 用户选择了建模粒度 B（Tile + 多资源流水线）。后文 DES 接入方案 B（资源工作量 + 独占速率上限）是随后提出的独立建议，仍待确认。

建议先读[项目原理](../zh/INFERENCE_SIMULATION_PRINCIPLES.md)、[路线图近期验收](../zh/ROADMAP.md#predictive-track)和[模型库证据规范](../zh/MODEL_LIBRARY.md#prediction-evidence)。熟悉前情的审阅者可直接跳到[后端衔接](#des)和[待裁决问题](#review)。

## 第一轮 · 为什么从实机误差转向预测优化收益

**用户提问。** 在 RTX 5090 D 上，用 SGLang 运行 Qwen4-35B-A3B-NVFP4、DFlash2 和 HiCache。以 `model_v3.py` 和默认 `EfficiencySpec()` 做白盒推演。哪些误差源自建模，哪些来自特定软硬件的原理近似？

**复核经过。** 对照用户工作区、实机测试脚本、服务日志和部署源码，并在本地重放五个场景。幂次增长、调度交错、异常停顿、计量口径需要分开判断。以下均为已知结果的回溯分析。

| 证据 | 复核结论 | 对模型库的要求 |
|---|---|---|
| 512,000 token 实机客户端 TTFT 86.462 s，预测 32.967 s | 250 个 Prefill 分块中，第 65、120 条日志与前一条分别相隔 28.147 s、29.519 s，随后吞吐恢复。用各自前后三个间隔的中位数替换，估算额外停顿 57.458 s，得到 **29.004 s 的反事实** | 保留原始异常并单独解释。29.004 s 未经暖态复测，停顿根因仍未知。不能据此调低整条 QSA 的效率 |
| 四并发 10K，整批 Wall 预测仅高 3.4%，B 请求却慢约 40% | 实机关闭混合分块，仿真把 A 的 8 个验证位置与 B 的 2040 个预填充位置混排。单改预填充优先级把延迟转移给 A。再固定每轮推进 5 token，才复现两请求近同时完成 | 解耦排队顺序、混合批次、准入与投机接受分布。固定 5 是敏感性试验，日志的 4.79 是窗口均值 |
| 多轮第三次 TTFT 误差约 3% | 实机前缀命中 8192，预测 8256。检查点边界能解释差异，具体匹配过程仍待核实 | 区分逻辑计算进度、物理驻留和可恢复的联合状态 |
| Mamba 单请求实机 3/11，仿真 1/11 | 工作槽、双缓冲跟踪槽、缓存持有者和验证临时区具有不同生命周期。四请求到达也不代表四请求已运行 | 分开静态并发配额、运行期租约、检查点与预分配工作区 |
| 基准脚本在请求结束后读取显存，四个 Ingress 的累计时间为 811.52 ms、忙碌并集为 202.88 ms | 请求后采样不能证明瞬时峰值。累计工作时间、占用并集、关键路径贡献各有口径 | 分清观测边界。理想 Roofline 与先验模型的耗时比也不能充当实测 GPU 利用率 |

512K 日志位于当时的 `/opt/qwen4/sglang.log` 第 232093–232342 行。排除跨请求的首条，用 2048 除以日志吞吐得到 249 个统计间隔，共 86.151 s。它们是调度器日志间隔，无法逐点等同于 GPU Kernel 耗时。上述异常不能直接归因于 JIT、WDDM 或带宽退化。

**用户进一步明确目标。** 即使没有目标硬件，也希望在开发或采购前搭建模型，推演哪些优化值得做。事后发现和修正偏差只是其中一部分。

### 促使讨论转向的两个离线反例

1. **FP4 PV 的推荐方向错了。** 509,359 token 下，保持其他假设不变，只调整 QK/PV 算力倍率，仿真由 Exact-V 的 32.128 s 降至 FP4 PV 的 31.457 s。历史实机对照却从 29.165 s 升到 32.608 s。FP4 PV 的绝对误差仅约 3.5%，仍会选错方案。历史实现涉及 V 重排、概率和 V 的动态量化、多个 FP4 分量及累加。这个对照说明只改倍率不足以解释收益，尚未分离各项实际耗时。
2. **Chunk 的推荐很脆弱。** 131,072 token 下，4096 → 8192 默认预测节省约 272 ms。移除每块额外 15 ms 的假设后只剩约 32 ms。再假设 8192 时 Linear Projection 的 MFU 从 50% 降到 49%，排序即反转。两个修改都是假设扰动，不能作为真实最优分块的结论。

由此确定，模型必须能表达优化省掉的工作和新增的代价，并追踪它们何时影响系统关键路径。已见案例可做回归，未见方案的预测能力需要另留盲测。

## 第二轮 · 用户确认的项目定位与研发路线

**核心研究问题。** 在没有目标系统性能实测、甚至优化尚未实现时，如何以可控的仿真成本预测优化收益、瓶颈转移及其成立条件，并量化哪些未知因素足以改变选择？

- **仿真引擎**提供通用时间、资源、状态语义与可组合模型。工程师可以独立使用。
- **设计空间探索**在相同外部负载、质量、容量和服务约束下比较算法、实现、硬件与部署候选，允许形成条件性推荐、并列或无可行解。
- **Agent 研究工具**负责查找积木、从源码和配置提出执行计划、选择局部细化、解释分歧并设计最小区分实验。即使尚无实测残差，也可优先展开足以改变选择的局部。

[用户工作区](../zh/WORKSPACE.md)继续拥有系统拓扑、部署策略、工作负载和实验假设。标准库提供稳定组件和资源组，局部扩展可经 `Workspace(extra=...)` 验证。框架、单机调优记录和具体 GPU 的特殊规则留在适配层或实验中。保留 Strata + Nemotron、SGLang + Qwen4 和多节点 MoE 三类结构对照。

| 版本建议 | 交付重点 |
|---|---|
| v0.1 已有 | 确定性离散事件仿真（DES）、双后端、容量租约与耦合 Flow、标准组件、独立工作区与 JSON 重放、基础 Roofline、可选微基准标定和观测导出 |
| **v0.2A** | 解析性能预测。对未见形状与实现，比较延迟、收益方向、瓶颈和每个设计点的仿真开销 |
| v0.2B | 实机 Profile 与 Trace 归因，分开结构、参数、测量偏差和运行状态切换 |
| v0.3A / v0.3B | 约束搜索、Pareto 前沿和反转条件 / Agent 自主建模、局部细化与最小补测 |
| v0.4 / v0.5 | 跨架构迁移与负迁移检验 / 多机异构、PD 配比、EP、突发负载、故障降级与恢复 |
| 长期 | 自举优化，验证承载 Agent 的推理服务能否安全切换、持续迭代和回退 |

A、B 线可并行、分别验收。**预测证据**分纯解析（无性能拟合）、目标零标定（允许其他系统经验）、目标已标定（使用目标性能数据）。即使未加载 CSV，若用目标性能挑过实现、参数或固定开销，也须按已标定披露。**验证范围**独立分 V0 数学实现、V1 物理趋势、V2 未见形状、V3 未见优化、V4 未见硬件或系统。预先冻结候选与假设，再揭示留出结果。

## 第三轮 · v0.2A 选定的粒度与调研依据

**用户原话**

> 我倾向于以 B 为主，保留纯解析模型和跨架构残差模型，也认可将 Execution Plan 作为一等建模对象。

当时的 A 是增强 Roofline，用于快速筛选。B 是 Tile + 多资源流水线解析，用于主要预测。C 是 Warp 与 Tile 依赖图的细粒度仿真，供关键局部对照。三者是保真度选择，与预测证据模式相互独立。

| 已调研工作 | 可借鉴的能力和边界 |
|---|---|
| [TileSight 论文](https://arxiv.org/abs/2607.22432)和[公开实现](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf) | Tile 复用距离、周期流水线与 Wave。论文的 12.35% 是特定 GEMM 集合的合并 MAPE，使用架构微基准 |
| [KernelSight-LM，§5 与表 2](https://arxiv.org/pdf/2606.28565)、[NeuSight](https://github.com/scai-tech/NeuSight) | 以计算强度相对转折点、每 SM 工作量、Wave、驻留和工作集比例学习剩余误差。前者从 A100、H200-NVL、L40S 外推 GB200，报告 12.1% 的 Kernel 平均误差，不能推广为任意 Serving 精度 |
| [LLMCompass](https://github.com/PrincetonUniversity/LLMCompass)、[Timeloop](https://timeloop.csail.mit.edu/v4/input-formats/mapper)、[SOLAR](https://github.com/NVlabs/SOLAR) | 分开算法工作量、硬件和映射搜索。理想计算与访存下界用于筛选和独立核算 |
| [CUTLASS](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html)、[NVCC 资源报告](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)、[nvMatmulHeuristics](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/) | 已有 Kernel 可从源码或离线编译得到资源信息。未实现的 Kernel 可列候选映射。使用厂商内置实测扫描时要追溯证据 |
| [GPU-Tile-Sim](https://github.com/MachineLearningSystem/26MICRO-GTSim)、[BLIS](https://arxiv.org/abs/2610.14255) | 分别作为细粒度执行和系统级迁移预测的对照。公开样例覆盖范围与训练数据需单独审查 |

**主审建议。** 逻辑算子描述有效工作，Execution Plan 描述具体实现如何分块、融合、量化、搬运和同步，硬件模型决定合法性及资源上限。区分用户指定的映射、根据框架推测的映射、在给定约束下搜索的最优映射。最优映射不意味着框架会选中它。

优先推导 Padding、尾部 Wave、CTA 驻留、缓存复用、流水线启停和资源竞争造成的效率变化。把 MFU/MBU 留作基线假设或派生指标。输入不足时保留情景范围。可选跨架构残差模型优先修正可辨识的开销，避免将同一损失同时算进带宽、计算和等待。

## 第四轮 · TileSight 能否直接拿来用

**用户提问。** 哪些代码能直接复用，哪些需要二次改造，如何与 InfraRig 的 DES 衔接？先做源码分析。

**审查基线。** TileSight `75428c41b7a1127497151a3db4316a1223d342cf`，上游标注 0.1.0 Alpha、MIT、Python ≥ 3.10，主要依赖 NumPy 和 SciPy。上一轮在独立检出目录运行上游 CPU 建模及相关测试，743 项通过。未执行 GPU 微基准，未把依赖加入 InfraRig。以下结论限定到这一提交的公开调用路径。

### 一次分析经过哪些对象

从 [GEMM 示例](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/examples/gemm.py) 的 `KernelBuilder` 生成 `Program`，按 `Launch` 检查能力与片上容量，展开工作组并计算缓存流量。每组经 Lowering 形成区域与操作，由 `GenericOracle` 绑定资源服务时间，求解周期流水线，再按 SM 槽位调度，形成 `LaunchResult` 和 `AnalysisResult`。[主调用链](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L224-L457)

| 复用判断 | 上游入口 | 对 InfraRig 的意义 |
|---|---|---|
| 优先原样复用 | [Program 契约](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/contract.py)、[Builder](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/builder.py)、[Snapshot](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/snapshot.py) | 用作 GPU 后端的一种执行计划表达。复用依赖、跨迭代 Carry、有限缓冲、工作组和持久化分配。保留工作量摘要与完整输入摘要 |
| 优先通过公开入口复用 | [周期调度](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/_pipeline/periodic_schedule.py)、[区域求解](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/native_executor.py)、[空间调度](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/spatial.py) | 保留资源、循环依赖和缓冲额度对启动间隔 II 的约束，记录选用的 II、搜索范围、可行调度和是否搜完 |
| 复用后转换 | [结果](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/results.py)、[分层流量](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/traffic.py)、[成本绑定](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/generic_oracle.py) | 提取有效与执行工作量、分层读写、独占时间和诊断。区分资源服务时长与依赖完成延迟。RFO 和脏回写已进入对应 DDR 总量，避免再加一次 |
| 限定范围复用 | [缓存绑定](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/cache_binding.py)、[Tile 复用距离](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/cache/tile_reuse_distance.py) | 适合 Launch 内访问分析。快速模式可能采样、采用代表性 K 或回退显式序列，保留近似标志。跨 Launch 物理驻留需要扩展，逻辑 KV、Expert 和主机缓存继续由系统组件持有 |

### 六个会改变接入方案的源码事实

1. **自动驻留有回退。** [统一入口](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L242-L259)按 Context 覆盖、Launch 显式值、默认 1 CTA/SM 的顺序处理。多驻留的 `resident_sharing="schedule"` 在此入口被拒绝。另有专用 [GEMM 适配器](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/adapters/general_gemm.py)和[驻留辅助函数](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/_pipeline/occupancy.py)，后者把最少驻留数钳到 1。建议在外层先做合法性检查，再注入有效驻留数。
2. **硬件参数须审计。** [RTX5090 默认构造](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/arch/rtx5090.py#L13-L25)的 L2 带宽公式将 Hz 频率再除以 2.409，得到约 $7.34\times10^{21}$ B/s。`set_to_spec()` 和 `set_to_microbench()` 会覆盖该值。该类也不能自动代表 5090 D。[Context](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/options.py#L338-L369) 的默认资源上限为 1，需显式选择设备利用率。建议由 InfraRig 的 DeviceSpec 统一派生后端与 DES 的参数。
3. **量化和路由语义有缺口。** [类型表](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/ops/schema.py#L20-L66)和[吞吐映射](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/ops/throughput.py)没有完整 NVFP4 Block Scaling 路径。QSA、Top-K、Grouped MoE 还需构造专门计划。4.5 bit/元素仅能表达平均存储量，不能替代 Scale 访问、重排、动态量化与 MMA 多分量成本。
4. **Launch 间默认串行且缓存冷启动。** [程序总时间](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L693-L726)为各 Launch 总时间加间隔。[Options](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/options.py#L19-L56) 默认另计每次 2 μs 启动，Host Dispatch 为 0，公开的跨 Launch 缓存状态仅有 cold。跨 Stream、通信、缓存延续和系统争用留给 InfraRig。
5. **区间输出尚不足以做风险分析。** [情景分支](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L771-L793) 的 low 和 high 共用一次计算。`periodic_best/worst` 受声明调度空间限制。两者均不能充当真实延迟的置信区间。
6. **局部轨迹不能直接当全局事件表。** [区域摘要](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/analysis.py#L567-L575)可能选最大数量的工作组，[Perfetto](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/perfetto.py) 会展示代表性工作单元与周期展开。生成 DES 阶段时必须考虑组数、空间并发和尾波。未知流量应保留为未知。

### 已执行的上游 What-If 例子

[FlashMLA Decode](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/examples/flashmla_decode.py) 固定 batch 4、128 heads、KV 1024、head group 64，采用上游 H200 微基准参数。下表为 **CPU 离线预测**，没有测量目标 GPU。总时间含每次 Launch 的 2 μs，四舍五入可有末位差异。

| Split | Main μs | Combine μs | Program μs |
|---:|---:|---:|---:|
| 1 | 34.706 | — | 36.706 |
| 2 | 19.814 | 3.920 | 27.734 |
| 4 | 12.029 | 6.988 | **23.017** |
| 8 | 8.779 | 13.122 | 25.902 |
| 16 | 9.539 | 25.391 | 38.930 |

从 4 增到 8，主核更快，但中间写入从 4.20 MB 升至 8.40 MB，归并时间抵消收益。它证明模型能给出非单调的方案排序。真实最优 Split 和纯解析精度仍需分别验证。

<a id="des"></a>

## 第五轮 · Execution Plan 与 DES 的衔接提案

**以下内容待评审。** 建议先锁定上游版本并使用可选适配器。若公开接口确实无法表达某个已验证机制，再评估小范围 Fork。InfraRig 保留独立的轻量 Roofline，通用内核不导入 TileSight。

~~~text
用户 Workspace 选择算法、候选实现、负载与硬件
  └─ InfraRig Execution Plan（显式 / 预测 / 寻优）
       ├─ 基础 Roofline
       ├─ TileSight Program → 单 Kernel 解析
       └─ 其他局部高保真后端
  各后端输出统一成本描述，按证据模式选择残差修正
       每次 Launch 的物理工作、独占时间、驻留条件与阶段依赖
            ↓
       InfraRig DES → 跨流调度、在途竞争、取消、可见性与请求指标
~~~

**成本契约暂称 KernelCost。** 建议携带逻辑算子、实现与硬件身份，有效与执行 FLOPs，各层物理流量，独占 Body 时间，CTA/SM 和缓存假设，阶段依赖，可共享资源与独占约束，回退项及参数来源。尚未定字段、API 或磁盘格式。

**计费边界。** 若 InfraRig 管理 Host 和 Launch，使用各次 `kernel_body_s`，启动与间隔只在一处计费。Split 主核和归并分别进入 DES，中间写入和后续读取各自计入相关 Launch。资源服务时间是已有成本的解释，不能再与 Body 时间串行相加。TileSight 的静态带宽分摊只描述单次 Launch 内部条件。系统并发是否改变缓存命中、驻留或执行计划需要额外判断。

| 方案 | 入口 | 适用边界 |
|---|---|---|
| A 固定独占时长 | `Fixed` | 复核单算子或明确无竞争的区域 |
| **B 聚合资源需求 + 独占速率上限** | `Flow`、`max_rate` | 建议先验证。适合可共驻、平均流量能代表竞争的阶段 |
| C 分阶段资源需求 | 多个有依赖的活动 | 预取、计算和回写的相位决定重叠时，局部展开 |
| D 逐 Tile 联合调度 | 大量细粒度事件 | 仅保留作高保真研究对照，先评估成本 |

### 方案 B 的最小数学契约

令 $T_i>0$ 为独占 Body 预测时间（ns），$D_{ri}$ 是完整执行一次对物理资源 $r$ 的服务量，$C_r$ 是每 ns 的可用容量。用独占执行时间作为工作单位，令

$$
W_i=T_i,\qquad a_{ri}=D_{ri}/T_i,\qquad 0\le v_i\le1,\qquad \sum_i a_{ri}v_i\le C_r.
$$

$v_i=1$ 表示以独占速度推进。若 $D_{ri}/T_i\le C_r$ 对每个资源都成立，单独运行可还原 $T_i$。不成立时先检查单位、精度折算、带宽和工作量范围。当前 [Flow 与速率求解器](../../infrarig/core/rates.py) 支持该形式，使用精确有理数，需约定从秒和浮点数转换的规则。等权时公平对象是相对推进速度，与按字节公平有别。参见[核心契约](../zh/CORE_CONTRACT.md)的 C6 异构系数变体。

**手算反例。** 某核执行 1 GFLOP、读 10 MB，设备 200 TFLOP/s、1000 GB/s，理想耗时 10 μs，独占预测 20 μs。在完全可共驻、流量均匀、无其他干扰时，一个核平均需要 500 GB/s，两个同时各需 20 μs，三个同时各需 30 μs。若沿用现有 [calibrate_work](../../infrarig/components/operators/_common.py) 的等效缩放，同时把两种需求放大一倍，两个核并发各需 40 μs。两种模型对单核都能吻合。需要用并发证据判断，不能将所有内部停顿都解释成物理带宽消耗。

**适用性限制。** 平均流量不保证瞬时可共驻。资源消耗、寄存器或 SMEM 的空间占用、依赖等待应分别描述。若竞争改变缓存命中或使原计划失效，单纯重算速率无法恢复真实行为。若两种错峰安排得到相同平均成本却有不同的关键路径，应升级到 C。若改硬件后可能加速超过原有独占上限，也需重新求解计划。

**动态 Shape 与重放。** 已知形状可预编译，运行时组批和专家分布产生的新形状可按需分析。缓存键至少覆盖实现、形状与路由特征、映射、硬件、上下文、假设和后端版本。跨 Tile、Wave、驻留或 Dispatch 边界时重新求解。区分可脱离第三方依赖重放的已物化结果与仍需后端处理的新形状。求解器自身的墙钟成本单独报告，不进入目标虚拟时间。

<a id="review"></a>

## 请下一位 Agent 优先裁决

1. **后端边界。** 是否接受 InfraRig 持有执行计划与设备真相，TileSight 作为首选可选后端？列出一个必须改上游的最小用例，或说明现有接口如何覆盖。
2. **争用语义。** 用同卡双核、GEMM + H2D、无法共驻的两组 CTA 挑战方案 B。单个 Body 时间和总流量还缺什么信息？什么观测会迫使我们切到 C？
3. **未知 Mapping。** 只有模型配置和硬件规格时，怎样生成有依据的合法候选，区分当前框架最可能选择的实现与理论最优实现？如何在计划不确定时报告收益范围？
4. **预测证据。** 逐字段审计 5090 D 参数、编译信息、上游硬件预设及经验残差的来源。对于无法独立验证的参数，哪些需要用情景扫描而非点估计？
5. **验收顺序。** 建议 T1 GEMM 形状与 Wave → T2 FlashMLA Split → T3 GEMM 与 H2D 争用 → T4 Grouped MoE 路由倾斜 → T5 Exact-V 与 FP4 PV。T3 优先验证单独运行等价、异卡互不干扰、同卡带宽守恒、动态降速与恢复、驻留限制和无重复计费。请指出应调整的顺序和缺失的反例。

建议评审按“已核实事实、支持或反对的方案、最小反例、能改变判断的证据”反馈。当前目标是收敛契约和验证问题，具体接口与实现仍留待讨论。

## 复核入口

- 项目约定见[贡献指南](../zh/CONTRIBUTING.md)、[工程组织](../zh/DEVELOPMENT.md)与[核心契约](../zh/CORE_CONTRACT.md)。系统级组件优先在工作区验证，避免在内核中加入特定模型或 GPU 分支。
- 本机用户工作区在 `%USERPROFILE%/.gemini/antigravity/worktrees/InfraGYM/whitebox_simulation_serving/qwen4_serving_sim/`。检查 `model_v3.py`、`eval_full.py` 与 `bench_real_full.py`。交接时模型文件 SHA-256 前 12 位为 `4F6FF5B74395`。
- 本机时间序列与反事实重放在 `%USERPROFILE%/.codex/visualizations/2026/12/17/01a28337-dd70-7560-b31a-9d0b9dafe1e6/`，含 `qwen4-audit.html`、`qwen4-512k.csv`、`replay_audit.py`。脚本接收 InfraRig 仓库根目录与上述 `whitebox_simulation_serving` 目录。历史 FP4 PV 实测见同机 `ai-systems-cookbook/docs/QWEN4_WSL2_SGLANG.md` 第 7 节。这些材料位于仓库之外。
- 上游复核入口为固定提交的 [GEMM](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/program/examples/gemm.py)、[FA3 / FA4](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/examples/fa3_fa4_schedule_modes.py)、[FlashMLA](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/examples/flashmla_decode.py) 与 [modeling 测试](https://github.com/tile-ai/TileSight/tree/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/tests)。没有完成 TileSight 与 InfraRig 联合仿真，本文不对该组合的精度作承诺。
