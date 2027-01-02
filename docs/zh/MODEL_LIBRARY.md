<div align="center">

中文 | [English](../en/MODEL_LIBRARY.md)

</div>

# 多尺度标准模型库与局部细化

InfraRig 采用 **Python Workspace + 可组合组件 + `@subsystem` 装饰器 + 编译式装配** 的架构：运行库负责稳定组件行为、异构硬件资源组（`device` / `node` / `gpu` / `gpu_node`）、命名空间封装与契约校验；完整服务拓扑、专家放置、通信选路、负载条件和局部细化策略由工程师或 Agent 在独立 Python 工作区中自由编排。框架版本、实测标定包与适用范围随具体实验或工作区管理，不硬编码进标准目录。

标准库同时服务于部署前的白盒推演与部署后的轨迹诊断。工程师应能仅凭硬件规格、算法与实现描述、负载和显式假设比较方案。Agent、目标机实测与标定包都是可选输入。组件使用见[工作区指南](WORKSPACE.md)，研究目标见[项目原理](INFERENCE_SIMULATION_PRINCIPLES.md)，交付计划见[路线图](ROADMAP.md#predictive-track)。

## 先从用户工作区开始

标准模型库与用户工作区的职责划分如下（完整分工与交互示意图见[工作区指南](WORKSPACE.md#设计模式与职责边界)）：

- **标准模型库负责**：`infrarig.library` 与分层包 `infrarig.library.blocks` 中的版本化组件（算子、执行流、卡级调度与缓存、通信与集群控制、流量源）、异构硬件抽象（`DeviceSpec`、`GPU`、`NPU`、`TPU`、`NodeSpec`、`device`、`node`）、纯数据量化与架构推导（`DType`、`QuantPolicy`、`ModelArch`、`derive_layer_params`、`MemoryBudget`、`estimate_memory_budget`）、算子微基准标定库（`CalibrationStore`、`BenchPlan`、`build_bench_plan`、`run_microbench`）、`Workspace` / `@subsystem` 编译装配、静态契约校验、`refine` / `expand` 局部展开以及统一 CLI 重放。
- **用户工作区负责**：系统整体拓扑、卡数与硬件参数、专家放置与选路逻辑、`@subsystem` 局部接线、多粒度混合展开决策、负载与故障注入，以及通过 `Workspace(extra=...)` 隔离验证的自定义运行时行为。

运行 `python -m infrarig.library` 查看当前已注册的 **62** 个组件契约、所属结构层级（`layer`）与详细参数说明（`param_specs`），运行 `python -m infrarig.library --layer operator` 按层级检索，运行 `python -m infrarig.library <block>`（例如 `python -m infrarig.library grouped_moe_op@1` 或 `python -m infrarig.library live_kv_migrator@1`）查询单个积木契约，运行 `python -m infrarig.library --templates` 查看公共资源与构图模板（`device@1`、`node@1`、`gpu@1`、`gpu_node@1`、`paired_windows@1`、`execution_device@1`、`routed_device@1`）。可直接复制[独立算子流](../../examples/operator_stream.py)、[多卡 MoE](../../examples/moe_ep.py)、[异构硬件混合 MoE 服务](../../examples/hybrid_moe_serving.py)、[连续组批](../../examples/continuous_batching.py)、[闭环多轮混部](../../examples/closed_loop_serving.py)、[分层缓存](../../examples/tiered_kv_cache.py)、[MoE TBO](../../examples/moe_tbo.py)或[PD 分离](../../examples/pd_disagg.py)到仓库外空目录修改拓扑并运行。

标准化能力体系按 7 层结构尺度统一组织，支持**零实测先验推导 + 可选微基准标定 + Roofline 上限分析**：
- **异构硬件（亚卡资源级 / 卡级 / 节点级）**：[infrarig/library/hardware](../../infrarig/library/hardware) 定义亚卡原语 `ComputeUnitSpec` / `MemoryTierSpec` / `DispatchSpec`、统一抽象基类 `DeviceSpec` 与 `NodeSpec`，内置 `GPU`（统一 `compute` 争用）、`NPU`（Cube + Vector 解耦）、`TPU`（MXU + VPU + 编译态低发射），支持单节点混部异构加速卡。
- **去厂商化数据类型与架构推导**：[infrarig/library/quant.py](../../infrarig/library/quant.py) 提供可扩展 `DType`（内置 `FP32` / `FP16` / `BF16` / `FP8` / `INT8` / `Q8_0("17/2")` / `NVFP4("9/2")` / `MXFP4("17/4")` / `W4A16_G128("33/8")`）与作用域规则 `QuantPolicy` / `QuantRule`（含 `QuantPolicy.from_hf_config()` 自动解析 `compressed-tensors` / `modelopt` / `fp8` / `awq` / `gptq` 的 `quantization_config` 与 `ignore`）；[infrarig/library/arch.py](../../infrarig/library/arch.py) 提供 `ModelArch.from_hf_config`（支持 `attn_output_gate` / `output_gate_type`、滑窗/稀疏索引器几何、解耦 `moe_layers` / `dense_ffn_layers`、`moe_latent_size` 隐空间 MoE、`ssm_heads`/`ssm_head_dim`/`ssm_d_state` Mamba-2 键映射与 `hybrid_override_pattern` / `first_k_dense_replace`）、`ModelArch.effective_kv_page_size()`（自动推导压缩索引器有效页对齐）、`EfficiencySpec.roofline()`、`derive_layer_params()`（混合精度或 Latent-MoE 下自动拆分 `moe_latent_proj` 与 `shared_ffn`，稀疏索引器自动启用 `include_pv=False` 并导出 `indexer_kv_bytes_per_token`）以及全栈显存与主机锁页内存预算 `estimate_memory_budget()` / `MemoryBudget`（自动计入 `indexer_kv_bytes`，支持 `recurrent_state_factor`、精确 `usable_capacity_bytes` 覆盖、`DraftMemorySpec`、`GraphCaptureMemorySpec` 设备图捕获池解析预算与 `host_memory_bytes` / `offload_weight_bytes` 锁页溢出预警），统一对接任意 `DeviceSpec`。
- **可复用算子微基准标定**：[infrarig/library/calibration.py](../../infrarig/library/calibration.py) 提供 `CalibrationStore`、`BenchPlan`、`build_bench_plan()`、`run_microbench()`、`make_pytorch_runner()` 与 CLI（`python -m infrarig.library.calibration inspect|run`），支持命中 CSV 时生成校准 `Flow`、未命中自动回退几何 Roofline 公式。
- **分层算子与系统组件**：算子级 `gemm_op@1`、`gqa_attention_op@1`（支持 `kv_budget` 滑窗/Top-K 稀疏、`tile_union_factor` 块稀疏并集放大、`kv_stride` 压缩索引器、`include_pv=False` 纯评分模式、`topk_select_budget` 选页开销、`sparse_gather_mbu_bps`、`sector_bytes` 事务粒度对齐与多请求精确切片/均衡二次项）、`linear_attn_op@1`（GDN/Mamba $O(1)$ 状态）、`grouped_moe_op@1`（Coupon Collector + 共享专家 + 路由倾斜 + 可选 `sector_bytes` 激活对齐与同步 EP 热点 `straggler_factor`）、`expert_cache_op@1`（CPU/GPU 混合 MoE 专家 LRU 缓存、可选 `stateful_warmup` 跨步驻留热身、`cold_max_rate`/Little's Law 在途封顶与 `flow_weight` 共享 `link` 隔离）、`elementwise_op@1`、`attention_op@1`、`curve_op@1`、`roofline_op@1`、`expert_stage@1`、`expert_work@1`、`batch_fork@1`、`batch_join@1`、`step_finish@1`（资源角色统一为 `compute` / `memory`）；执行流级 `host_thread@1`、`request_ingress@1`（HTTP/Tokenizer/IPC 前端主机流）、`launch_overhead_op@1`（支持分离的 `prefill_fixed_host_ns` / `decode_fixed_host_ns`）、`command_ring_buffer@1`（有限深度 Host–GPU 提交环形队列、拆分主机开销与可开关显式同步栅栏）与流水线分段模板；卡级 `continuous_batcher@1` / `serving_batcher@1` / `cached_serving_batcher@1` / `spec_batcher@1`（无前缀缓存独立 Draft + Verify） / `spec_serving_batcher@1`（含前缀缓存 Draft + Verify，`use_cache=False` 自动切换 `spec_batcher@1`，四个服务级组批器支持 `assume_prefilled=True` 分离/迁入目标端直接 Decode 模式，原生上报 `peak_kv_pages_used` / `peak_kv_pool_pages_used` / `peak_active_kv_tokens` / `peak_running_seqs`）、`state_pool_gate@1`（混合递归状态槽池准入与前缀检查点开关）及 `prefix_cache@1` / `tiered_cache@1`（支持命中阈值与异步 L1→L2 回写及辅助状态字节） / `radix_prefix_cache@1`（`/` 分段 Radix 树最长前缀部分命中、叶子优先 LRU 驱逐、可选 `evict_granularity="page"` 页级尾裁剪与尾部按需恢复、可选 `lazy_branch_checkpoint=True` 惰性分叉检查点、L1/L2 分层恢复与可选耦合 `aux_state_capacity` 混合循环状态槽驱逐）、`admission@1` / `staging@1` / `compute@1`；通信级 `topk_router@1`、`barrier@1`、`p2p_link@1`、`rdma_path@1`、`rdma_compute_path@1`、`all_reduce@1`、`all_reduce_compute@1`（均支持可选 `protocol_steps` / `ack_overhead_bps`，`all_reduce*` 另支持 `rank_skew_ns`）、`hier_collective@1`（2D NVLink+IB 分层集合通信与 Chunk 流水，另支持 `protocol_steps_intra` / `protocol_steps_inter` / `ack_overhead_bps` / `rank_skew_ns` / `straggler_factor` / `inter_traffic_scale`）、`kv_transfer@1`（挂接 `kv_transfer_report` 拆分 `prealloc_queue` 与 `transfer_queue` 双队列指标）、`batch_transfer_op@1`（步级卸载/嵌入搬运，与 `tiered_cache` 共享物理链路争用）；集群控制与路由 `rate_control@1`、`qos_controller@1`（延迟遥测闭环 BE 压制控制器）、`qos_escalation_controller@1`（持续违约升级触发在线迁出）、`fault_profile@1`（时间序列链路降级/断网/恢复注入器）、`live_kv_migrator@1`（两阶段在线 KV 迁移与超时/满池零泄漏回退）、`pd_router@1` / `pd_prefill_endpoint@1` / `pd_decode_endpoint@1`（`xPyD` PD 分离路由、D 端前缀共享与联合 TTFT/TPOT Goodput）；可配置开环/闭环流量源 `open_workload@1`、`closed_loop_source@1`、`request_source@1`（支持可选 `ingress_ns_per_token`）、`operator_source@1`、`cache_driver@1`、`comm_driver@1`、`migration_driver@1`（独立迁移基准驱动）。

## 局部细化与固定时长流水线示例

在项目目录或安装了开发包的环境中运行 `python -m infrarig.library`，输出 JSON 格式的版本化组件目录，列出输入输出、单位、资源角色、成本归属、可表达行为、所需参数和适用假设。`describe()` 和 `components()` 读取同一份[注册表](../../infrarig/library/catalog.py)。

下面的合成例子使用一个共享出口，第一段搬入数据，第二段计算期间发起下一次搬运。把第二段的 `3 ns` 计算移到主机提交之后，总工作量保持不变；第三次运行再展开段间发射间隙。

```python
from infrarig.analysis import summarize
from infrarig.library import components, paired_windows, refine

coarse = paired_windows(
    [[["load", 7, 8, 0], ["next", 9, 8, 6]]],
    workers=("load", "next"), link="bus", capacity=2,
)
tail = refine(coarse, "next", {"post_submit_compute"}, {"tail_ns": 3})
burst = refine(tail, "next", {"launch_gaps"}, {"segments_ns": [[1, 1]] * 3})
for model in (coarse, tail, burst):
    run = model.build(components()).run()
    assert run.reason == "Completed" and run.states["driver"] == 2
    print(run.now, summarize(run.spans)["overlap_ns"])
```

依次得到 `24 0`、`24 3`、`26 2`（单位 `ns`）。`model.save(path)` 生成标准 [Schema v1 模型文档](CORE_CONTRACT.md#11-模型-json-manifest-格式)，可通过 `Model.load(path).build(components()).run()` 重放，组合模板不依赖专用执行引擎。

> **组件颗粒度区分**：`job@1` / `overlap` 固定时长模板（每个实例允许一笔在途工作）适合预取与发射窗口对齐研究；动态服务与算子归因模型可直接接收 token 数、专家路由分数、batch 形状与 FLOP/访存字节。

## 多尺度模型库的三个正交维度

标准模型库将“搭什么结构”“模拟到多细”和“参数从哪来”拆成三个相互独立的维度。

### 1. 结构尺度

推理系统跨越从单个算子到多机网络的多层对象。模型库提供可嵌套组合的层级积木，同时允许线程、执行流和通信路径跨越包含层级引用同一个物理资源；凡是存在竞争的共享硬件或内存池，在编译后的仿真图中必须映射到唯一的物理资源身份。

| 结构层级 | 标准建模对象 | 关键物理身份与共享争用 |
|---|---|---|
| 算子级 | GEMM / GroupGEMM、Attention（Prefill / Decode）、MoE 专家计算、量化/反量化、经验代价曲线 | 计算量（FLOP）、必经访存字节（B）、算子路径与形状效率 |
| 线程与执行流级 | 主机准备线程、异步提交队列、CUDA Stream、跨流事件依赖 | 流内 FIFO 次序、并发在途窗口、主机提交与设备实际起跑的偏序 |
| 亚卡资源级 | SM / 计算份额、HBM 容量池与带宽、Copy Engine | 同卡多流或多算子并跑时的算力、显存带宽与搬运通道争用 |
| 卡级 | GPU 实例、分页 KV Cache、专家权重缓存、混合状态槽、本地组批调度器 | 显存容量预算、缓存命中/回读/驱逐、在途读写租约生命周期 |
| 节点级 | CPU / NUMA、Host DRAM 固定页与可分页池、PCIe 根复合体、卡间 NVLink/PCIe 互连、RDMA NIC | 主机暂存带宽、多卡共享 PCIe 上行或共享网卡出口 |
| 通信与集合通信级 | P2P 传输、异步 KV 搬运、AllToAll（EP Dispatch / Combine）、AllReduce（TP） | 多跳链路联合速率上限、扇出分片传输与多源汇合屏障 |
| 网络与集群级 | 交换机端口/脊叶带宽、跨实例路由器、延迟负载快照、动态故障与降级控制器 | 热点端口拥塞、陈旧负载视图、链路降级、实例掉线与超时切流 |

### 2. 行为精度

同一个结构对象在目录中可以拥有多个从粗到细的变体，整个系统允许不同区域采用不同精度。例如一张 GPU 在不同研究问题下可选用：

- **整卡吞吐或分段服务曲线**：适合快速扫描集群级配比或粗筛请求路由。
- **阶段级计算与通信模型**：区分 Prefill、Decode 与数据传输阶段，忽略亚卡内部发射细节。
- **Roofline 算力与显存带宽耦合模型**：由运行时批次形状动态计算 FLOP 与访存需求，通过耦合 `Flow` 同时受限于 SM 算力和 HBM 带宽。
- **多 Stream、Copy Engine 与缓存块生命周期模型**：展开主机准备、异步提交队列、拷贝流、计算尾部/间隙与 `SlotCache` 租约，用于诊断重叠缺失、暂存阻塞或缓存回读竞争。

### 3. 证据与适用范围

相同的组件拓扑可以绑定不同来源的参数包：理论硬件峰值、单算子微基准、端到端校准曲线，或用于探索边界的显式假设值。模型迁移到新硬件、新框架版本或新并发区间时，组件结构与连接契约可以直接复用，带宽、启动开销、效率系数和重叠前提必须重新核验并标注来源。

[v0.2A 参考实现](ANALYTICAL_MODEL.md#reference)提供 `execution_device@1`、逐域放置、有限计划、原生有理数子核屏障求解（[subcore.py](../../infrarig/library/subcore.py)）以及历史可选 TileSight 对照适配器。

## 面向事前预测的模型要求

当前版本支持 [Matmul 与 GroupedMatmul](../../infrarig/library/matmul.py) 的显式后端选择。[routed_device](../../infrarig/library/analytical.py) 接收按批次物化的投影并复用路由与集合通信端口。未定价形状由工作区接管。自动探索与跨硬件预测精度仍待验证。详见[适用范围](../research/zh/T4_T6_RESULTS.md)。

### 对照同一算法的不同实现

| 建模问题 | 组件应说明的内容 |
|---|---|
| 算法需要完成什么工作？ | 给出输入形状、数学语义、有效工作量和质量约束。说明哪些工作由输入内容或运行状态决定 |
| 实现如何改变工作？ | 列出分块、融合、重排、量化、填充、临时存储和同步的增减。分别记录存储、计算与累加精度 |
| 硬件如何执行？ | 标明共享资源身份、可重叠条件、容量限制与代价归属。区分规格上限、推导量、效率假设与校准值 |

对每项优化同时写出节省和新增的成本，检查哪一项可能改变关键路径。若模型只允许单调加速，说明在什么假设下成立、遗漏哪些反向代价。例如只调整 PV 峰值倍率可以估计理想算术收益，尚不足以推荐需要动态量化和重排的 FP4 实现。

<a id="provider-contract"></a>

### 新增算子与后端的评审标准

按[两层公共 IR](ANALYTICAL_MODEL.md#ir-boundary)评审后续模型。下列 F0–F4 描述可提供的信息，不是现有注册表的必填字段，也不代表实测可信度。

| 信息范围 | 能回答的问题 | 需要补充信息的情形 |
|---|---|---|
| F0 固定时长 | 独占耗时、排队 | 判断带宽竞争需要服务量 |
| F1 整核服务量与独占上限 | 平均带宽约束下的粗筛 | 判断共驻需要空间占用和域绑定 |
| F2 独立工作组 | 驻留、尾波、局部争用 | 错峰重叠敏感时需要分阶段需求 |
| F3 分阶段工作组 | 阶段依赖、资源切换、局部重叠 | 融合或复用改变成本时需要实现细节 |
| F4 后端私有细节 | Tile、访问轨迹与流水的局部求解 | 物化时标明哪些信息保留到 F0–F3，哪些只用于诊断 |

- **工作区**选择拓扑、设备、实现和映射。算子微架构成本优先使用原生有理数提供者（如 [subcore.py](../../infrarig/library/subcore.py)）或自定义 Python 函数（历史可选 TileSight 适配仅作回归对照保留）。注册只需声明适用条件、输入输出、证据和能力缺口，内核与公共消息不持有后端对象。
- **逻辑算子**声明动态形状来源、数据身份与质量约束。Matmul 和 GroupedMatmul 是首批验证对象。归约、逐元素、收集与分散、布局、量化及搬运首先表达语义，具体指令和流水留在实现中。
- **适配器**说明同一次计算由哪个模型计费。整核与分片、启动与内部操作、有效与填充计算分开核对。保留从逻辑工作到实际资源的映射和求值来源。替换实现时用同一工作区、负载与质量约束比较，改变设备时重新验证映射合法性。
- **信息缺失**按未知处理。只有固定时间时，不能据此宣称可共驻。指出缺失的属性，选择更细模型、明确的串行与重叠情景，或保留未决。即使详细后端只导出整核摘要，重放也只能依赖已导出的信息。

### 混合保真度与局部替换

快速筛选可从理想 Roofline 开始，逐步引入架构感知的解析估计、分块与资源驻留分析、更细的执行流水线。实测标定或轨迹重放提供另一种证据来源，其外推范围需要单独核验。结构尺度、行为保真度与证据来源彼此独立。一个子系统可以采用细粒度解析模型，其他区域继续使用粗模型。

优先展开会改变候选可行性、排序或选型损失的局部。替换时保持端口语义、外部请求和共享资源身份可比，说明物理工作量为何变化，避免父子重复计费。保留粗模型，对照预测改善与每个设计点的仿真成本。

<a id="sufficiency"></a>

### 如何评审一次简化或细化

在用户工作区保留最简单的可比基线。以下检查用于[下一轮对照](ROADMAP.md#sufficiency)，沿用现有端口和计划契约。

| 检查 | 比较与处理 |
|---|---|
| 实现能否区分 | 固定逻辑输入，对照实际发射量、转换、访存事务、依赖与可在途工作。若两个候选给成本模型的输入相同，标出丢失的差异。共同乘一个效率系数无法恢复排序 |
| 子系统能否封闭求解 | 对无外部反馈的子图，先比较解析式与事件展开。检查下游可见的完成时刻、资源占用、释放与可见性。动态回填、争用变化或独立释放可能影响后继时，保留必要事件。用 [T3i/k/m](ANALYTICAL_MODEL.md#acceptance) 作反例 |
| 局部变化能否影响服务 | 核对实际调用形状和次数、共同背景耗时、重叠与关键路径。保持外部请求一致，允许排队反馈改变批次。检查逐请求指标与可行性，避免把微基准差值直接乘以层数当作服务收益 |
| 细节是否值得保留 | 对照收益方向、幅度、反转条件、推荐覆盖率与选型损失，同时记录新增参数来源、构图及求解耗时。简化达标就保留粗模型。若证据不足，记录适用范围、失效反例及能区分解释的测量 |

**从局部到整图。** 在工作区记录计划的形状、出现次数、输入所在设备、同步范围和等待者。替换元数据路径时，检查主机何时能继续提交、已有设备工作能否重叠，以及等待是否转移到其他调用。按相同外部请求重放候选，分别报告局部耗时变化与服务收益。参见[主机开销对照](../research/zh/SUFFICIENCY.md#host)。

### 候选筛选与唯一推荐分开评分

对同一质量与资源约束下的可行集合 $X$，用预测时间 $\hat T$ 和事先声明的容差 $\epsilon$ 得到保留集合 $S=\{x\in X:\hat T(x)\le(1+\epsilon)\min_X\hat T\}$。也可预先指定固定 K 和并列处理方式。固定实现选分块、固定分块选实现和联合搜索分别定义 $X$。

- 若要求唯一推荐，多个并列候选记为弃权，报告覆盖率。弃权时选型损失未定义。
- 若允许实机复测整个集合，报告候选缩减率 $1-|S|/|X|$、实测最优命中情况，以及按同口径正耗时 $T$ 计算的最低损失 $\min_S T/\min_X T-1$。若允许任选一项，另报最高损失 $\max_S T/\min_X T-1$。没有完整可比实测时，标明参照范围和未知项。
- 对照事先选定的简单策略和相同复测预算的筛选方法。将构图、求解与复测开销分列。候选数缩减不能直接换算为设备时间节省。见[联合选型复盘](../research/zh/SUFFICIENCY.md#joint)。

<a id="prediction-evidence"></a>

### 预测所用证据与验证范围

实验前声明目标硬件、软件版本、工作负载和留出范围。对照以下三种模式分别报告结果。

| 模式 | 预测阶段允许的证据 |
|---|---|
| 纯解析（Pure Analytical） | 硬件规格、算法、源码、解析推导与明确的未拟合假设。不得以性能实测拟合或挑选模型、参数 |
| 目标零标定（Zero-shot Target） | 可复用其他系统的经验先验，注明来源和迁移假设。目标系统的性能观测只在冻结预测后用于评分 |
| 目标已标定（Calibrated） | 可用目标机微基准或历史轨迹拟合。记录命中、插值、回退和外推范围，留出独立条件评分 |

没有加载 CSV 不能证明零标定。若根据目标性能实测选择了分支、效率或固定开销，须披露该依赖并归入目标已标定。只对部分组件做过目标标定时，整图按已标定报告，另列各组件的来源。`EfficiencySpec.roofline()` 描述理想速率，默认 `EfficiencySpec()` 给出固定利用率先验。二者的仿真耗时比不能充当硬件实测利用率。

| 验证范围 | 所需检验 |
|---|---|
| V0 数学与实现 | 手算工作量、单位、容量与资源守恒 |
| V1 物理趋势 | 改变带宽、并发或依赖，验证在声明的假设下瓶颈如何转移 |
| V2 未见形状 | 隔离目标形状，检验代价与趋势 |
| V3 未见优化 | 先预测再揭示实现对照结果，检验收益方向、幅度和排序 |
| V4 未见硬件或系统 | 整体留出目标设备或框架，比较纯解析与迁移先验的预测表现 |

V0–V4 描述证据覆盖范围，须同时注明预测模式。对固定负载与服务目标，记录绝对误差、相对基线的收益误差、方向正确率、Top-K 命中率、选型损失与搜索成本。报告有效样本数和并列、无法判断的比例。没有独立实测时只给出条件性预测与未验证项。

## 领域端口与消息契约

为了让下游算子、缓存和网络根据动态组批、序列长度与路由决策实时计算资源需求，标准模型库在底层 `job@1` 之外提供面向推理领域的端口契约。外部 JSON 载荷采用可序列化的标量与元组，不传输可执行代码；运行期对象引用（`ObjectRef`）与租约一律由仿真内核签发。

| 端口契约 | 状态 | 核心载荷字段 | 用途与边界 |
|---|---|---|---|
| `token_batch@1` | 已实现 | `(id, tokens_by_rank, B, scores?)` | 外部或上游向路由器输入批次号、各源 rank token 数、每份激活字节及可选逐 token 专家分数 |
| `routed_plan@1` | 已实现 | `(id, B, placement, counts, traffic, load, assignments, phase)` | 携带专家放置、源到专家与源到目标 rank 计数矩阵及阶段名，支持 `fanout=True` 扇出 |
| `collective_ack@1` | 已实现 | `(plan, phase, src, dst)` | 通信路径或专家算子完成本阶段后向汇合屏障（`fanin=True`）提交按坐标核对的回执 |
| `operator_work@1` | 已实现 | `(id, FLOP, B)` | 主机提交线程与 Roofline 算子之间传递标量算力与访存需求 |
| `capacity@1` | 已实现 | `B/ns` | `rate_control@1` 在指定时刻调整受控 `flow` 资源的有效带宽 |
| `request@1` | 已实现 | `(req_id, prompt_tokens, max_new_tokens, prefix_key, kv_bytes_per_token, slo_ns)` | 外部时间表或标准流量源向 `continuous_batcher@1` / `serving_batcher@1` 提交推理请求 |
| `request_done@1` | 已实现 | `(req_id, prompt_tokens, generated_tokens, prefix_key, first_token_ns, completed_ns)` | 调度器在请求生成完毕后扇出回执，驱动闭环下一轮、释放 `state_pool_gate@1` 状态槽并计算含前端与排队在内的端到端 TTFT 与超时率 |
| `session@1` | 已实现 | `(session_id, turns, base_prompt, new_prompt_per_turn, max_new_tokens, think_time_ns, prefix_key, kv_bytes_per_token, slo_ns)` | 外部向 `closed_loop_source@1` 注入多轮对话 / Agent 闭环会话 |
| `batch@1` | 已实现 | `(batch_id, prefill_tokens, decode_tokens, cached_tokens, active_seqs, total_kv_tokens, prefill_slices?)` | 统一混合批次语义：单步同时携带 Prefill 分块与 Decode 序列工作量（可选第 7 项 `((p_i, c_i), ...)` 用于多请求精确二次项注意力），供下游算子分相求解 |
| `step_done@1` | 已实现 | `(batch_id, status)` | 迭代步完成回执（`ok` / `preempted` / `failed`），推进请求进度并释放完成请求的 KV 租约 |
| `cache_op@1` | 已实现 | `(op_id, action, key, units, bytes)` | 向 `prefix_cache@1` / `tiered_cache@1` 发送 `get` / `put` / `probe` / `pin` / `unpin` / `evict` 缓存操作 |
| `cache_slice@1` | 已实现 | `(op_id, key, outcome, units, transferred_bytes, ref, version)` | 分层缓存返回的命中/回读/租约结果，`ref` 由仿真内核签发，杜绝提前读取未就绪块 |
| `comm_op@1` | 已实现 | `(op_id, bytes)` | 向 `all_reduce@1`、`all_reduce_compute@1` 与 `kv_transfer@1` 提交字节级集合通信或点对点 KV 传输请求 |
| `migration_req@1` | 已实现 | `(mig_id, kv_tokens, remaining_tokens, prefix_key, kv_bytes_per_token, slo_ns, aux_state_bytes)` | 由 `migration_driver@1` 或 `qos_escalation_controller@1` 向 `live_kv_migrator@1` 提交在线 KV 迁移请求 |
| `routed_pd_req@1` / `routed_pd_done@1` | 已实现 | `(instance_id, req, xfer_bytes)` / `(instance_id, req_done)` | 在 `pd_router@1` 与 `pd_prefill_endpoint@1` / `pd_decode_endpoint@1` 之间携带实例号、请求载荷与增量 KV 传输字节数 |
| `job@1` / `credit@1` / `handoff@1` / `consumed@1` | 已实现 | `(id, prepare_ns, bytes, compute_ns)` 等 | 用于有界暂存流水线及双阶段异步窗口模型 |

## 标准组件族与多卡 MoE 组合基准

`infrarig/library` 按独立职责组织组件族与硬件资源模板，业务拓扑（如多节点 MoE、PD 分离）不再作为黑盒函数写死进运行库，而是由用户在工作区组合：

| 结构层级 (`layer`) | 代码子包（`components/` & `library/blocks/`） | 已交付组件与资源抽象（目录共 `62` 个组件） | 端口与物理资源绑定要点 |
|---|---|---|---|
| **1. 算子级** (`operator`) | `operators/` | `gemm_op@1`、`gqa_attention_op@1`（含 `v_head_dim`/`shared_kv_latent`/`kv_budget`/`kv_stride`/`include_pv`/`tile_union_factor`）、`linear_attn_op@1`、`grouped_moe_op@1`、`expert_cache_op@1`、`elementwise_op@1`（含可选 `fixed_ns` 微核发射/钩子固定底噪）、`batch_fork@1`、`batch_join@1`、`step_finish@1`、`roofline_op@1`、`attention_op@1`、`curve_op@1`、`expert_stage@1`、`expert_work@1` | 统一绑定去厂商化 `compute`（`FLOP/ns`）、`memory`（`B/ns`）与共享卸载 `link`（`B/ns`）；可串联/并联的算子采用 `work (batch@1) -> next (batch@1, fanout=True)` 透传，精度倍比 `precision_mult` 映射到同一物理计算引擎 |
| **2. 线程与执行流级** (`execution`) | `execution/` | `request_ingress@1`（HTTP/分词/IPC 前端）、`launch_overhead_op@1`（Eager vs Device Graph + 分阶段主机固定开销）、`command_ring_buffer@1`（有限深度 Host–GPU 提交环形队列与显式同步栅栏）、`host_thread@1`；`fork_join@1`、`submit_tail@1`、`submit_burst@1`、`pair_sequence@1` | 基于 [StreamQueue](../../infrarig/components/execution/stream.py) 与 `CapacityResource` 槽池维护流内 FIFO、提交背压、同步空泡与共享主机周期争用 |
| **3. 亚卡资源级** & **4. 卡级** (`device`) | `library/hardware/` + `device/` | 亚卡原语 `ComputeUnitSpec` / `MemoryTierSpec` / `DispatchSpec`；卡级 `DeviceSpec` ABC、`GPU`、`NPU`、`TPU`；运行积木 `continuous_batcher@1`、`serving_batcher@1`、`cached_serving_batcher@1`、`spec_batcher@1`（无前缀缓存两阶段 Draft + Verify）、`spec_serving_batcher@1`（含前缀缓存两阶段 Draft + Verify）、`state_pool_gate@1`、`prefix_cache@1`、`tiered_cache@1`、`radix_prefix_cache@1`、`admission@1`、`staging@1`、`compute@1` | 封装 [SlotCache](../../infrarig/components/device/cache.py) 与固定槽位状态池租约；`DevicePorts.compute(op_kind)` 按设备架构把算子路由至共享 `compute`（GPU）或解耦 `cube`/`vector`（NPU）、`mxu`/`vpu`（TPU） |
| **5. 节点级** | `library/hardware/` | `NodeSpec` / `node@1`（支持同构与异构多卡混部）、`gpu_node@1` | 统一挂载节点内设备集合、机内互连 `local`、独立网卡方向 `tx`/`rx` 与主机 `host` |
| **6. 通信与集合通信级** (`comm`) | `comm/` | `topk_router@1`、`barrier@1`、`loopback@1`、`p2p_link@1`、`rdma_path@1`、`rdma_compute_path@1`、`all_reduce@1`、`all_reduce_compute@1`、`hier_collective@1`（ASTRA-sim 2D 分层集合通信 + Chunk 流水 + 协议阶跃/偏斜/热点与跨机缩放）、`kv_transfer@1`（`kv_transfer_report` 双队列拆解）、`batch_transfer_op@1`（步级卸载搬运） | 支持 $\alpha$-$\beta$ 分段总线效率曲线、协议启动时延阶跃、纯链路反向 ACK 开销、单次多卡发射偏斜、机内/机外双链路重叠、可选 `compute` 算力争用、`kv_pool` 预分配与网络传输双队列观测以及步级 `batch@1` H2D/D2H 链路争用；业务拓扑留在用户工作区（见 [moe_ep.py](../../examples/moe_ep.py)、[moe_tbo.py](../../examples/moe_tbo.py)、[pd_disagg.py](../../examples/pd_disagg.py)、[colocation_and_cluster.py](../../examples/colocation_and_cluster.py)） |
| **7. 网络与集群级** (`cluster`) | `cluster/` | `rate_control@1`（外部指令调容）、`qos_controller@1`（延迟遥测闭环 BE 压制与滞回恢复）、`qos_escalation_controller@1`（持续违约升级迁出）、`fault_profile@1`（时间序列降级/断网/恢复注入器）、`live_kv_migrator@1`（两阶段在线 KV 迁移与超时/满池零泄漏回退）、`pd_router@1`、`pd_prefill_endpoint@1`、`pd_decode_endpoint@1`（`xPyD` PD 分离路由与 D 端前缀共享） | 配合 `ResourcePolicy`（`shared` / `fatpipe` / `nonlinear` 并发折损）、`Workspace.observe()` 延迟快照与 `assume_prefilled=True` 目标批处理，支撑云原生混部、在线热迁移与 `xPyD` 集群容灾推演（`comm/cluster_control.py` 保留向后兼容重导出） |
| **横切：流量源** (`workload`) | `workloads/` | `open_workload@1`、`closed_loop_source@1`、`request_source@1`（支持可选 `ingress_ns_per_token`）、`operator_source@1`、`cache_driver@1`、`comm_driver@1`、`migration_driver@1` | 多源可同时接入 `serving_batcher@1` / `cached_serving_batcher@1` 的 `fanin` 入口并认领 `fanout` 回执；`migration_driver@1` 驱动独立在线迁移验证 |
| **纯数据建模、标定与集群研究辅助** | `library/quant.py` + `library/arch.py` + `library/calibration.py` + `library/research.py` | `DType`、`QuantRule`、`QuantPolicy`（含 `from_hf_config`）、`EfficiencySpec`（含 `roofline()`）、`ParallelSpec`、`ModelArch`（含 `from_hf_config`）、`derive_layer_params()`、`MemoryBudget`、`estimate_memory_budget()`、`CalibrationStore`、`BenchPlan`、`build_bench_plan()`、`run_microbench()`、`make_pytorch_runner()`、`derive_ep_straggler_profile()`（`EPStragglerProfile`）、`derive_rank_skew_ns()`、`estimate_static_pd_sizing()`（`StaticPDRatioCandidate` / `StaticPDSizingResult`） | 不创建 `Workspace`、不写死拓扑；支持全栈显存核算与溢出预警、CSV 微基准标定回退，以及冗余专家均衡偏斜/跨机流量缩放推导、多卡极值发射偏斜与静态 `xPyD` 配比对照基线 |

### 常用复杂参数格式速查（完整说明见 `python -m infrarig.library <block>`）

| 组件 | 参数 | 格式与边界语义 |
|---|---|---|
| 算子级（`gemm_op@1` / `gqa_attention_op@1` / `linear_attn_op@1` / `grouped_moe_op@1` / `elementwise_op@1`） | `weight_bits` / `kv_bits` / `precision_mult` / `mfu_bps` / `mbu_bps` / `calib_points` | 位宽与精度倍比支持正整数或精确有理数字符串 `'p/q'`（如 `NVFP4='9/2'`、`MXFP4='17/4'`、`W4A16_G128='33/8'`）；`mfu_bps` / `mbu_bps` 为 `1..10000` 基点；`grouped_moe_op@1` 的 `routing_skew_bps` 为 `0..10000`；可选 `calib_points` + `calib_ref_compute_rate` / `calib_ref_memory_rate` 为微基准单层标定锚点（1D `[[tokens, ns]]`、分相 1D `[[phase, tokens, ns]]` 或 2D `[[phase, tokens, kv_len, ns]]`），通过按比例校准 `Flow` 精确还原单跑实测耗时、保留多流算力/显存竞争并沿 Roofline 公式外推 |
| `launch_overhead_op@1` | `graph_max_tokens` / `graph_max_seqs` / `graph_prefill` / `prefill_fixed_host_ns` / `decode_fixed_host_ns` | 设置 `graph_max_tokens > 0` 和/或 `graph_max_seqs > 0`（按 `active_seqs` 批大小捕获，支持投机解码 `bs*(k+1)` 验证图）且满足 `(prefill == 0 or graph_prefill)` 与全部已设上限时使用 `graph_replay_ns`，否则按 `kernels_per_step * eager_per_kernel_ns` 计 Eager 发射开销，并叠加通用 `fixed_host_ns` 与分阶段的 `prefill_fixed_host_ns` / `decode_fixed_host_ns` |
| `command_ring_buffer@1` | `segments_per_prefill` / `segments_per_decode` / `sync_blocking` / `sched_*` / `prep_*` / `post_*` | 绑定有限容量槽池 `cmd_ring`（`pool/slot`），在任意下游 `batch@1 -> step_done@1` 算子链前端拆分 Host 调度/准备/发射/后处理开销，通过单流 FIFO `issue -> segment_done` 建模异步队列背压（`ring_backpressure_ns`）与显式段间同步栅栏（`sync_blocking=True` 记入 `sync_wait_ns` 并暴露 GPU 空泡） |
| `hier_collective@1` / `all_reduce*` / `rdma_compute_path@1` | `collective` / `protocol_steps*` / `ack_overhead_bps` / `rank_skew_ns` / `straggler_factor` / `inter_traffic_scale` | 2D 分层集合通信（`all_reduce` RS→AR→AG、`reduce_scatter`、`all_gather`、`all_to_all`）通过 3 条独立相队列实现防死锁 Chunk 流水；`protocol_steps` 按严格递增 `[[min_bytes>=1, step_alpha_ns>=0]]` 查表切换启动时延；`ack_overhead_bps`（`0..10000`）仅放大物理链路需求而不放大 GPU 归约算力；`rank_skew_ns` 在多卡整次集合通信入口单次施加（不被 `chunks` 重复倍乘）；`hier_collective@1` 另支持 `straggler_factor >= 1` 热点放大与 `inter_traffic_scale in [0, 2]`（`0` 旁路跨机阶段） |
| `grouped_moe_op@1` | `straggler_factor` | 默认 `1`（默认省略）；支持 `int >= 1` 或 `'p/q'` 有理数，仅放大同步 EP 路由专家分支 $T_{\text{routed}} = T \cdot \sigma_{\text{strag}}$（并锚定 1D `calib_points`），保持共享专家 `I_shared` 为本地 `1x` |
| `kv_transfer@1` | `kv_transfer_report` | 不改变输入参数与执行时序，仿真结束自动输出 `completed_ops`、`total_bytes`、`total_prealloc_wait_ns`、`max_prealloc_wait_ns`、`total_transfer_ns`、`max_transfer_ns`、`peak_prealloc_queue`（真正因池满等待的峰值）、`peak_transfer_queue`（在途传输峰值）与 `ops` 明细 |
| `live_kv_migrator@1` / `qos_escalation_controller@1` | `src_step_ns` / `max_precopy_rounds` / `stop_copy_threshold_pages` / `abort_timeout_ns` / `escalate_after_ticks` / `escalate_cooldown_ticks` / `migration_plan` | `live_kv_migrator@1` 绑定 `src_pool != dst_pool` 与单链/3-hop RDMA 路径，源端 `Borrow(READ)` 只读钉住 + 目标池一次性上界预分配，Stage 1 并发拷贝按精确未拷贝字节计费（`max_precopy_rounds=0` 退化纯 Stop-and-copy），Stage 2 冻结计入 `aux_state_bytes` 与单步 `peak_tpot_ns`，超时平局优先 `handoff`、严格超时/满池零泄漏走 `fallback`；`qos_escalation_controller@1` 严格按 `val > high_watermark` 累加 `breach_streak`，触发于第 `k` 周期时抑制 `k+1..k+K`（`K = escalate_cooldown_ticks`） |
| `pd_router@1` / `pd_*_endpoint@1` | `num_p` / `num_d` / `p_policy` / `d_policy` / `affinity_max_load_skew` / `d_shared_prefix_caching` / `d_cache_capacity_pages` / `ttft_slo_ns` / `tpot_slo_ns` | 路由支持 `round_robin` / `least_inflight` / 确定性 `zlib.crc32` `prefix_affinity`（含溢出阈值）；单 Token 请求（`max_new_tokens==1`）直接旁路 D 端与 `kv_transfer@1`；`d_shared_prefix_caching=True` 支持 `'/'` 分层 `#pages` 与扁平键增量传输（配合 `d_cache_capacity_pages` LRU 淘汰），报告拆分 `prefill_only_ttft_ns` / `kv_handoff_ns` / `e2e_ttft_ns` / `decode_tpot_ns` 与联合 `goodput_requests` / `goodput_pct` / `goodput_qps` |
| `qos_controller@1` / `fault_profile@1` | `source_id` / `metric_key` / `high_watermark` / `low_watermark` / `schedule` | `qos_controller@1` 周期轮询延迟 `Snapshot` 并通过 `SetCapacity` 对绑定 BE 流执行乘性压制（`suppress_bps`）与加性滞回恢复（`restore_bps`）；`fault_profile@1` 按严格递增 `[[at_ns, capacity], ...]` 注入链路降级、断网停顿（`0`）与恢复 |
| `request_ingress@1` / `batch_transfer_op@1` | `fixed_cycles` / `cycles_per_token` / `max_worker_rate` / `bytes_per_token` / `max_inflight_bytes` | `request_ingress@1` 在 `request@1` 进入调度器前按 `fixed_cycles + cycles_per_token * prompt_tokens` 消耗主机 CPU 流，支持 `max_worker_rate` 单核速率上限（多核总流 + 单线程 worker 不超单核、并发满速与过载争用）；`batch_transfer_op@1` 在 `batch@1` 流水线上按 `fixed_bytes + bytes_per_token * n_tokens + bytes_per_seq * active_seqs`（支持可选 `alpha_ns`、`max_rate`、Little's Law `max_inflight_bytes / link_latency_ns` 封顶与 `flow_weight`）争用共享物理链路 |
| `expert_cache_op@1` / `batch_fork@1` | `cache_slots` / `routing_skew_bps` / `stateful_warmup` / `cold_max_rate` / `flow_weight` | `expert_cache_op@1` 在共享 `link`（`B/ns`）上按 coupon-collector 激活专家数与倾斜 LRU 命中率（或显式 `prefill_hit_bps` / `decode_hit_bps` 覆盖）计费 H2D 卸载字节及单次 miss 主机开销，支持可选 `stateful_warmup` 跨步驻留热身、`cold_max_rate` 冷穿透上限、Little's Law 在途封顶与 `flow_weight` 需求/预取隔离，并原生报告 `total_expert_fetches` / `total_expert_misses` / `effective_hit_rate` / `total_h2d_bytes`；`batch_fork@1` 将单路 `batch@1` 零耗时扇出到多条并行分支，与 `batch_join@1` 配对表达计算与卸载重叠 |
| `spec_batcher@1` / `spec_serving_batcher@1` / `state_pool_gate@1` | `spec_draft_steps` / `use_cache` / `slots_per_req` / `allow_prefix_cache` | `spec_serving_batcher(..., use_cache=True)` 返回 `spec_serving_batcher@1`（须接线 `cache_req`/`cache_res` 到 `prefix_cache`/`tiered_cache`），设为 `use_cache=False` 或直接调用 `spec_batcher(...)` 返回无需前缀缓存接线的 `spec_batcher@1`；二者均先经 `draft_dispatch` / `draft_done` 执行 `spec_draft_steps` 轮 Draft 前向，再进入目标 `dispatch` 验证；`state_pool_gate@1` 按 `slots_per_req` 占用 `state_pool` 租约并在 `allow_prefix_cache=False` 时剥离前缀键 |
| `open_workload@1` | `profiles` | 非空列表 `[[weight>=1, prompt_tokens>=1, max_new_tokens>=1, kv_bytes_per_token>=1, slo_ns>=0], ...]`，按 `weight` 确定性抽样 |
| `open_workload@1` | `phases` | `mode="phases"` 下的非递减时段表 `[[start_ns>=0, interval_ns>=1, count>=1], ...]` |
| `closed_loop_source@1` | 外部 `session@1` | `[session_id, turns>=1, base_prompt>=1, new_prompt_per_turn>=0, max_new_tokens>=1, think_time_ns>=0, prefix_key, kv_bytes_per_token>=1, slo_ns>=0]` |
| `curve_op@1` | `ref_compute_rate` / `*_points` | 经验查表代理：`[[x>=0, ns>=0], ...]`（`x` 严格递增、`ns` 非递减）；单步 `solo_ns = base_ns + interp(prefill) + interp(decode) + interp(total_kv)`。空表或 `x=0` 贡献 `0`；`0 < x <= x0` 从原点线性缩放（若 `x0==0` 返回 `y0`）；`x > x_last` 按末段斜率外推 |
| `continuous_batcher@1` / `serving_batcher@1` / `cached_serving_batcher@1` / `spec_serving_batcher@1` | `policy` / `allow_mixed_batch` / `assume_prefilled` / `watermark_pages` / `preemption` / `emit_prefill_slices` / `spec_*` | `policy` 支持 `'decode_first' \| 'prefill_first' \| 'fcfs'`；可选 `allow_mixed_batch=False` 强制纯 Prefill 或纯 Decode 批；四个服务级组批器（含 `spec_batcher@1`）均支持 `assume_prefilled=True`（跳过重复 Prefill FLOPs 直接入 Decode，供 PD 目标端与在线迁入端使用）；可选 `watermark_pages` 为运行中 Decode 预留空闲页防准入雪崩；带缓存调度器支持 `preemption='recompute' \| 'swap'`（仅将私有整页换出至下游分层/Radix 缓存并在恢复时按需 L2→L1 换入，上报 `swapped_out_reqs` / `swapped_tokens`）；可选 `emit_prefill_slices=True` 输出 7 元组精确每请求切片；启用 `spec_draft_tokens=k>=1` 时按 `spec_accept_weights` 与 `seed` 确定性采样接受步长 |

### 多卡 MoE 与混合粒度组合示意图

[examples/moe_ep.py](../../examples/moe_ep.py) 展示如何完全在用户工作区内导入标准组件，拼装多节点专家并行拓扑，并在同一张图中对选中的 `GPU 2` 局部展开主机提交线程，其余卡保持粗粒度：

```mermaid
flowchart LR
    R["topk_router@1<br/>fanout 路由计划"] --> D["@subsystem exchange(dispatch)<br/>同卡 loopback / 机内 p2p / 跨机 rdma + barrier"]

    D --> G0["GPU 0 · expert_stage@1<br/>粗粒度 Roofline"]
    D --> G1["GPU 1 · expert_stage@1<br/>粗粒度 Roofline"]

    subgraph GPU2["GPU 2 · @subsystem submitted_expert"]
        P["expert_work@1"] --> H["host_thread@1"]
        H --> OP["roofline_op@1"]
    end

    D --> P
    D --> G3["GPU 3 · expert_stage@1<br/>粗粒度 Roofline"]

    G0 --> C["@subsystem exchange(combine)<br/>反向路径 + barrier fanin 汇合"]
    G1 --> C
    OP --> C
    G3 --> C
```

同一套标准组件同样可以直接组合单卡混合 MoE、分层缓存与长上下文服务流水线：

- **混合 MoE 与算子级归因**：用单卡 `device` 绑定算子管线（`launch_overhead_op` → `elementwise_op` → `gemm_op` → `gqa_attention_op` / `linear_attn_op` → `grouped_moe_op` → `step_finish`），搭配 `tiered_cache` 与 `batch_transfer_op` 表达主机—显存驻留、按需回读与计算重叠，见 [hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py)。
- **长上下文服务与混合状态池**：在 `cached_serving_batcher` / `spec_serving_batcher` 上游串联 `request_ingress` 与 `state_pool_gate`，下接 `prefix_cache` / `tiered_cache` 与独立 Draft `@subsystem`，统一拆分前缀命中、主机回读、增量计算与投机验证开销。离线实验对照见 [experiments](../../experiments)。

## 层级子系统、局部展开与运行工具

### 1. 构图期层级子系统（`Workspace` + `@subsystem`）

用户在自己的 Python 工作区用 `@subsystem` 封装可嵌套、可复用、带独立命名空间的局部子图（如 `exchange`、`submitted_expert`），调用 `w.add(name, ...)` 展开并显式连接端口与外部共享资源句柄。`Workspace.compile()` 执行静态契约校验并编译为普通 `Model` JSON 文档（嵌套节点展平为 `gpu2/device` 等稳定路径），无需额外执行引擎。

### 2. 导出后局部替换（`refine` 与 `infrarig.assembly.expand`）

当需要对已有 `Model` JSON 做程序化局部细化（如将粗粒度 `expert_stage@1` 展开为 `expert_work@1 -> host_thread@1 -> roofline_op@1`）时，可使用 `refine`（按组件声明的同族变体或 `Expansion` 规则）或底层 `infrarig.assembly.expand`（显式子图映射），并静态核对三项不变量：

1. **边界端口兼容**：映射覆盖全部旧端口，保持 `schema`、`unit`、对象池身份及扇出/汇合能力；`expand` 重写外部连接并保留链路延迟。运行中 `event.source` 为实际子节点名，依赖发送者名称的回调须另行验证。
2. **物理资源身份一致**：原节点绑定的外部共享资源继续指向同一物理资源名；展开新增的内部资源（如 `host` 周期流、`hbm` 或暂存池）显式绑定到所属卡或节点，禁止隐式复制共享出口。
3. **成本归属无重无漏**：原节点声明的 `costs` 由替换后的子组件精确接管，父模型不再重复计费。

### 3. 重放边界、统一 CLI、按作用域统计与观测导出

- **纯标准图 vs 工作区自定义行为**：仅由标准目录组件编排出的用户子图，编译后的 JSON 不含任何代码，可由 `python -m infrarig <model.json>`（或安装后的 `infrarig` 命令）在任意隔离环境独立重放；通过 `Workspace(extra=...)` 注入的新 Python 运行时行为不污染公共注册表，重放时需随附对应的可信组件实现。
- **按作用域统计忙碌与重叠**：[轨迹统计模块](../../infrarig/analysis/intervals.py)支持在 `Workspace(stages=..., overlap=...)` 中声明任意领域阶段名，并在 CLI 与报告中同时输出整图 `global` 并发指标与按设备/作用域分组的 `by_scope` 忙碌与重叠指标，避免多卡并发时将不同设备的传输与计算误算为单卡重叠。
- **层次元数据与标准观测导出（L1）**：`Workspace.compile()` 在 `metadata.hierarchy` 保留 `@subsystem` 嵌套层级树与暴露端口；[Perfetto 导出](../../infrarig/analysis/trace_export.py)与[拓扑/SVG 导出](../../infrarig/analysis/topology_export.py)及 CLI 开关（`--export-trace`、`--export-mermaid`、`--export-dot`、`--export-svg`、`--collapse`）可直接产出 Perfetto Trace JSON、可折叠分层拓扑图与纯 SVG 泳道时间线。

## 工程师与 Agent 的建模流程

1. **明确问题与反例。** 指定候选方案、不可破坏的质量与资源条件、目标指标（吞吐、TTFT、TPOT、尾延迟或方案排序）以及可接受的决策损失。在拟合前切分校准、诊断与留出范围，保存粗粒度基线模型与结果摘要。
2. **在独立工作区映射源码与拓扑。** 在 Agent 自己的工作区（单文件或按硬件、路由、通信、子系统拆分的多文件目录）中，将目标系统的设备、线程、执行流、同步屏障、缓存池和路由策略映射到标准组件。逐条区分源码允许的边、当前配置启用的边、实测轨迹证实的边和待检验的边，使用关联标识而非时间接近度核验因果依赖。
3. **优先拼装标准组件与 `@subsystem`。** 用 `python -m infrarig.library` 和 `--templates` 检索标准组件与硬件资源组，在工作区先以最简粒度拼出端到端可运行图，通过 `Workspace.compile()` 与 CLI 校验重放，确认共享链路、多卡算力和容量池的物理身份唯一后再填入校准或假设参数。
4. **按可用证据选择分析路径。** 事前推演在各候选间配对外部请求与共享假设，重新推导工作量，检查约束、瓶颈和排序反转条件。事后诊断结合 `by_scope` 对齐准入、缓存、路由、主机提交、设备执行与可见时刻，定位最早分歧。
5. **按决策敏感性局部展开。** 在工作区用自定义 `@subsystem` 替换目标局部，或对已有 JSON 调用 `refine` / `expand`。核对语义等价条件、各项成本的变化及新增参数的来源。
6. **隔离局部扩展，保留竞争解释并独立评分。** 标准库缺少某项运行时机制时，先在工作区通过 `Workspace(extra=...)` 实现并验证，经两个系统或独立反例核实共性后再沉淀进运行库。锁定模型结构与参数后再计算留出集误差；若总误差很小但分项偏差互相抵消，继续标记未解耦的机制。对于缺乏目标集群实测的多卡/跨节点推演，显式区分已校准的局部模型与外推假设，输出导致推荐方案反转的边界条件与最小补测实验。
