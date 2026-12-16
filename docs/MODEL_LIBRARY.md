# 多尺度标准模型库与局部细化

InfraGYM 采用 **Python Workspace + 可组合组件 + `@subsystem` 装饰器 + 编译式装配** 的架构：运行库负责稳定组件行为、硬件资源组（`gpu`、`gpu_node`）、命名空间封装与契约检查；完整服务拓扑、专家放置、通信选路、负载条件和局部细化策略由使用者或 Agent 在独立 Python 工作区中自由编排。框架版本、硬件测量值和适用范围随具体实验或工作区保存，不写死在模型目录中。

`0.1.0.dev6`（及后续 P1/P2 提交）已将上述工作区模式、六族核心推理组件、按作用域统计与 Perfetto/拓扑/SVG 导出落地，详见[工作区指南](WORKSPACE.md)；此前 `0.1.0.dev5` 的双阶段串行模板与 [Strata 第二轮实验](M3_STRATA_OVERLAP.md)继续作为兼容基线保留。按[研究与开发路线](../ROADMAP.md#m3--多尺度标准模型库与跨尺度建模验证)，`M3.1` 与 `M3.3` 核心标准积木及工作区基准已齐备，后续推进 `M3.2` 两条单卡真实研究线回接与新 wheel 仓库外验收。

## 先从用户工作区开始

`0.1.0.dev6` 明确了标准模型库与用户工作区的职责边界（完整分工与可运行代码见[工作区指南](WORKSPACE.md#设计模式与职责边界)）：

- **标准模型库负责**：`infragym.library` 与 `infragym.library.blocks` 中的版本化组件（算子、主机线程、路由、链路、屏障、速率控制等）、硬件资源组（`GPU`、`GPUNode`、`gpu`、`gpu_node`）、`Workspace` / `@subsystem` 编译装配、静态契约校验、`refine` / `expand` 局部展开以及统一 CLI 重放。
- **用户工作区负责**：系统整体拓扑、卡数与硬件参数、专家放置与选路逻辑、`@subsystem` 局部接线、多粒度混合展开决策、负载与故障注入，以及通过 `Workspace(extra=...)` 隔离验证的新行为。

运行 `python -m infragym.library` 查看当前已注册的 **34** 个组件契约与详细参数格式说明（`param_specs`），运行 `python -m infragym.library <block>`（例如 `python -m infragym.library curve_op@1` 或 `python -m infragym.library open_workload`）查询单个积木契约，运行 `python -m infragym.library --templates` 查看公共资源与构图模板（`gpu@1`、`gpu_node@1`、`paired_windows@1`）。可直接复制[独立算子流](../examples/operator_stream.py)、[多卡 MoE](../examples/moe_ep.py)、[连续组批](../examples/continuous_batching.py)、[闭环多轮混部](../examples/closed_loop_serving.py)、[分层缓存](../examples/tiered_kv_cache.py)、[MoE TBO](../examples/moe_tbo.py)或[PD 分离](../examples/pd_disagg.py)到仓库外空目录修改拓扑并运行。

当前已交付多源 Top-K 路由、按专家归集、同卡/机内/跨节点耦合通信、分阶段屏障、主机线程提交、共享算力与 HBM Roofline 求解、统一 token 预算连续组批与 LIFO 重算抢占（支持 `decode_first` / `prefill_first` / `fcfs`、投机解码验证宽度与确定性接受步长，以及对接 `prefix_cache@1` / `tiered_cache@1` 的 `cached_serving_batcher@1`）、开环潮汐/泊松流量源、闭环多轮对话/Agent 会话源（含思考时间抖动、上下文上限截断与按会话超时率统计）、混合批次双相 Attention 与分段经验曲线算子、纯 GPU L1 `prefix_cache@1` 与两级 `tiered_cache@1` 分层缓存（非阻塞 `probe`、阻塞回读合并、共享池按需 `evict` 与租约保护驱逐）、$\alpha$-$\beta$ 与可选 SM 争用集合通信、租约背压 RDMA KV 传输、在途链路降速、构图期/导出后局部子图替换、按作用域 CLI 报告以及 Perfetto / Mermaid / DOT / SVG 导出。两条单卡真实研究线向标准工作区的完整回接属于下一阶段 `M3.2` 验收项。

## 兼容的双阶段窗口示例

在项目目录或安装了开发包的环境中运行 `python -m infragym.library`，输出 JSON 格式的版本化组件目录，列出输入输出、单位、资源角色、成本归属、可表达行为、所需参数和适用假设。`describe()` 和 `components()` 读取同一份[注册表](../infragym/library/catalog.py)。

下面的合成例子使用一个共享出口，第一段搬入数据，第二段计算期间发起下一次搬运。把第二段的 `3 ns` 计算移到主机提交之后，总工作量保持不变；第三次运行再展开段间发射间隙。

```python
from infragym.analysis import summarize
from infragym.library import components, paired_windows, refine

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

依次得到 `24 0`、`24 3`、`26 2`（单位 `ns`）。`model.save(path)` 生成标准 [M2 模型文档](../M2_COMPONENTS.md)，可通过 `Model.load(path).build(components()).run()` 重放，组合模板不依赖专用执行引擎。

**历史基线的边界。** `0.1.0.dev5` 的七个组件以预计算时长的 `job@1` 为主，`overlap` 族每个实例只允许一笔在途工作。该模板保留用于对照。新工作区可以直接输入 token 数、专家分数或算子的 FLOP 与字节数。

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
| `request_done@1` | 已实现 | `(req_id, prompt_tokens, generated_tokens, prefix_key, ttft_ns, completed_ns)` | `serving_batcher@1` 在请求生成完毕后扇出回执，驱动闭环下一轮并统计端到端与会话超时率 |
| `session@1` | 已实现 | `(session_id, turns, base_prompt, new_prompt_per_turn, max_new_tokens, think_time_ns, prefix_key, kv_bytes_per_token, slo_ns)` | 外部向 `closed_loop_source@1` 注入多轮对话 / Agent 闭环会话 |
| `batch@1` | 已实现 | `(batch_id, prefill_tokens, decode_tokens, cached_tokens, active_seqs, total_kv_tokens)` | 统一混合批次语义：单步同时携带 Prefill 分块与 Decode 序列工作量，供 `attention_op@1` / `curve_op@1` 精确分相求解 |
| `step_done@1` | 已实现 | `(batch_id, status)` | 迭代步完成回执（`ok` / `preempted` / `failed`），推进请求进度并释放完成请求的 KV 租约 |
| `cache_op@1` | 已实现 | `(op_id, action, key, units, bytes)` | 向 `prefix_cache@1` / `tiered_cache@1` 发送 `get` / `put` / `probe` / `pin` / `unpin` / `evict` 缓存操作 |
| `cache_slice@1` | 已实现 | `(op_id, key, outcome, units, transferred_bytes, ref, version)` | 分层缓存返回的命中/回读/租约结果，`ref` 由仿真内核签发，杜绝提前读取未就绪块 |
| `comm_op@1` | 已实现 | `(op_id, bytes)` | 向 `all_reduce@1`、`all_reduce_sm@1` 与 `kv_transfer@1` 提交字节级集合通信或点对点 KV 传输请求 |
| `job@1` / `credit@1` / `handoff@1` / `consumed@1` | 已实现（基线兼容） | `(id, prepare_ns, bytes, compute_ns)` 等 | 保留用于有界暂存流水线及早期双阶段窗口对照模型 |

## 标准组件族与多卡 MoE 组合基准

`infragym/library` 按独立职责组织组件族与硬件资源模板，业务拓扑（如多节点 MoE、PD 分离）不再作为黑盒函数写死进运行库，而是由用户在工作区组合：

| 组件族 | 已交付组件与辅助构块（共 `34` 个） | 后续扩展方向 | 端口与资源绑定要点 |
|---|---|---|---|
| `operator` / `serving_operator` / `expert_stage` / `projection` | `roofline_op@1`、`attention_op@1`（双相混合批次 Roofline + 可选发射底噪）、`curve_op@1`（分段经验查表映射至共享 SM）、`expert_stage@1`（内置 `host_submit` 展开）、`expert_work@1`、`operator_source@1` | 细分量化/投影算子变体与多维查表 | 绑定共享 `sm`（`FLOP/ns`）与 `hbm`（`B/ns`），支持多 `streams` 并发并按运行时批次形状动态求解 |
| `workload`（可配置流量源） | `open_workload@1`（恒定/泊松/多阶段潮汐与混合请求分布）、`closed_loop_source@1`（多轮上下文增长、上限截断、`think` 抖动区间与会话超时率）、`request_source@1`、`operator_source@1`、`cache_driver@1`、`comm_driver@1` | 真实线上日志直接适配器与多实例路由分发 | 多源可同时接入 `serving_batcher@1` / `cached_serving_batcher@1` 的 `fanin` 入口，按各自 `req_id` 认领 `fanout` 的 `request_done@1` 回执 |
| `stream` / `overlap` | `host_thread@1`（共享 CPU 周期流）；兼容基线 `fork_join@1` / `submit_tail@1` / `submit_burst@1` | 通用多在途异步设备流与分段提交变体 | 基于 [StreamQueue](../infragym/components/stream.py) 维护流内 FIFO 与共享主机/设备资源争用 |
| `cache` / `staging` | `prefix_cache@1`（纯 GPU L1 RadixCache，仅绑 `l1_pool`）、`tiered_cache@1`（封装 [SlotCache](../infragym/components/cache.py)，L1 GPU ↔ L2 Host 分层缓存与 `none`/`write_through`/`write_back`）、`cache_driver@1`；兼容基线 `staging@1`、`compute@1` | L3 远端存储与混合状态池联动 | 二者共享 `cache_op@1`/`cache_slice@1` 端口，可直接挂载到 `cached_serving_batcher@1`；支持非阻塞 `probe`、阻塞回读合并、共享池按需 `evict` 与读租约保护 |
| `scheduler` / `routing` / `admission` | `continuous_batcher@1`（外部直连）、`serving_batcher@1`（`fanin` 入口 + `fanout` 回执）、`cached_serving_batcher@1`（原生对接 `prefix_cache@1` / `tiered_cache@1`，跳过命中前缀计算且不双扣共享 `kv_pool`）、`topk_router@1`（`fanout=True`）；兼容基线 `admission@1`、`pair_sequence@1` | 混合状态池（如 Mamba/GDN）独立准入与 `SWAP` 抢占 | 均支持 `decode_first` / `prefill_first` / `fcfs` 与投机解码（`spec_draft_tokens`、`spec_accept_weights`、`seed`），输出 `batch@1` 并汇报 TTFT / ITL / TPOT / `avg_accept_length` / 缓存命中统计 |
| `collective` / `control` | `loopback@1`、`p2p_link@1`、`rdma_path@1`、`rdma_sm_path@1`（可选 $\alpha$ 与 GPU SM 争用）、`all_reduce@1`、`all_reduce_sm@1`（$\alpha$-$\beta$ 分段总线效率曲线 + 可选 SM 争用）、`kv_transfer@1`（3 跳耦合 RDMA + `kv_pool` 租约背压）、`comm_driver@1`、`barrier@1`、`rate_control@1` | 非全局屏障与异步集合通信拓扑变体 | 选路、同节点与跨节点路径映射、TBO 双微批重叠及 PD 拓扑留在用户工作区（见 [moe_ep.py](../examples/moe_ep.py)、[moe_tbo.py](../examples/moe_tbo.py)、[pd_disagg.py](../examples/pd_disagg.py)） |
| `hardware`（资源模板） | `GPU` / `gpu@1`、`GPUNode` / `gpu_node@1`；用户自定义 `@subsystem` | 异构卡与多级互连资源组辅助模板 | 仅提供带显式句柄的资源组，跨机拓扑与接线留在用户工作区 |

### 常用复杂参数格式速查（完整说明见 `python -m infragym.library <block>`）

| 组件 | 参数 | 格式与边界语义 |
|---|---|---|
| `open_workload@1` | `profiles` | 非空列表 `[[weight>=1, prompt_tokens>=1, max_new_tokens>=1, kv_bytes_per_token>=1, slo_ns>=0], ...]`，按 `weight` 确定性抽样 |
| `open_workload@1` | `phases` | `mode="phases"` 下的非递减时段表 `[[start_ns>=0, interval_ns>=1, count>=1], ...]` |
| `closed_loop_source@1` | 外部 `session@1` | `[session_id, turns>=1, base_prompt>=1, new_prompt_per_turn>=0, max_new_tokens>=1, think_time_ns>=0, prefix_key, kv_bytes_per_token>=1, slo_ns>=0]` |
| `curve_op@1` | `prefill_points` / `decode_points` / `kv_points` | `[[x>=0, ns>=0], ...]`（`x` 严格递增、`ns` 非递减）；单步 `solo_ns = base_ns + interp(prefill) + interp(decode) + interp(total_kv)`。空表或 `x=0` 贡献 `0`；`0 < x <= x0` 从原点线性缩放（若 `x0==0` 返回 `y0`）；`x > x_last` 按末段斜率外推。配合 `chunked_prefill` 时可用 `kv_points` 拟合长上下文逐块变慢的注意力斜率 |
| `continuous_batcher@1` / `serving_batcher@1` / `cached_serving_batcher@1` | `policy` / `spec_draft_tokens` / `spec_accept_weights` | `policy` 支持 `'decode_first' \| 'prefill_first' \| 'fcfs'`；启用 `spec_draft_tokens=k>=1` 时每步向算子提交最多 `k+1` 个验证 token，并按 `spec_accept_weights`（长度 `k+1` 对应接受 `1..k+1` 个 token，空表为均匀）与 `seed` 确定性采样实际产出步长 |

### 多卡 MoE 用户工作区与单卡研究线的统一映射

在 `0.1.0.dev6` 中，[examples/moe_ep.py](../examples/moe_ep.py) 已展示如何完全在用户工作区内导入标准组件，拼装 2 节点 × 2 卡（可零改动运行库切换为 3 节点 × 6 卡）的专家并行拓扑，并在同一张图中对 `GPU 2` 局部展开主机提交线程，其余卡保持粗粒度：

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

核心积木已齐备，下一步（`M3.2`）将把两条单卡研究线按同一套工作区与标准组件回接（当前仍保留 `experiments/` 中的离线基线）：

- **Strata + Nemotron 单卡混合 MoE**：在工作区实例化单节点单卡资源组，用 `tiered_cache` 表达 Host DRAM 与 GPU 显存的专家驻留，路由层带本地驻留偏置，`p2p_link` 绑定主机固定页暂存与 PCIe `h2d` 链路，执行流表达按需搬运、预取提交与同层尾部 GEMM 的并行。
- **SGLang + Qwen4 单卡长上下文服务**：在工作区实例化分块组批调度（`page_size=64`、`chunk_size=2048` 加上混合状态槽准入）、`tiered_cache`（GPU FP4 KV ↔ Host `HiCache` 回读链路）以及按算子后端参数化的 `operator` 组件（`Exact-V` 与 `FP4 PV`）。

## 层级子系统、局部展开与运行工具

### 1. 构图期层级子系统（`Workspace` + `@subsystem`）

用户在自己的 Python 工作区用 `@subsystem` 封装可嵌套、可复用、带独立命名空间的局部子图（如 `exchange`、`submitted_expert`），调用 `w.add(name, ...)` 展开并显式连接端口与外部共享资源句柄。`Workspace.compile()` 执行静态契约校验并编译为普通 `Model` JSON 文档（嵌套节点展平为 `gpu2/device` 等稳定路径），无需额外执行引擎。

### 2. 导出后局部替换（`refine` 与 `infragym.assembly.expand`）

当需要对已有 `Model` JSON 做程序化局部细化（如将粗粒度 `expert_stage@1` 展开为 `expert_work@1 -> host_thread@1 -> roofline_op@1`）时，可使用 `refine`（按组件声明的同族变体或 `Expansion` 规则）或底层 `infragym.assembly.expand`（显式子图映射），并静态核对三项不变量：

1. **边界端口兼容**：映射覆盖全部旧端口，保持 `schema`、`unit`、对象池身份及扇出/汇合能力；`expand` 重写外部连接并保留链路延迟。运行中 `event.source` 为实际子节点名，依赖发送者名称的回调须另行验证。
2. **物理资源身份一致**：原节点绑定的外部共享资源继续指向同一物理资源名；展开新增的内部资源（如 `host` 周期流、`hbm` 或暂存池）显式绑定到所属卡或节点，禁止隐式复制共享出口。
3. **成本归属无重无漏**：原节点声明的 `costs` 由替换后的子组件精确接管，父模型不再重复计费。

### 3. 重放边界、统一 CLI、按作用域统计与观测导出

- **纯标准图 vs 工作区自定义行为**：仅由标准目录组件编排出的用户子图，编译后的 JSON 不含任何代码，可由 `python -m infragym <model.json>`（或安装后的 `infragym` 命令）在任意隔离环境独立重放；通过 `Workspace(extra=...)` 注入的新 Python 运行时行为不污染公共注册表，重放时需随附对应的可信组件实现。
- **按作用域统计忙碌与重叠**：[轨迹统计模块](../infragym/analysis/intervals.py)支持在 `Workspace(stages=..., overlap=...)` 中声明任意领域阶段名，并在 CLI 与报告中同时输出整图 `global` 并发指标与按设备/作用域分组的 `by_scope` 忙碌与重叠指标，避免多卡并发时将不同设备的传输与计算误算为单卡重叠。
- **层次元数据与标准观测导出（L1）**：`Workspace.compile()` 在 `metadata.hierarchy` 保留 `@subsystem` 嵌套层级树与暴露端口；[Perfetto 导出](../infragym/analysis/trace_export.py)与[拓扑/SVG 导出](../infragym/analysis/topology_export.py)及 CLI 开关（`--export-trace`、`--export-mermaid`、`--export-dot`、`--export-svg`、`--collapse`）可直接产出 Perfetto Trace JSON、可折叠分层拓扑图与纯 SVG 泳道时间线。

## Agent 工作流程

1. **明确问题与反例。** 指定候选方案、不可破坏的质量与资源条件、目标指标（吞吐、TTFT、TPOT、尾延迟或方案排序）以及可接受的决策损失。在拟合前切分校准、诊断与留出范围，保存粗粒度基线模型与结果摘要。
2. **在独立工作区映射源码与拓扑。** 在 Agent 自己的工作区（单文件或按硬件、路由、通信、子系统拆分的多文件目录）中，将目标系统的设备、线程、执行流、同步屏障、缓存池和路由策略映射到标准组件。逐条区分源码允许的边、当前配置启用的边、实测轨迹证实的边和待检验的边，使用关联标识而非时间接近度核验因果依赖。
3. **优先拼装标准组件与 `@subsystem`。** 用 `python -m infragym.library` 和 `--templates` 检索标准组件与硬件资源组，在工作区先以最简粒度拼出端到端可运行图，通过 `Workspace.compile()` 与 CLI 校验重放，确认共享链路、多卡算力和容量池的物理身份唯一后再填入校准或假设参数。
4. **在校准数据中按作用域定位最早分歧。** 结合 `by_scope` 报告逐设备对齐请求准入、缓存命中、分片路由、主机提交、设备执行区间与结果可见时刻。若真实系统出现了当前粒度在结构上无法产生的行为，优先检查对应组件的边界假设。
5. **按决策敏感性局部展开。** 先评估某处缺失细节能否改变目标指标或推翻候选方案排序；能证明不影响决策的局部保留粗模型。确需细化时，在工作区用自定义 `@subsystem` 替换目标局部，或对已有 JSON 调用 `refine` / `expand`，核对替换前后工作量守恒、新增参数来源及仿真区间增长成本。
6. **隔离局部扩展，保留竞争解释并独立评分。** 标准库缺少某项运行时机制时，先在工作区通过 `Workspace(extra=...)` 实现并验证，经两个系统或独立反例核实共性后再沉淀进运行库。锁定模型结构与参数后再计算留出集误差；若总误差很小但分项偏差互相抵消，继续标记未解耦的机制。对于缺乏目标集群实测的多卡/跨节点推演，显式区分已校准的局部模型与外推假设，输出导致推荐方案反转的边界条件与最小补测实验。
