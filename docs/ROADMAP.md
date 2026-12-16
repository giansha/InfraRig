# InfraGYM 研究与开发路线

**2026-12-16 · 开发版 `0.1.0.dev6`，M3 核心积木、可配置流量源与观测导出已完成，待双单卡回接收口。** 本轮在 **Python Workspace + 可组合组件 + `@subsystem` 装饰器 + 编译式装配** 之上（见[工作区指南](docs/WORKSPACE.md)与[多尺度模型库规范](docs/MODEL_LIBRARY.md)），已补齐连续组批（含可连线 `serving_batcher@1`）、开环/闭环多轮流量源（含 `think` 抖动区间、上下文上限截断与按会话超时率）、分相/曲线算子、两级分层缓存、$\alpha$-$\beta$/SM 争用集合通信与租约背压 KV 传输（标准目录共 `32` 个组件，全量 `461` 项测试通过），并落地 `@subsystem` 层次元数据保留及 Perfetto / Mermaid / DOT / SVG 导出。[算子流](examples/operator_stream.py)、[多卡 MoE](examples/moe_ep.py)、[连续组批](examples/continuous_batching.py)、[闭环多轮混部](examples/closed_loop_serving.py)、[分层缓存](examples/tiered_kv_cache.py)、[MoE TBO](examples/moe_tbo.py)与[PD 分离](examples/pd_disagg.py)均可在独立工作区运行并导出零代码 JSON 独立重放；后续聚焦两条 RTX 5090 D 单卡真实研究线回接与新 wheel 仓库外验收。[内核运行说明](README.md)与[组件装配验收记录](M2_COMPONENTS.md)保留前两个里程碑的复现命令和验收依据。

InfraGYM 的长期目标是让 Agent 面对陌生的推理系统时，能从源码、配置和有限的实测出发，构建可独立运行的仿真模型，找到足以改变工程决策的未知量，选择补测并验证优化收益。模型既覆盖稳态吞吐，也覆盖请求突增、长短请求并发、资源降级与故障容灾等非稳态瞬变过程。一个系统上的研究经验，应当能帮助下一个系统减少试错成本。

**版本号均为规划建议。** 阶段描述要回答的研究问题，版本描述计划交付给使用者的能力。两者可以交叉推进。版本范围、先后次序和技术选型可随实验结果调整，尚未确定发布日期。

## 当前进度与依据

| 已有材料 | 如何使用 |
|---|---|
| [项目原理](INFERENCE_SIMULATION_PRINCIPLES.md) | 查阅研究目标、平台边界、可信度和长期方向 |
| [六案例抽象验证](ABSTRACTION_VALIDATION.md) | 查阅早期候选抽象和案例映射。涉及实测归因与内核必要性的结论，结合交叉审阅阅读 |
| [交叉审阅](ABSTRACTION_REVIEW.md) 与 [轨迹探针](review/trace_probe.py) | 查阅证据修正、反例及 Python 调度成本。已完成一次 Strata 轨迹回放和双流共享实验 |
| [v0.1 核心语义与接口契约](ARCHITECTURE_V01.md) | 以第 7 节 C1–C9 为第一批验收依据，第 8 节说明后端选择与真实案例的接入边界 |

已有 [Python 参考内核](infragym/core/kernel.py)、[九组自动化用例](tests/integration/test_minimal_counterexamples.py)、[装配器](infragym/assembly/model.py)和[可复用组件](infragym/components)。合成模型验证了共享资源、事件语义与可替换性。两套历史实测已经用于首轮回溯验证。通用库与具体系统研究分开维护，详见[工程组织](docs/DEVELOPMENT.md)。

## 研究阶段

| 阶段 | 要回答的问题 | 主要交付与判断依据 | 状态 |
|---|---|---|---|
| 0 · 研究定位 | 哪些性能决策值得通过仿真研究？ | 项目原理、已有工作与研究目标 | 已完成 |
| 1 · 抽象与契约 | 不同系统能否共享一套时间、资源和行为语义？ | 六个案例、交叉审阅、接口草案与九组反例 | 基本完成 |
| 2 · 参考内核 | 竞争、取消和在途工作能否得到一致的执行结果？ | Python 可执行参考行为、验收用例及后端适配比较 | M1 首轮通过 |
| 3 · 多尺度模型库与系统建模 | 同一套算子、执行流、卡、节点、路由与通信模型能否同时拼装单卡与多节点架构，并解释真实观测？ | 多尺度标准模型库、层级子系统组合、两条单卡研究线回接与多卡 MoE / PD 拓扑组装验证 | M2 首轮通过，**M3 进行中** |
| 4 · Agent 自主建模 | Agent 能否按需选择粒度、发现缺失机制，并用有限的实验区分解释？ | 从源码与 Profile 到局部展开、模型修正、方案排序和独立实测的闭环 | 规划中 |
| 5 · 知识迁移 | 旧经验能否降低新系统的适配成本？ | 留出任务上的从头建模与知识复用对照，计入误用旧知识的损失 | 规划中 |
| 6 · 异构与集群外推验证 | 仅凭单卡或局部测量外推多机部署与容灾策略时，哪些结论可靠，哪些依赖目标集群补测？ | 跨硬件与跨规模实测对照、突发与混部瞬态、故障降级与切流恢复、方案反转边界与最小补测建议 | 规划中 |
| 7 · 自举优化 | Agent 能否改善自身运行和研究效率？ | 独立验收与回退，分别评估跨版本任务延续、服务持续可用和在途生成切换的净收益 | 长期研究 |

阶段 2 就可以用共享出口、动态容量变更和延迟快照检验瞬态争用、链路降级与分布式机制。阶段 3 即可让现有 Coding Agent 参与建模。后续阶段再分别验证集群预测与容灾推演是否可靠、Agent 能否自主完成研究。

## 建议版本与交付能力

| 建议版本 | 使用者能完成的工作 | 对应研究阶段 |
|---|---|---|
| **v0.1** | 工程师或 Coding Agent 能在独立 Python 工作区中导入多尺度标准组件与硬件资源组，使用 `@subsystem` 自由拼装单卡及多卡/跨节点推理架构（如多卡 MoE 专家并行、PD 分离、突发负载与链路降级），按需混合粒度或局部展开，导出 JSON 由 CLI 独立重跑，并导出标准仿真 Trace（Perfetto/Chrome Trace JSON）、分层拓扑图与基础 Profile 图表供人工直观排查 | 2–3，初步检验 4 |
| **v0.2** | 导入真实 Profile 与 Trace，关联对象和事件，自动校准算子与链路参数，按设备与作用域统计忙碌及重叠区间；提供只读交互式检视台（按 `@subsystem` 钻取框图、共享物理资源高亮、框图与时间线联动、真仿 Profile 对照），定位最早可观测的偏差 | 3–4 |
| **v0.3** | Agent 根据源码、配置和观测自主选择建模粒度，提出竞争假设，选择补测，修正结构或参数并验证推荐；升级为人机审阅台，可视化模型 Diff、竞争假设、决策反转边界与补测审批，并支持在框图上改参数、切换局部粒度与注入故障等 What-If 轻交互推演 | 4 |
| **v0.4** | 跨实验检索和复用模型、组件、证据、反例与实验方法，在新目标上检查适用范围；在稳定的组件库与端口契约之上，以独立前端层逐步提供常见拓扑的图形化编辑与工作区同步能力 | 5 |
| **v0.5** | 基于局部或单机校准数据推演目标异构集群上的请求突增与潮汐负载、长短请求并发、负载均衡、PD 配比、专家并行及故障容灾策略（链路降级、实例掉线重启、超时切流与状态恢复），对照外部或目标环境证据评估尾延迟、方案反转边界与最小补测建议 | 6 |
| **后续研究版本** | 探索 Bootstrap / RSI，优化承载 Agent 的推理系统与其建模能力，计入推理、实验、切换和失败恢复成本 | 7 |

## v0.1 开发里程碑

### M1 · 核心语义可执行

从 [C1–C9](ARCHITECTURE_V01.md#7-九组最小验收用例) 开始写代码。[可执行用例](tests/integration/test_minimal_counterexamples.py)以相同输入和可观察结果检查不同实现。每完成一组行为，就用反例检验对应代码。

| 用例 | 实现重点 | 验收时观察什么 |
|---|---|---|
| C1–C4 | 同刻调度、Effect、授权回执、容量与租约 | 争用胜者、部分预留、在途取消及旧代次通知是否符合契约 |
| C5–C6 | 剩余工作量、联合约束与动态重算 | 完成时刻、分量合并与分裂、旧定时器失效，局部与全局求解结果是否一致 |
| C7–C9 | 视图、可见性与轨迹关联 | 旧快照不覆盖新状态，查询与等待可区分，关闭详细轨迹不改变结果 |

**完成依据。** Python 参考实现通过九组用例。用同一套用例评估标准库事件堆与 SimPy 的适配情况，单独考察 SimGrid 可复用的求解能力，记录差异与取舍。性能按一次完整决策的工作量和耗时判断。只有测出热点后，才决定哪些部分值得用 Rust 或 C++ 加速。

**首轮结果。** 两种调度器通过九组用例及扩展检查，四个候选的[合成决策实验](review/m1_sweep.py)排序一致。默认选用标准库堆，保留 SimPy 4.1.2 适配器。SimGrid 仅完成求解模型与策略的文档对照。详见 [M1 验收记录](README.md#m1-验收记录)。

### M2 · 工程师可以组合与替换组件

优先复用已有实现。围绕 M3 及动态服务场景所需的路径，逐步提供突发与闭环负载生成、队列与抢占调度、计算代价、缓存与存储层次、异步搬运、共享带宽、故障与降级注入及轨迹分析。Token、Batch、KV Cache、Expert 和检查点由推理领域组件表达。

**完成依据。** 工程师可以组装一个包含共享资源、有限缓冲和反馈的模型，替换局部策略或用 Python 添加行为，检查端口、资源身份和成本归属。保存后的模型能脱离 Agent 重放。

**首轮结果。** [有界暂存模型](examples/staging.json)用准入、准备与异步搬运、计算三个组件检查共享链路、有限槽位和反馈。已验证策略替换、保存后独立重放及两种调度后端的结果一致性。[自定义粒度实验](examples/compare_granularity.py)表明，在一组串行条件下逐任务一致的模型，改变并发后可能给出相反的策略排名。详见 [M2 验收记录](M2_COMPONENTS.md)。这些结果尚不能推断具体推理框架上的优化收益。

**外部验收后复核。** `0.1.0.dev3` 在通用装配层补齐多源汇入、显式遥测权限、分段统计和原地写失效语义。M2 的阶段结论限于通用接口与合成组件。Token、Batch、KV Cache、Expert、设备流和检查点的推理语义仍待 M3 用真实系统逐项验证。

### M3 · 多尺度标准模型库与跨尺度建模验证

先建立不依赖单一实验切片的[多尺度标准模型库](docs/MODEL_LIBRARY.md)，再把两条单卡实测研究线和多卡分布式服务拓扑作为同一套积木的不同装配实例加以检验，防止组件目录退化为特定历史日志的专用回放器。单机硬件限制只约束哪一部分参数具备本地真机实测，不限制模型库在 `v0.1` 表达多卡、多节点与异构拓扑结构。

#### M3.1 · 多尺度标准模型库、层级子系统与通用运行工具

**库与用户工作区的分工。** 组件库维护稳定行为、端口与资源模板，用户和 Agent 在自己的 Python 文件内实现拓扑、放置策略、接线、负载和细化选择。常见架构以可复制的[工作区示例](docs/WORKSPACE.md)交付。标准验收包含一次仓库外修改，只改变工作区的卡数、路由和连线，使用原 wheel 运行并导出 JSON。仅由标准块组成的图应能独立重放。自定义运行时行为需要随附实现。

围绕结构尺度、行为精度与参数来源三个正交维度扩展 `infragym/components`、`infragym/library`、`infragym/assembly` 与 `infragym/analysis`：

| 建设内容 | 要解决的问题 | 交付要求与当前状态 |
|---|---|---|
| 推理领域端口契约 | 早期 `job@1 = [id, ns, B, ns]` 要求外部预先算死每步纳秒，无法表达工作量随组批、序列长度或路由动态变化 | **已落地**：提供 `token_batch@1`、`routed_plan@1`、`collective_ack@1`、`operator_work@1`、`capacity@1`、`request@1`、`request_done@1`、`session@1`、`batch@1`（统一混合 Prefill/Decode）、`step_done@1`、`cache_op@1`、`cache_slice@1` 与 `comm_op@1`，保留 `job@1` 兼容合成流水线 |
| 工作区层级子系统与跨粒度展开 | 单层扁平图与同边界一对一替换无法将整卡或节点展开为含新增内部资源的子图 | **已落地**：交付 `Workspace`、`@subsystem` 嵌套命名空间编译与 `refine` / `infragym.assembly.expand` 局部子图替换，支持混用粗细粒度与 `Workspace(extra=...)` 局部扩展 |
| 六族分层标准组件、异构硬件抽象与架构推导辅助 | 避免把集群拓扑和厂商名称写死进库，同时让工程师无需先做经验曲线拟合即可基于硬件规格与模型架构搭建可逐算子归因、可跨硬件推演的模型 | **已落地（共 `46` 个目录组件，全部附带 `layer` 与 `param_specs`，支持 `--layer` 检索）**：按 7 层结构重组 `infragym/components/` 与 `infragym/library/blocks/`，建立去厂商化的异构硬件抽象（`DeviceSpec` ABC、`GPU`、`NPU`、`TPU`、`NodeSpec`）与 `DType`/`QuantPolicy`/`ModelArch`/`derive_layer_params()`；补齐 `gemm_op@1`、`gqa_attention_op@1`（含 `kv_budget`/`kv_stride` 稀疏与索引器）、`linear_attn_op@1`、`grouped_moe_op@1`、`elementwise_op@1`、`request_ingress@1`、`launch_overhead_op@1`、`batch_join@1`、`step_finish@1`、`continuous_batcher@1`、`serving_batcher@1`、`cached_serving_batcher@1`、`spec_serving_batcher@1`、`state_pool_gate@1`、`prefix_cache@1`、`tiered_cache@1`、`open_workload@1`、`closed_loop_source@1`、`request_source@1`、`attention_op@1`、`curve_op@1`、`all_reduce@1`、`all_reduce_compute@1`、`rdma_compute_path@1`、`kv_transfer@1` 与 `batch_transfer_op@1`，配套 [hybrid_moe_serving.py](examples/hybrid_moe_serving.py)、[continuous_batching.py](examples/continuous_batching.py)、[closed_loop_serving.py](examples/closed_loop_serving.py)、[tiered_kv_cache.py](examples/tiered_kv_cache.py)、[moe_tbo.py](examples/moe_tbo.py) 与 [pd_disagg.py](examples/pd_disagg.py) 六个独立工作区示例 |
| 统一 CLI 重放与按作用域统计 | 消除 CLI 仅支持 M2 三组件流水线及全局 `summarize` 在多卡并发下误算重叠的问题 | **已落地**：`python -m infragym` 可重放标准库全部 JSON（含旧版 Strata JSON 与全部工作区导出图），未指定 `stages` 时自动统计所有观测到的细粒度阶段，同时输出整图 `global` 与按设备/作用域分组的 `by_scope` 指标 |
| 面向人的观测导出与层次元数据 | 仅靠 JSON 与终端数字难以快速排查多卡资源争用、流水线气泡与重叠缺失，且需为后续交互工作台预留结构口子 | **已落地（L1）**：`Workspace.compile()` 在 `metadata.hierarchy` 保留 `@subsystem` 层级树、直属组件/资源与对外暴露端口；`infragym.analysis` 与 CLI（`--export-trace` / `--export-mermaid` / `--export-dot` / `--export-svg` / `--collapse` / `--show-resources`）可导出 Perfetto Trace JSON、可折叠分层拓扑图（默认展示全部已绑定物理资源）与纯 SVG 泳道图 |

#### M3.2 · 两条单卡研究线回接标准模型库

用 `M3.1` 的标准算子、执行流、分层缓存与链路积木表达两套 RTX 5090 D 单卡系统，不再为单一轨迹继续追加专用窗口原语。

| 研究线 | 首批问题与对照 | 后续覆盖 |
|---|---|---|
| Strata + Nemotron 3.5 Super | 主机暂存或改变专家提交顺序后，为什么计算与搬运的重叠和请求耗时会变化？用标准执行流、PCIe 链路与分段算子积木对齐主机准备、提交、设备执行与槽位复用 | 专家驻留、`r=4` 路由与预取预算、质量权衡、会话缓存和状态恢复 |
| SGLang + Qwen4-35B-A3B | 同一长请求在冷缓存与 HiCache 主机回读下，哪些工作被省去？用分块调度、分层缓存、回读链路与算子代价组件拆分命中、回读、新增计算、算子路径与首 token 延迟 | FP4 KV、分页 QSA、混合状态池准入、DFlash2、CUDA Graph 和混合并发负载 |

#### M3.3 · 多卡 MoE 与动态服务拓扑开箱组装

在用户自己的 Python 文件中导入 `infragym.library` 的标准组件与资源模板，组装并运行跨节点多卡 MoE 服务基准拓扑（如多节点多卡专家并行 `EP`、`Top-K` 均衡与热点倾斜路由、节点内高速互连与跨节点 RDMA `AllToAll` Dispatch/Combine、请求突增与运行时链路降级）。该基准无需编写实验专属底层 `react`。检验局部细化前后的共享资源身份、单卡局部重叠与端到端尾延迟变化。

**完成依据。**
1. `python -m infragym.library` 与 `--templates` 完整暴露六族标准组件、硬件资源组与工作区构图机制；仅由标准组件编译出的单卡及多卡 JSON 模型均可通过 `infragym <model.json>` 在源码目录外独立重放，且 `HeapScheduler` 与 `SimPyScheduler` 结果一致。
2. 两条单卡线在工作区基于标准组件对齐关键行为，并在未参与校准的条件下报告预测方向、误差、分项抵消与无法区分的解释；实验专属参数与数据切片仅留在 `experiments/`。
3. 多卡 MoE 与 PD 等工作区拓扑能直接由标准组件拼装，在仓库外仅修改用户 Python 文件即可调整节点/卡数、路由与连线并复现路由倾斜、跨机带宽瓶颈和链路降级的动态效应。未在真实多机环境测量的通信与排队参数须显式标为假设值，不得宣称为真实集群预测精度。
4. 工作区编译产物保留 `@subsystem` 层次与共享资源元数据，且可将仿真结果稳定导出为 Perfetto / Chrome Trace JSON、分层拓扑图与基础统计图表，导出层与仿真内核解耦，供工程师无需编写前端即可直观检视时间线与拓扑结构。

**已记录的阶段进展。**
- **首轮基线（`0.1.0.dev4`）。** 已提供 [StreamQueue](infragym/components/execution/stream.py) 和 [SlotCache](infragym/components/device/cache.py)。[Strata](experiments/strata) 拆分主机、拷贝与计算流，均值粗模型总耗时相对误差 `1.56%`，但遗漏了实测重叠。[Qwen4](experiments/qwen) 核对了两组共 22 条请求的分块和命中量，冷路径长请求排序正确，恢复路径的模式差异尚未拆开。详见 [M3 首轮离线实验](docs/M3_BASELINES.md)。
- **第二轮局部细化验证（`0.1.0.dev5`）。** 提供初版目录、双阶段模板与同边界单节点 `refine` 接口。Strata 仅展开预取提交后同层计算，`v2` 重叠相对误差从 `100%` 降至 `1.67%`（绝对残差 `0.0195 ms/token`，内部仍含同层高估 `+0.078 ms` 与跨层遗漏 `-0.097 ms` 的抵消），详见 [Strata 第二轮报告](docs/M3_STRATA_OVERLAP.md)。交叉验收确认内核已支持跨节点多卡 `EP` 耦合求解，据此冻结 Strata 剩余 `0.097 ms` 跨层残差的继续深挖，优先推进多尺度组件库、工作区架构与跨尺度建模验证。
- **工作区架构与跨节点结构验证（`0.1.0.dev6`，提交 `3d8d1da`）。** 确立 `Python Workspace + @subsystem + 编译式装配` 模式，移除内置 `moe_ep_cluster()`，新增[工作区指南](docs/WORKSPACE.md)、[独立算子流](examples/operator_stream.py)与[多卡 MoE 工作区](examples/moe_ep.py)，仓库外隔离 wheel 测试（`432` 项测试）验证了零改动运行库即可调整节点/卡数与路由。
- **P1 推理积木、可配置开环/闭环流量源、P2 可视化 L1 导出与用户真实体验改进。** 对照 vLLM V1、SGLang（HiCache / TBO / PD）、LMCache、DeepEP、Mooncake/NIXL、Vidur、NVIDIA AIConfigurator 与 `nccl-tests` 的真实机制及真机 SGLang 体验反馈，补齐 16 个核心标准组件（全部附带机器可读 `param_specs` 与单块 CLI 查询，覆盖连续组批、`fcfs`、投机解码验证宽度与确定性步长、原生对接 `prefix_cache@1`/`tiered_cache@1` 的 `cached_serving_batcher@1`、恒定/泊松/潮汐开环源、闭环多轮会话源、双相/曲线算子、计算争用集合通信与租约背压 KV 传输）及 [continuous_batching.py](examples/continuous_batching.py)、[closed_loop_serving.py](examples/closed_loop_serving.py)、[tiered_kv_cache.py](examples/tiered_kv_cache.py)、[moe_tbo.py](examples/moe_tbo.py)、[pd_disagg.py](examples/pd_disagg.py) 五个独立工作区示例；在 `Workspace.compile()` 保留 `metadata.hierarchy` 并落地 Perfetto Trace JSON、可折叠 Mermaid/DOT 拓扑与纯 SVG 泳道导出及 CLI 参数。
- **7 层命名空间重构、异构硬件抽象、第一性原理算子库与真实服务机制补齐。** 按结构尺度重组 `infragym/components/`（`operators`/`execution`/`device`/`comm`/`workloads`）与 `infragym/library/blocks/`（`Card.layer` + `--layer` 检索）；以 `ComputeUnitSpec`、`MemoryTierSpec`、`DispatchSpec`、`DeviceSpec` ABC（`GPU` / `NPU` / `TPU`）与支持混部的 `NodeSpec` 取代硬编码 `sm`/`hbm` 的 GPU 字段，并将算子与通信资源角色统一去厂商化为 `compute`/`memory`；引入可扩展 `DType` 与作用域 `QuantPolicy` / `QuantRule` 及 `ModelArch`（支持 `output_gate_type` 与滑窗/稀疏索引器几何）/ `derive_layer_params()`；交付 `gemm_op@1`、`gqa_attention_op@1`（含 `kv_budget`/`kv_stride`）、`linear_attn_op@1`、`grouped_moe_op@1`、`elementwise_op@1`、`request_ingress@1`、`launch_overhead_op@1`（分阶段主机底噪）、`batch_transfer_op@1`、`spec_serving_batcher@1`（两阶段 Draft + Target Verify）、`state_pool_gate@1`（混合递归状态槽池准入）、`batch_join@1`、`step_finish@1`（目录共 `46` 个），同时改进 `replay()` 自动阶段发现、`export_mermaid`/`export_dot` 默认 `bound` 资源显示（`--show-resources`）、端到端 `first_token_ns` 透传与 `batcher_report` 字段一致性。当前剩余 M3 收口项为 `M3.2` 两条 RTX 5090 D 单卡真实研究线回接及新 wheel 仓库外验收。

### M4 · Agent 能补齐缺失的机制

给现有 Coding Agent 一个独立工作区（包含刻意缺少某项机制的初始模型、对应源码和部分轨迹），留出验证数据与已有调优答案。观察它能否在自己的工作区内通过调参、用 `@subsystem` 重组标准组件，或通过 `Workspace(extra=...)` 局部扩展新行为来修正模型，而不污染公共运行库。按[模型库工作流程](docs/MODEL_LIBRARY.md#agent-工作流程)对比从头生成、粗模型、全量展开与按需细化。该实验可使用现有开发工具，完整的自主实验调度留到 v0.3。

**完成依据。** Agent 交付可独立重跑的模型、变更理由、支持与反驳证据、验证结果和剩余假设。另一位工程师或 Agent 能复查它改变了什么、预测是否改善、建议是否随之变化。

## 首个自主调优演示

M4 验证 Agent 能否扩展组件。到 v0.3，目标是让 Agent 在有限的真实测量预算内完成一次调优决策。可以从任一条单卡研究线选题，给出局部源码、初始 Profile、具体性能目标和质量约束。

1. 建立可执行模型，对齐真实与仿真轨迹，指出最早可观察到偏差的位置。
2. 提出能解释偏差的竞争假设，选择最可能改变方案排序的补测。
3. 根据结果修正模型，给出候选方案、预期收益和可能导致推荐反转的条件。
4. 用独立负载验证真实性能与质量，交付能由另一位研究者重跑的模型和证据。预算用尽仍无法区分时，报告决策边界及缺少的证据。

## 面向工程师的可视化与人机交互路线

InfraGYM 既面向 Agent，也面向一线推理基础设施工程师。为避免在端口契约和组件库尚未稳定前被重型前端拖慢内核演进，同时尽早给工程师提供直观的拓扑检查与仿真 Profile 诊断能力，人机界面按契约稳定度分三层推进：

| 层次 | 交付能力 | 目标阶段 | 设计原则 |
|---|---|---|---|
| **L1 · 标准观测导出与静态出图** | 导出 Perfetto / Chrome Trace JSON（含 `Intent → Submission → Span → Visibility` 因果连线、按 `scope` 分组的线程/流/链路时间线与资源利用率）；从 `Model JSON` 生成分层拓扑图（Mermaid / DOT）及关键对比图表（延迟分解、重叠、带宽饱和度、故障前后瞬态曲线） | `v0.1`（M3 尾声） | 零前端维护负担，直接复用一线工程师熟悉的 Perfetto / Nsight 诊断习惯，尽早反哺 M3 建模与排错 |
| **L2 · 只读交互工作台与人机审阅台** | 本地轻量 Web 查看器：按 `@subsystem` 折叠/钻取框图、高亮共享物理资源、框图与仿真 Profile 联动；`v0.2` 增加真实 vs 仿真时间线对照与最早偏差定位；`v0.3` 扩展为 Agent 审阅台（展示模型结构 Diff、竞争假设对比、方案反转边界图与真机补测审批） | `v0.2`–`v0.3` | 服务真仿对齐与 Agent 决策把关，让工程师直观核查“改了哪块子系统、依据哪条证据、是否放行补测” |
| **L3 · What-If 轻交互与双向图形画布** | 先支持在框图上改参数、切换粗/细粒度展开、注入链路降级或实例故障并即时重跑对比（`v0.3`–`v0.4`）；待多尺度组件库与端口契约收敛后，以独立前端层支持常见拓扑的拖拽连线与工作区双向同步（`v0.4+`） | `v0.3`–`v0.4+` | 对多节点多卡参数化拓扑坚持**代码 / Agent 生成骨架、画布负责检视与局部调优**，避免前端画布锁死内核与组件演进 |

**`v0.1` 预留的两项底层数据契约。** 在不引入前端框架的前提下，M3 先固定两个面向可视化的稳定接口：

1. **编译产物保留层次元数据**：`Workspace.compile()` 展平生成可执行 `Model JSON` 时，保留 `@subsystem` 层级树、边界端口映射与物理资源归属，保证后续拓扑图和交互工作台能无损折叠与钻取。
2. **内核与可视化通过标准导出层解耦**：运行轨迹、区间摘要与资源时序通过统一的导出接口转为 Perfetto Trace 与结构化指标文档，使 CLI、Python 绘图脚本和未来 Web 工作台消费同一份稳定产物。

## 从第一版保留的研究信息

每个模型与实验都要能追溯到组件身份、版本、硬件与软件配置、负载与故障条件、计时口径、参数来源和事件关联。资源身份需能区分不同节点上的独立设备，也能表达多条路径共用一个物理出口。

分开保存原始观测、结构假设、校准结果和独立验证结果。保留异常、反例以及尚未完成的区分实验，注明在哪些条件下值得继续。这些信息让后续知识迁移有据可查，存储技术可随使用规模演进。

从 v0.1 开始以**契约、代码、运行证据、契约修订**的顺序迭代。更新阶段状态时链接对应的实现、验收记录或实验结果。若实测改变了版本范围，同步更新本页的规划与调整依据。
