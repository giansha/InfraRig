# 多尺度标准模型库与局部细化

InfraGYM 把可复用的推理系统行为放进**组件**，把卡、节点和常见分布式连接封装为**子系统与组合模板**，把同一边界下不同精度的实现组织成**变体**。框架版本、硬件测量值和适用范围随具体实验保存，不写死在模型目录中。这样工程师或 Agent 在搭建新架构或更换硬件时，可以直接复用拓扑积木，并逐项核查哪些参数需要重测。

`0.1.0.dev5` 提供了机器可读目录、双阶段串行模板与同边界单节点 `refine` 原型，并在 [Strata 第二轮实验](M3_STRATA_OVERLAP.md)中验证了从源码定位到局部细化的基本闭环。按[研究与开发路线](../ROADMAP.md#m3--多尺度标准模型库与跨尺度建模验证)，`M3.1–M3.3` 将继续用两条单卡研究线与多节点工作区共同检验通用性。

## 先从用户工作区开始

`0.1.0.dev6` 的[工作区指南](WORKSPACE.md)说明了当前可运行的组件与拓扑。固定模板只描述可独立复用的行为或物理资源组。系统的构成、选路、专家放置、屏障和参数由使用者在自己的 Python 文件中表达，`@subsystem` 用于封装局部接线。可直接复制[独立算子流](../examples/operator_stream.py)或[多卡 MoE](../examples/moe_ep.py)。`python -m infragym.library --templates` 列出稳定模板，`python -m infragym.library` 列出组件。

当前已实现多源路由、按专家归集、分阶段通信、主机提交、共享算力与带宽、在途降级、局部子图替换和按作用域的 CLI 报告。下文的六族覆盖和单卡回接是 M3 建设目标。完整推理请求、连续组批、分层缓存、PD 和 AllReduce 尚未交付。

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

以下表格是设计目标。当前 `token_batch@1` 携带批次号、各源 rank 的 token 数、每份激活的字节数及可选的逐 token 分数。`routed_plan@1` 携带源到专家、源到目标 rank 两张计数矩阵以及专家放置和阶段。`collective_ack@1` 用计划、阶段和源目的坐标核对屏障。`operator_work@1` 只含工作号、FLOP 与字节。`capacity@1` 只调整指定资源速率。运行时 `ObjectRef` 由内核生成，外部 JSON 不签发对象租约。

为了让下游算子、缓存和网络根据动态组批、序列长度与路由决策实时计算资源需求，标准模型库在底层 `job@1` 之外引入面向推理领域的端口契约。载荷继续采用 JSON 可序列化的标量、元组与内核 `ObjectRef`，不传输可执行代码：

| 端口契约 | 核心载荷字段 | 用途与边界 |
|---|---|---|
| `request@1` | `(req_id, prompt_tokens, max_new_tokens, prefix_key, slo_ns)` | 开放突发或闭环负载源向调度器/路由器提交请求 |
| `batch@1` | `(batch_id, phase, req_count, new_tokens, cached_tokens, hidden_bytes)` | 连续组批或分块 Prefill 调度器向算子流派发一轮迭代工作 |
| `routed_shard@1` | `(batch_id, src_node, src_rank, dst_rank, shard_tokens, shard_bytes)` | `Top-K` 路由器按专家分布向各 EP Worker 扇出（`fanout=True`）待派发分片 |
| `collective_ack@1` | `(batch_id, rank, shard_tokens)` | `AllToAll` 或 `AllReduce` 参与方完成本地阶段后向汇合屏障（`fanin=True`）归还回执 |
| `cache_slice@1` | `(key, object_ref, version, units)` | 在分层缓存、传输通道和消费算子之间传递受内核租约保护的 KV 页或专家权重块 |
| `control@1` | `(target_resource, new_capacity_or_epoch)` | 故障与容灾注入器在指定时刻触发链路降级、恢复或状态源代次切换 |
| `job@1` / `credit@1` | `(id, prepare_ns, bytes, compute_ns)` / `id` | 保留用于固定时长合成流水线与早期基线模型兼容 |

## 六族标准组件与多卡 MoE 组合基准

`M3.1` 按六个组件族组织 `infragym/library`，每族声明明确的 `family`、`provides`、`needs`、端口方向（含 `fanout` / `fanin`）与物理资源角色：

| 组件族 | 标准组件与变体（粗 → 细） | 端口与资源绑定要点 |
|---|---|---|
| `operator` | `curve_op@1` → `roofline_op@1` → `segmented_op@1`（含 GEMM、Attention、MoE Expert 模板） | 接收 `batch@1` 或 `routed_shard@1`，按 token 数、形状和精度生成耦合 `(sm, hbm)` `Flow` 或分段启动活动，取代外部硬编码的 `Fixed` 耗时 |
| `stream` | `serial_worker@1` → `pipelined_stream@1` → `staged_overlap@1` | 基于 [StreamQueue](../infragym/components/stream.py) 支持多笔在途排队、跨流事件依赖及绑定共享 GPU 计算资源；覆盖现有 `fork_join / submit_tail / submit_burst` 的单窗口场景并解除单在途限制 |
| `cache` | `infinite_cache@1` → `slot_cache@1` → `tiered_cache@1` | 基于 [SlotCache](../infragym/components/cache.py) 管理 GPU/Host 容量池；区分非阻塞命中探测（`view.query`，如 Strata 就绪专家优先）与阻塞回读等待（`Await` + 跨链路搬运，如 SGLang `HiCache`） |
| `routing` | `admission@1` → `continuous_batcher@1`、`topk_router@1` | `continuous_batcher@1` 处理突发队列、分块 Prefill 与并发名额；`topk_router@1` 通过 `fanout=True` 输出各专家 rank 的分片流量，支持均衡、长尾倾斜、容量上限及缓存驻留偏置 |
| `collective` | `p2p_link@1`、`all_reduce@1`、`all_to_all@1` | `p2p_link@1` 支持单链路或多跳联合资源（如 `(src_nic_tx, fabric, dst_nic_rx)`）；`all_to_all@1` 封装 EP Dispatch 扇出、按源/目的节点自动选择机内 NVLink 或跨机 RDMA，以及 Combine `fanin=True` 屏障汇合 |
| `node`（资源模板） | `gpu`、`gpu_node` 和用户自定义 `@subsystem` | 库提供卡与节点资源组。跨机拓扑、MoE 或 PD 的具体连接关系在用户工作区内决定 |

### 多卡 MoE 服务与单卡研究线的统一映射

通过上述六族积木，跨节点多卡 MoE 服务（如 2 节点 × 多卡专家并行、`Top-K` 路由与跨机 `AllToAll`）可直接由目录组件拼出，无需在实验侧手写底层事件回调：

```mermaid
flowchart LR
    REQ["突发/并发请求源<br/>request@1"] --> BAT["continuous_batcher@1<br/>组批与准入"]
    BAT --> ATTN["attention_op<br/>绑定本卡 SM + HBM + KV Pool"]
    ATTN --> RTR["topk_router@1<br/>fanout 按专家分布切分 token"]

    RTR -->|"同节点分片"| NVL["all_to_all Dispatch<br/>机内 NVLink Flow"]
    RTR -->|"跨节点分片"| RDMA["all_to_all Dispatch<br/>耦合 src_nic_tx + fabric + dst_nic_rx"]

    NVL --> EXP0["本地 EP 卡 · moe_expert_op<br/>耦合 SM + HBM + tiered_cache"]
    RDMA --> EXP1["远端 EP 卡 · moe_expert_op<br/>耦合 SM + HBM + tiered_cache"]

    EXP0 --> CMB["all_to_all Combine<br/>fanin 汇合屏障"]
    EXP1 --> CMB
    CMB --> NEXT["下一层或输出生成"]
```

两条单卡研究线后续按以下目标回接，当前仍保留旧基线。

- **Strata + Nemotron 单卡混合 MoE**：实例化单节点单卡模板，将专家权重置于 Host DRAM 与 GPU 显存组成的 `tiered_cache@1`，路由层带本地驻留偏置，`p2p_link@1` 绑定主机固定页暂存与 PCIe `h2d` 链路，执行流使用 `staged_overlap@1` 表达按需搬运、预取提交与同层尾部 GEMM 的并行。
- **SGLang + Qwen4 单卡长上下文服务**：实例化 `continuous_batcher@1`（`page_size=64`、`chunk_size=2048` 加上混合状态槽容量池准入）、`tiered_cache@1`（GPU FP4 KV ↔ Host `HiCache` 回读链路）以及按算子后端参数化的 `operator` 组件（`Exact-V` 与 `FP4 PV`）。

## 层级子系统、跨粒度替换与运行工具约束

### 1. 子系统模板编译为普通模型文档

卡级和节点级子系统在 Python 建模层封装内部组件、局部连接和默认资源槽位，对外只暴露边界端口与待绑定的共享物理资源。调用模板构造或保存时，子系统确定性地展开为带层级作用域前缀的标准 `Model` JSON 文档。这样既提供 Simulink 式的模块化搭积木体验，又保持底层单一微内核执行语义与无代码 JSON 独立重放。

### 2. 跨粒度局部替换（`refine`）的三项契约

当粗模型遗漏关键机制（如需要把整卡算子展开为算力与显存带宽争用，或把单节点黑盒展开为主机准备流、拷贝流和分段计算子图）时，`refine` 允许用同一语义族内更细的单组件或子图替换目标节点，并静态检查以下不变量：

1. **边界端口兼容**。映射覆盖全部旧端口，保持 `schema`、`unit`、对象池身份及扇出和汇合能力。`expand` 会重写外部连接并保留延迟。运行中 `event.source` 是实际子节点名，依赖发送者名称的回调需要另行验证。
2. **物理资源身份一致**：原节点已绑定的外部共享资源在替换后继续指向同一资源名；细化新引入的内部资源（如拆出的 `hbm`、`copy_engine` 或暂存池）必须显式绑定到所属卡或节点的资源实例，禁止隐式复制共享出口。
3. **成本归属无重无漏**：原节点声明的 `costs` 集合由替换后的子组件精确瓜分或扩展为明确的子阶段集合，父模型不再保留已被子项接管的耗时。

### 3. 统一 CLI 重放与按设备作用域统计

- **CLI 通用重放**：`python -m infragym <model.json>`（及安装后的 `infragym` 命令）统一加载 `infragym.library.components()` 注册表，支持重放由任意标准模型库组件构成的 JSON 模型，并按各组件的排空契约检查运行正常结束。
- **按作用域统计忙碌与重叠**：[轨迹统计模块](../infragym/analysis/intervals.py)支持模型声明的任意领域阶段名（如 `dispatch`、`attention`、`expert_gemm`、`combine`、`restore`），并按设备或成本 `scope` 分别计算忙碌时长与通信-计算重叠区间，同时可选输出全局汇总，防止在多卡并发场景下把节点 A 的传输与节点 B 的计算误计为单卡重叠。

## Agent 工作流程

1. **明确问题与反例。** 指定候选方案、不可破坏的质量与资源条件、目标指标（吞吐、TTFT、TPOT、尾延迟或方案排序）以及可接受的决策损失。在拟合前切分校准、诊断与留出范围，保存粗粒度基线模型与结果摘要。
2. **从源码与拓扑提取关系。** 将目标系统的硬件拓扑、进程/线程、设备流、同步屏障、缓存池和路由策略映射到标准模型族。逐条区分源码允许的边、当前配置启用的边、实测轨迹证实的边和待检验的边，使用关联标识而非时间接近度核验因果依赖。
3. **优先拼装标准模板与粗粒度组件。** 用 `python -m infragym.library` 检索节点模板和六族组件，先用最简精度拼出端到端可运行图并由 CLI 校验重放。确认共享链路、多卡算力和容量池的物理身份唯一后再填入校准或假设参数。
4. **在校准数据中按作用域定位最早分歧。** 逐设备、逐作用域对齐请求准入、缓存命中、分片路由、主机提交、设备执行区间与结果可见时刻。若真实系统出现了当前粒度在结构上无法产生的行为（如单卡零重叠或跨机木桶阻塞消失），优先检查对应组件的边界假设。
5. **按决策敏感性局部展开。** 先评估某处缺失细节能否改变目标指标或推翻候选方案排序；能证明不影响决策的局部保留粗模型。确需细化时，只对瓶颈子系统调用 `refine` 替换为更细变体或子图，核对替换前后工作量守恒、新增参数来源及仿真区间增长成本。
6. **保留竞争解释，独立评分与外推标注。** 锁定模型结构与参数后再计算留出集误差；若总误差很小但分项偏差互相抵消，继续标记未解耦的机制。对于缺乏目标集群实测的多卡/跨节点推演，显式区分已校准的局部模型与外推的通信/排队假设，输出导致推荐方案反转的边界条件与最小补测实验。只有标准模型库全部族均无法表达新机制时，才在对应 `experiments/<system>/` 目录编写最小实验组件，经两个场景验证共性后再合入标准模型库。
