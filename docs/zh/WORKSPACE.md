<div align="center">

中文 | [English](../en/WORKSPACE.md)

</div>

# 在自己的 Python 工作区搭模型

InfraRig 支持在独立 Python 文件中组合 **7 层标准模型库**、**异构硬件抽象**、**开环/闭环流量源**、**算子微基准标定**与**原生约束 DSE**（[CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)）。可先从[算子流](../../examples/operator_stream.py)、[四卡 MoE](../../examples/moe_ep.py)、[异构硬件混合 MoE](../../examples/hybrid_moe_serving.py)、[连续组批](../../examples/continuous_batching.py)、[闭环多轮混部](../../examples/closed_loop_serving.py)、[分层缓存](../../examples/tiered_kv_cache.py)、[MoE TBO](../../examples/moe_tbo.py)、[PD 分离](../../examples/pd_disagg.py)、[混部与故障注入](../../examples/colocation_and_cluster.py)或[原生约束 DSE](../../examples/constrained_dse.py)复制一份脚本到自己的目录并修改。每份示例均只依赖已安装的 InfraRig 与 Python 标准库。

> **运行前提**：
> - **推荐方式（任意目录直接 `python my_model.py`）**：先在仓库根目录以可编辑模式安装 `python -m pip install -e .`（或安装 `dist/` 中的 wheel）。
> - **未安装时直接在源码树内试跑**：在仓库根目录用模块方式运行 `python -m my_dir.my_model`，或设置 `PYTHONPATH=.` 后再运行 `python my_dir/my_model.py`（直接运行子目录脚本时 Python 默认只把该子目录加入 `sys.path`，未安装会报 `ModuleNotFoundError: No module named 'infrarig'`）。

## 设计模式与职责边界

InfraRig 采用 **Python Workspace + 可组合组件 + `@subsystem` 装饰器 + 编译式装配** 的建模方式。完整服务拓扑属于建模者，运行库不封装写死的集群模板（例如不提供内置的 `moe_ep_cluster()`），而是提供稳定的组件、硬件资源组、命名空间封装与契约校验。

```mermaid
flowchart TB
    subgraph LIB["InfraRig 分层标准模型库"]
        A["算子与 Roofline"]
        B["主机线程与执行流"]
        C["异构硬件与节点资源"]
        D["Top-K 路由"]
        E["链路与通信"]
        F["屏障与控制"]
    end

    subgraph USER["用户工作区 · Python"]
        G["用户定义的子系统 @subsystem"]
        H["硬件实例与参数"]
        I["拓扑连接与执行依赖"]
        J["负载、策略与故障注入"]
    end

    LIB --> USER
    USER --> K["Workspace.compile()"]
    K --> L["装配与契约检查"]
    L --> M["可保存的 Model JSON"]
    M --> N["通用仿真内核"]
    N --> O["轨迹与作用域分析"]
```

| 建模要素 | 标准模型库负责 | 用户工作区负责 |
|---|---|---|
| 硬件与节点 | 亚卡原语、`DeviceSpec`（`GPU` / `NPU` / `TPU`）与 `NodeSpec` 的物理争用语义 | 设备型号、精度峰值表、卡数、混部配置与效率参数 |
| 算子 | Roofline 求解、工作量执行 | 算子形状、工作量与执行顺序 |
| 线程 | FIFO、排队、并发执行 | 线程数量、任务分配、同步关系 |
| 路由 | Top-K 选择与分片机制 | 专家放置、路由偏好、输入分数 |
| 通信 | 多资源耦合、带宽竞争 | 网络拓扑、路径选择、通信顺序 |
| 子系统 | 命名空间、实例化、契约检查 | 子系统内部组成及对外接口 |
| 实验 | 仿真执行与统计工具 | 场景、负载、假设及评价指标 |

## 代码放在哪里

| 要做的改动 | 放在哪里 | 例子 |
|---|---|---|
| 改本次研究的条件 | 自己的 Python 文件 | `build()` 选择卡数、专家放置、Top-K、负载、有效带宽、降级时间 |
| 改系统结构或策略 | 工作区函数和 `@subsystem` | `path()` 选择路径，`exchange()` 连接屏障，`submitted_expert()` 只在选中的 rank 展开主机线程 |
| 复用已经定义的行为 | 从 [infrarig/library/blocks](../../infrarig/library/blocks)（或其分层子模块 `operators`/`execution`/`device`/`comm`/`cluster`/`workloads`）导入 | 资源争用、FIFO、算子流水线、路由、回执检查、带宽控制 |
| 定义新行为 | 在工作区实现 `ComponentType` 并显式传给 `Workspace(extra=...)` | 自定义调度器、路由或缓存策略，和其他工作区隔离 |
| 运行或交接 | 工作区保留 Python 源码，另存 JSON 作为确定的运行输入 | 仅含标准组件的图可交给安装相同版本的同事直接重放 |

库提供组件、硬件资源组、运行语义与校验。完整服务拓扑属于建模者。硬件模板也可跳过，例如用 `w.flow` 声明两张卡共用的链路，再把同一个句柄传给不同组件。不要为每个实验向库中增加参数开关。

## 最小完整工作区

下例保存为 `my_model.py` 即可运行。`@subsystem` 把普通 Python 函数变成可反复实例化的局部子图。调用 `worker(...)` 只准备参数，`w.add(...)` 才以独立名称展开函数体。函数显式返回暴露给调用者的端口。没有全局模型或自动注册。

```python
from infrarig.library import Workspace, subsystem
from infrarig.library.blocks import host_thread, operator_source, roofline_op


@subsystem
def worker(w, host, compute, memory):
    source = w.add("input", operator_source())
    thread = w.add("thread", host_thread(host, cycles=2), scope="cpu")
    dev = w.add("op", roofline_op(compute, memory), scope="dev0")
    w.connect(source["send"], thread["work"])
    w.connect(thread["submitted"], dev["work"])
    w.connect(dev["done"], source["result"])
    return source["arrive"]


w = Workspace(stages=["submit", "compute"], overlap=["submit", "compute"])
cpu = w.flow("cpu", "cycle/ns", 2)
compute = w.flow("compute", "FLOP/ns", 2)
memory = w.flow("memory", "B/ns", 10)
for name in ("left", "right"):
    arrival = w.add(name, worker(cpu, compute, memory))
    w.send(0, arrival, [name, 6, 2])

print(w.run()["simulation_end_ns"])
w.compile().save("my_model.json")
```

两个线程合计 4 个周期，共享 2 cycle/ns 的主机资源。随后两笔计算合计 12 FLOP，共享 2 FLOP/ns 的设备，输出为 8 ns。要比较独立加速卡，只需在循环内为每个实例分别挂载 `device(spec)`（或创建独立 `compute`/`memory` 句柄）并修改统计作用域。改变名称或作用域本身不会改变物理争用。

- `w.add("name", block, scope=...)` 挂载一个实例。挂载两次会生成不同状态，传入同一个资源句柄才共享物理容量。嵌套名称在导出时展开成 `left/op` 等稳定路径。
- `scope` 用于观测分组，`cost_scope` 用于成本核对。两个独立算子在同一设备上运行时可以共享观测范围，同时保留独立计费范围。
- `w.connect(src, dst, delay_ns=...)` 创建边。`w.send(at_ns, port, payload)` 安排外部到达。装配时核对端口、单位、资源、成本和权限。工作区之间不能混用句柄。
- `w.compile()` 生成 [Model](../../infrarig/assembly/model.py)，并在挂载了 `@subsystem` 时自动将子系统模板名、层级树、直属组件/资源与对外暴露端口写入 `metadata.hierarchy`，供后续拓扑折叠与可视化检视无损还原。`w.run()` 使用工作区自己的注册表。用户 Python 在构图时执行，标准 JSON 重放不需要原先的组装函数。

如果需要在运行中执行自定义 Python 行为，可用 `Block("my_policy@1", params=..., bind=...)` 配合 `Workspace(extra={"my_policy@1": my_type})`。详见[工作区扩展测试](../../tests/library/test_workspace.py)。此时 JSON 只记录类型名、连接和配置，接收方还需要可信的实现及版本。通用 CLI 不会从 JSON 导入代码。内置组件的类型名不能由工作区覆盖。

## 在四卡 MoE 中改自己的拓扑

在项目根目录可直接执行。

```powershell
python -m infrarig.library
python -m infrarig.library --layer operator
python -m infrarig.library grouped_moe_op@1
python -m infrarig.library --templates
python -m examples.operator_stream
python -m examples.moe_ep
python -m examples.hybrid_moe_serving
python -m examples.continuous_batching
python -m examples.closed_loop_serving
python -m examples.tiered_kv_cache
python -m examples.moe_tbo
python -m examples.pd_disagg
python -m examples.moe_ep --case thread --save-model "$env:TEMP\my-ep.json"
python -m infrarig "$env:TEMP\my-ep.json"
python -m infrarig examples/moe_ep.json --export-trace "$env:TEMP\moe.perfetto.json" --export-mermaid "$env:TEMP\moe.mmd" --export-dot "$env:TEMP\moe.dot" --export-svg "$env:TEMP\moe.svg" --collapse dispatch --collapse combine
```

### 配置开环、闭环多轮、前缀缓存与投机解码

除在构图期用 `w.send(at_ns, ...)` 静态排布到达时间表外，标准库内置三类可组合流量源，均可同时汇入 `serving_batcher@1` 或 `cached_serving_batcher@1`（`arrive` 支持 `fanin=True`，`completed` 支持 `fanout=True`，导出零代码 JSON 后在 CLI 与 Heap/SimPy 间保持逐比特确定性）：

- **`open_workload@1`（开环可配置源）**：由单个 `begin@1` 触发，支持 `mode="constant"`（恒定间隔）、`"poisson"`（固定种子泊松到达）和 `"phases"`（多阶段潮汐/突发窗口 `[[start_ns, interval_ns, count], ...]`），并按权重表 `profiles` 混合长短请求与前缀池。
- **`closed_loop_source@1`（闭环多轮 / Agent 会话源）**：接收 `session@1`，收到 `request_done@1` 后等待带可配置随机抖动区间（`think_jitter_ns` + 固定 `seed`）的 `think_time_ns`（记入真实 `Span`，在 Perfetto / SVG 中直接展示“思考/工具调用 ↔ GPU 推理”闭环），再发下一轮；支持 `accumulate_context=True`（多轮上下文随历史增长）与 `max_context_tokens` 上限截断，并在结束报告中按会话统计 `slo_violations`、`session_timeout_rate` 与 `turn_timeout_rate`。
- **`request_source@1`（精确 Trace 回放源）**：将外部 `w.send` 精确请求时间表接入调度器，可与上述开环/闭环源同时混部。
- **前缀缓存、状态池准入与两阶段投机解码组合**：将 `serving_batcher` 替换为 `cached_serving_batcher`（或带独立草稿阶段的 `spec_serving_batcher`）并连接 `prefix_cache(kv_pool)`（纯 GPU RadixCache）或 `tiered_cache(l1_pool, l2_pool, pcie_link)`（GPU + Host HiCache），即可自动完成前缀命中跳过 Prefill、共享 `kv_pool` 不双扣显存、显存紧张时按需驱逐空闲前缀、L2 阻塞回读与多轮上下文前缀递增更新。需要建模完整服务端点（HTTP/分词/ZMQ）或混合线性注意力固定状态槽（如 Mamba/GDN）时，可在调度器上游依次串联 `request_ingress(host, ..., workers=N, max_worker_rate=per_core_rate)`（`host` 按多核总带宽配置，`max_worker_rate` 封顶单线程工人速率，兼顾单发不超单核与多发并发满速/过载争用）与 `state_pool_gate(state_pool, slots_per_req=..., allow_prefix_cache=...)`，并将 `completed` 扇出回连 `state_pool_gate["release"]`；需要独立 Draft 模型（DFLASH / EAGLE / MTP）时，用 `spec_serving_batcher` 的 `draft_dispatch` / `draft_done` 挂载任意 `@subsystem` 草稿前向（`spec_draft_steps=1` 为单次块草稿，`k` 为 `k` 步自回归草稿）。所有调度器均支持 `policy="fcfs"` 以及在 `requests[rid]` 中直接返回 `prompt_tokens` 与 `generated_tokens`。
  - **TTFT 口径提示**：在调度器上游串联 `request_ingress` 或 `state_pool_gate` 时，`client["requests"][rid]["ttft_ns"]`（`request_source` / `open_workload` / `closed_loop_source`）是**端到端 TTFT**（含前端分词与状态池等待），而 `sched["requests"][rid]["ttft_ns"]` 是**引擎内部 TTFT**（仅从进入调度器起算）；两者差值即为上游入口与准入排队耗时。

完整可运行混部及 RadixCache + 投机解码对照示例见 [examples/closed_loop_serving.py](../../examples/closed_loop_serving.py)（含 `calm`、`mixed_burst`、`cached_spec` 三个情景）。

### 导出 Perfetto Trace、分层拓扑图与 SVG 时间线

任意由标准组件编译出的 JSON 模型都可在重放时直接导出面向工程师的诊断产物（导出层位于 [infrarig/analysis](../../infrarig/analysis)，与仿真内核解耦，开启 `--export-trace` 不改变仿真结果）：

- `--export-trace PATH`：输出 Perfetto / Chrome Trace JSON（含按 `scope` 与阶段分组的时间线、精确 ns 属性、活跃并发计数器、因果流箭头与 `Visibility` 瞬时事件），可直接拖入 Perfetto UI 查看。
- `--export-mermaid PATH` / `--export-dot PATH`：按 `metadata.hierarchy` 输出嵌套分层框图，并以虚线节点标出物理资源绑定；默认展示全部被至少一个组件绑定的资源（`--show-resources bound`，可选 `shared` / `all` / `none`）；传入一次或多次 `--collapse <subsystem>` 可将指定 `@subsystem` 折叠为单节点汇总块。
- `--export-svg PATH`：输出零外部依赖的纯 SVG 泳道时间线图（含悬停 tooltip），可直接在浏览器或编辑器预览。
- **自动阶段统计**：`replay()` 与 `python -m infrarig <model.json>` 在 `Workspace` 未显式指定 `stages=` 时会自动发现本次仿真实际产生的所有细粒度 stage（如 `launch`、`gqa_attention`、`grouped_moe`、`ingress`、`ple_h2d` 等），直接在 `by_scope` 和 `global` 输出非零耗时汇总。

在仓库外，安装 wheel 后可直接运行 `python moe_ep.py --case degraded --save-model model.json` 和 `infrarig model.json`。第一条命令使用工作区源码，第二条只需要标准模型 JSON 和运行库。仓库的 [moe_ep.json](../../examples/moe_ep.json) 是 `degraded` 情景的生成结果。改实验时编辑 Python，重新导出 JSON。

[四卡工作区](../../examples/moe_ep.py)自己决定下列行为。

1. `build` 给两个节点各配两张卡，八个专家按 `(0,1,2,3,0,1,2,3)` 放置。四个源 rank 各提供 64 个 token，每 token 发给两个不同专家。
2. `assemble` 挂载两个独立的 `gpu_node` 实例。节点共享一条跨机 fabric，各自有独立发、收端口和节点内互连。路由、Dispatch 汇合、各卡计算、计算汇合、Combine 汇合和最终回执都在文件中接线。
3. `path` 决定同卡直接回执、同节点走共享互连、跨节点同时消耗发送端、fabric 和接收端带宽。Combine 反向绑定端口。按专家分配计字节，同一 token 的两个目标专家即使同卡也不合并远端传输。
4. `exchange` 复用同一段用户代码实例化 Dispatch 和 Combine。当前示例显式枚举两个方向各 R² 个路径，每批采用全局屏障。零流量路径仍需确认。同一批内的通信和计算按阶段串行，不同批次可并行。
5. `submitted_expert` 展示在工作区混合使用不同粒度：同一工作区内只给选中的 `rank 2` 展开主机提交线程和独立 `roofline_op`，其余 rank 继续使用粗粒度的 `expert_stage`，对外统一保留 `work` 与 `done` 端口。修改这个函数即可改变子图。当需要对已经导出的模型做程序化替换时，`refine` 也提供标准展开，`infrarig.assembly.expand` 支持显式子图映射。展开后消息来源为实际子组件名称。

```mermaid
flowchart LR
    R["Top-K Router"] --> D["Dispatch"]

    D --> G0["GPU 0 · 粗模型"]
    D --> G1["GPU 1 · 粗模型"]

    subgraph GPU2["GPU 2 · 用户自定义细模型"]
        P["专家工作量"] --> H["Host Thread"]
        H --> S["Device Stream"]
        S --> OP["Roofline Op"]
    end

    D --> P
    D --> G3["GPU 3 · 粗模型"]

    G0 --> C["Combine"]
    G1 --> C
    OP --> C
    G3 --> C
```

### 如何读结果

`TokenBatch` 可传按源 rank 顺序排列的每 token 专家分数。分数降序、并列时专家编号优先。未提供分数时使用跨批次连续轮转，可指定优先选择的不同热点专家。每张卡按本批激活专家一次读取权重，再按分配量计输入和输出。有效算力、HBM 带宽同时限制进度。线程使用周期数，所有网络与存储带宽使用 B/ns。

| 合成场景 | 第一批各 rank 的专家分配数 | 第一批延迟 ns |
|---|---|---:|
| `balanced` | 128 / 128 / 128 / 128 | 31,897.26 |
| `hot` | 0 / 0 / 512 / 0 | 62,423.04 |
| `degraded` | 0 / 0 / 512 / 0 | 138,309.12 |
| `thread` | 0 / 0 / 512 / 0 | 64,423.04 |
| `burst` | 128 / 128 / 128 / 128 | 35,983.56 |

热点场景中 2 号和 6 号专家都在 rank 2，每个专家接收 256 次分配。降级场景在 2,000 ns 将节点 1 的接收带宽从 50 降到 10 B/ns。线程场景为 rank 2 添加 8,000 周期提交，主机速率为 4 cycle/ns。突发场景在 500 ns 另加两批。

CLI 的 `actor_reports.router.batches` 展示每批耗时、逐专家分配、源到专家和源到 rank 的矩阵。`global` 衡量整张图上的时间并发；`by_scope` 按工作区指定的归属分别统计（示例将同一次通信记在接收专家作用域一次，不代替两端 NIC 利用率）。对于未显式划分作用域的静态模型（如 [staging.json](../../examples/staging.json)），报告直接返回该流水线顶层指标，具体格式约定见[核心契约](CORE_CONTRACT.md#11-模型-json-manifest-格式)。

**证据范围。** 数值来自合成的一层专家并行计算，尚未模拟完整生成服务、连续组批、KV 生命周期、真实路由算子耗时、分包协议或交换机队列。控制带宽只能说明速率变化，不包含故障判定、重路由和状态恢复。单卡真实轨迹与集群精度仍分别验收。

## 独立工作区组织与 Agent 边界

简单任务可以全部写在一个 Python 文件里（如 [operator_stream.py](../../examples/operator_stream.py)、[moe_ep.py](../../examples/moe_ep.py) 或异构硬件混合 MoE 示例 [hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py)）。面对复杂系统或由 Agent 持续迭代建模时，建议采用独立工作区目录：

> **第一性原理分层建模、可选算子微基准标定与 Roofline 上限分析推荐路径**：
> 1. **零实测先验建模**：结合异构设备抽象（`DeviceSpec`：`GPU` / `NPU` / `TPU`）、`ModelArch.from_hf_config` + `QuantPolicy.from_hf_config`（自动解析 `compressed-tensors`/`fp8`/`awq`/`gptq` 的 W4A4/W8A8/W4A16 与 `ignore`）+ `derive_layer_params()`（混合精度 MoE 自动分拆 `shared_ffn`，投机解码按批大小捕获 CUDA Graph 时使用 `graph_max_seqs`）与算子级流水线（`launch_overhead_op` → `elementwise_op` → `gemm_op` → `gqa_attention_op` / `linear_attn_op` → `grouped_moe_op` → `step_finish`）建立白盒模型。
> 2. **可选算子级 Microbenchmark 标定（复用外部 CSV + 无感回退公式）**：当手头有真机（本地或远程 GPU/NPU）希望消除固定 MFU/MBU 误差时，可用 `build_bench_plan(arch, device, quant, parallel, hardware_id=..., backend=..., existing=store)` 自动去重提取该模型实际调用的单层算子标定计划并跳过已有缓存；本机直接 `run_microbench(plan, runner, save_dir="calib_store/")`（支持内置懒加载 `make_pytorch_runner()` 或任意自定义 SGLang/FlashInfer/Triton/CANN kernel 回调），远程真机可 `plan.save("plan.json")` 后在目标机运行 `python -m infrarig.library.calibration run plan.json --out calib_store/`。标定库按 `<dir>/<hardware_id>/<op_kind>.csv` 存储并在 `derive_layer_params(..., calibration="calib_store/", hardware_id=..., backend=...)` 时严格按 `(hardware_id, backend, op_kind, 单层几何与精度签名)` 懒加载：命中的算子内联 `calib_points`（以校准 `Flow` 精确还原单流耗时、保留多流资源竞争并沿 Roofline 外推，同时在 `params["calibration_report"]` 中标出命中/回退清单及“实测快于标称 Roofline”告警），未命中的算子自动回退几何 Roofline 公式。编译出的 `Model JSON` 完全自包含，脱离 CSV 目录仍可精确离线重放。
> 3. **Roofline 理论上限对比与口径解耦**：切忌把 CPU 分词（`ingress`）、Eager 主机发射（`launch`）或闭环等待（`think`）直接混入“硬件 Roofline 上界”。推荐将对比拆为三层口径：
>    - **纯设备算子 Roofline 上界**：使用 `EfficiencySpec.roofline()` 配合 `derive_layer_params(..., ideal_launch=True)`（且不传 `calibration`），再用 `infrarig.analysis.roofline_gap(base_rep, roof_rep, device_scopes=(...))` 将**纯设备算子效率**（`operator_efficiency_pct`，排除 `ingress` / `launch` / `think`）与**扣除客户机等待后的活跃系统效率**（`active_system_efficiency_pct`）及分项余量解耦输出；若存在独立 Draft `@subsystem`，同步透传 `efficiency=eff` 与零发射。
>    - **入口与投机口径对齐**：对照实机压测时，文本端点（如 `/v1/completions`）才按分词速率设 `request_ingress(..., cycles_per_token=...)`；直接传 `input_ids` 的端点（如 `/generate`）应设 `cycles_per_token=0` 仅留轻量 JSON/IPC 固定开销。同理，投机解码 `spec_accept_weights` 的期望接受长度须与压测语料及采样策略（自然文本 vs 随机 token ID、greedy vs temperature）一致，避免单请求 TPOT 系统性偏移。
>    - **全栈显存容量预检**：在跑实机前调用 `estimate_memory_budget(params["summary"], device, kv_total_tokens=..., recurrent_state_slots=..., recurrent_state_multiplier=..., extra_weight_bytes=..., graph_and_runtime_bytes=..., activation_scratch_bytes=..., usable_memory_fraction_bps=...)`，并结合调度器与缓存 `actor_reports` 原生上报的 `peak_kv_pages_used` / `peak_kv_pool_pages_used` / `peak_l1_bytes` / `peak_l2_bytes` 提前识别 OOM 或共享显存换页（如 WSL2/WDDM）风险。`curve_op@1` 仅作明确无需内部算子调优的经验查表代理。见 [hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py)。

```text
my_simulation/
├── hardware.py          # 硬件规格与资源实例化
├── routing.py           # 路由策略与专家放置
├── communication.py     # 路径选择与通信拓扑
├── subsystems.py        # 用户定义的 @subsystem 复合组件
├── workload.py          # 请求、负载与故障注入
├── model.py             # Workspace 完整系统装配
├── experiment.py        # 对照场景与指标汇总
└── models/
    ├── baseline.json
    └── refined.json
```

Agent 的默认操作边界是该独立工作区，不直接修改公共运行库。遇到标准组件无法表达的新运行时机制时，通过 `Workspace(extra=...)` 在工作区局部注册可信 `ComponentType`，避免污染公共注册表。需注意两类产物的重放边界：

- **仅含标准组件的用户子图**：经 `Workspace.compile()` 完全展开为无代码 `Model` JSON，可脱离原工作区代码由 `infrarig <model.json>` 在任意安装了同版本运行库的环境中独立重放。
- **包含工作区自定义行为的模型**：JSON 仅保存类型名、连线与参数，独立重放时还需随附对应的可信 Python 组件实现与版本信息。
