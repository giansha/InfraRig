<div align="center">

中文 | [English](./README_en.md)

</div>

<div align="center">

<img src="docs/assets/logo.svg" alt="InfraRig" width="360">

<h3>面向大模型推理基础设施的离散事件仿真、瓶颈归因与调优实验场</h3>

<p>
  第一性原理算子建模 · 异构硬件抽象（GPU / NPU / TPU）· 微基准标定与 Roofline 回退 · 零代码导出重放
</p>

<p>
  <img src="https://img.shields.io/badge/Status-积极开发中-F59E0B?style=flat-square" alt="状态：积极开发中">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/DES_Kernel-Exact_Rational-0EA5E9?style=flat-square" alt="Exact Rational DES Kernel">
  <img src="https://img.shields.io/badge/Catalog-52_Blocks_%C2%B7_7_Layers-10B981?style=flat-square" alt="Catalog 52 Blocks">
  <img src="https://img.shields.io/badge/Backends-Heap_%7C_SimPy-6366F1?style=flat-square" alt="Heap and SimPy Backends">
  <img src="https://img.shields.io/badge/Exports-Perfetto_%7C_Mermaid_%7C_SVG-F59E0B?style=flat-square" alt="Trace and Topology Exports">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache-2.0 License">
</p>

<p>
  <a href="#quickstart">快速开始</a> ·
  <a href="#why-infrarig">设计理念</a> ·
  <a href="#layers">7 层模型库</a> ·
  <a href="#calibration">算子建模与标定</a> ·
  <a href="#examples">示例工作区</a> ·
  <a href="#docs">文档导航</a>
</p>

</div>

---

> [!NOTE]
> **项目状态：此项目仍在积极开发中（Active Development）**，模型库、接口契约与文档会持续演进，可能包含不兼容变更。

**InfraRig** 面向推理基础设施工程师与 AI Agent。用 Python 组合硬件、模型、调度与通信，在给定假设下推演争用、缓存生命周期、流量突增和链路降级，并与实机轨迹对照。

**当前进展 · 0.2.0.dev6（阶段 4 `v0.3A` D0–D3 已收口并解锁 `v0.3B`）** 已完成阶段 3 三道事前盲测闸门（[结果总表](docs/zh/SUFFICIENCY.md#phase3-gates)）、`v0.2B` 混合轨迹回放与最早分歧定位、`v0.5a` 单机混部与故障注入底座，以及无 Agent 的双层原生约束 DSE（[ARCHITECTURE_V03A.md](docs/zh/ARCHITECTURE_V03A.md)，RTX 5090 D 12 候选 3D 前瞻盲测 `5/5` 闸门全通过：`K=2` Regret **`0.000%`**、缩减 **`83.33%`**、MAPE **`2.563%`**、排序 **`97.96%`**）。下一步进入 **`v0.3B`（Agent 自主建模与研究闭环）**。

<a id="why-infrarig"></a>
## 🎯 为什么选择 InfraRig？

传统的推理评估要么依赖昂贵的真机穷举试错，要么依赖静态固定延迟估算或黑盒拟合曲线，面对**并发争用、计算与传输重叠、分层缓存驱逐、多轮闭环回流、异构硬件切换**时极易给出相反的决策排序。

| 能力维度 | 黑盒经验拟合 / 固定延迟估算 | InfraRig |
|---|---|---|
| **共享资源争用** | 将并发路径各自算作独占带宽或累加固定重叠 | 基于唯一物理资源身份与有理数流求解器动态重算进度 |
| **执行边界与因果** | 将准备、排队、DMA 与消费揉成单段时长 | 显式区分 `Intent → Submission → Span → Visibility` 与租约生命周期 |
| **未实测前预推演** | 必须先拿到端到端压测数据拟合经验曲线 | 从 `DeviceSpec` + HF `ModelArch` + `QuantPolicy` 直接推导逐算子流水线 |
| **微基准与理论界** | 仅支持单一黑盒回放，缺乏分算子调优参照 | 支持按单层签名加载 CSV 微基准实测（`CalibrationStore`），未命中自动回退几何 Roofline；一键测算 `EfficiencySpec.roofline()` 理论上限 |
| **系统拓扑自由度** | 把特定架构或框架规则写死进仿真引擎 | **标准库提供积木，用户工作区拥有拓扑**；用 `@subsystem` 自由混配粗细粒度并支持 `refine` / `expand` |
| **可审计与可重放** | 仿真逻辑与脚本强耦合，难以跨环境核验 | 纯标准组件工作区可编译为零代码 Schema v1 JSON，跨 `Heap` / `SimPy` 后端逐比特等价重放 |

<a id="quickstart"></a>
## ⚡️ 快速开始

### 1. 安装或零侵入运行

```powershell
# 方式 A：可编辑安装（推荐，含 pytest 与 SimPy 对照后端）
python -m pip install -e ".[test]"

# 方式 B：不修改当前环境，使用 uv 在隔离环境中直接运行示例
uv run --no-project python -m examples.hybrid_moe_serving
```

> 默认堆调度器仅依赖 **Python 3.11+ 标准库**，零第三方运行依赖；`SimPy` 仅作为可选等价验证后端按需安装。

### 2. 用 Python 搭建第一个仿真工作区

在任意目录新建 `my_sim.py`（仅使用标准库积木即可编译保存为零代码 JSON）：

```python
from infrarig.library import GPU, NodeSpec, Workspace, node, replay, subsystem
from infrarig.library.blocks import host_thread, operator_source, roofline_op


@subsystem
def gpu_worker(w, host, dev, *, cycles: int):
    src = w.add("source", operator_source(), scope="driver")
    cpu = w.add("thread", host_thread(host, cycles=cycles), scope="cpu")
    op = w.add("compute", roofline_op(dev.compute("matmul"), dev.memory(), streams=2), scope="gpu0")
    w.connect(src["send"], cpu["work"])
    w.connect(cpu["submitted"], op["work"])
    w.connect(op["done"], src["result"])
    return src["arrive"]


w = Workspace(stages=["submit", "compute"], overlap=["submit", "compute"])
n0 = w.add("node0", node(NodeSpec(devices=(GPU(compute=8, memory=100),), host=2, local=50, tx=10, rx=10)))

entry = w.add("worker", gpu_worker(n0.host, n0.devices[0], cycles=4))
w.send(0, entry, ["req_a", 32, 16])
w.send(0, entry, ["req_b", 16, 8])

model = w.compile()
model.save("my_sim.json")
report = replay(model)
print("end_ns =", report["simulation_end_ns"], "overlap_ns =", report["global"]["overlap_ns"])
```

### 3. 命令行查询目录、独立重放与可视化导出

```powershell
# 查询 7 层标准目录与参数契约（共 52 个积木、7 个硬件/构图模板）
python -m infrarig.library
python -m infrarig.library --layer operator
python -m infrarig.library grouped_moe_op@1
python -m infrarig.library --templates

# 独立重放 JSON 并导出 Perfetto Trace、可折叠分层拓扑与纯 SVG 泳道图
python -m infrarig examples/moe_ep.json `
  --export-trace "$env:TEMP\moe.perfetto.json" `
  --export-mermaid "$env:TEMP\moe.mmd" `
  --export-svg "$env:TEMP\moe.svg" `
  --collapse dispatch --collapse combine
```

<a id="layers"></a>
## 🧱 7 层标准模型库

标准库按照推理系统的结构尺度统一分层，底层资源角色全部去厂商化（`compute` / `memory`），支持跨层级精确绑定同一物理硬件实例：

| 结构层级 (`layer`) | 核心积木与抽象（目录共 **52** 个组件） | 负责刻画的物理机制与争用边界 |
|---|---|---|
| **1. 算子级** (`operator`) | `gemm_op@1`、`gqa_attention_op@1`（含 `kv_budget`/`kv_stride`）、`linear_attn_op@1`、`grouped_moe_op@1`、`elementwise_op@1`、`attention_op@1`、`roofline_op@1`、`curve_op@1`、`expert_stage@1`、`expert_work@1`、`batch_join@1`、`step_finish@1` | 运算量与必经访存字节、精度倍率 `precision_mult`、MoE 激活专家膨胀与倾斜、`calib_points` 微基准标定 `Flow` |
| **2. 线程与执行流** (`execution`) | `command_ring_buffer@1`（有限深度 Host–GPU 命令环与显式同步栅栏）、`request_ingress@1`（HTTP/分词/IPC 主机流，`max_worker_rate` 单核封顶）、`launch_overhead_op@1`（Eager vs Graph + 分相主机固定开销）、`host_thread@1`、`fork_join@1`、`submit_tail@1`、`submit_burst@1`、`pair_sequence@1` | 流内 FIFO 顺序、有界队列背压、图捕获批上限（`graph_max_tokens` / `graph_max_seqs`）与主机提交偏序 |
| **3. 亚卡与卡级** (`device`) | 硬件抽象 `DeviceSpec`（`GPU` 共享算力 / `NPU` Cube+Vector 解耦 / `TPU` MXU+VPU）；调度与缓存 `continuous_batcher@1`、`serving_batcher@1`、`cached_serving_batcher@1`、`spec_serving_batcher@1`（独立 Draft+Verify，支持 `allow_mixed_batch`）、`state_pool_gate@1`、`prefix_cache@1`、`tiered_cache@1`、`admission@1`、`staging@1`、`compute@1` | 分页 KV 容量租约、前缀命中跳过与 L2 回读、递归状态池并发准入、投机验证吞吐与驱动降级 |
| **4. 节点级** (`node@1` / `gpu_node@1`) | `NodeSpec`（支持同构及多架构异构设备混部）、`device@1`、`gpu@1` | 主机多核周期流 `host`、节点内高速互连 `local`、网卡发/收方向 `tx` / `rx` 物理边界 |
| **5. 通信与集合** (`comm`) | `hier_collective@1`（两级机内+跨机流水集合）、`topk_router@1`、`barrier@1`、`loopback@1`、`p2p_link@1`、`rdma_path@1`、`rdma_compute_path@1`、`all_reduce@1`、`all_reduce_compute@1`、`kv_transfer@1`、`batch_transfer_op@1` | $\alpha$-$\beta$ 链路共享争用、分层流水重叠、通信内嵌归约算力与 GPU 算子争用、租约背压 |
| **6. 网络与集群** (`cluster`) | `qos_controller@1`（延迟遥测闭环压制）、`fault_profile@1`（定时降级/断流/恢复）、`rate_control@1` | 在线混部 QoS 闭环压制、延迟反馈过冲与精确时刻链路降级/故障注入 |
| **7. 横切流量源** (`workload`) | `open_workload@1`、`closed_loop_source@1`、`request_source@1`、`operator_source@1`、`cache_driver@1`、`comm_driver@1` | 恒定/泊松/潮汐突发开环流量，以及带 `think_jitter_ns`、上下文累计截断与按会话超时统计的闭环多轮会话 |

<a id="calibration"></a>
## 🔬 第一性原理建模、微基准标定与 Roofline 对照

面对新硬件或新模型结构，InfraRig 推荐遵循**零实测先验推导 → 增量算子标定 → 理论上限对照**的三步工作流：

1. **零实测先验推导**：直接解析 HuggingFace 配置与设备规格生成各算子级参数，自动拆分混合精度层（如 `shared_ffn`）：
   ```python
   arch = ModelArch.from_hf_config(hf_cfg)
   quant = QuantPolicy.from_hf_config(hf_cfg)
   params = derive_layer_params(arch, device_spec, quant, ParallelSpec(tp=1, ep=1), EfficiencySpec())
   ```
2. **可选算子微基准 CSV 标定（自动回退几何 Roofline）**：用 `build_bench_plan()` 去重生成算子测量计划并跳过已有记录，本机或远程设备执行 `run_microbench()` / `python -m infrarig.library.calibration run` 保存 CSV；`derive_layer_params(..., calibration="calib_store/")` 按 `(hardware_id, backend, op_kind, 单层签名)` 精确内联校准 `Flow`，保留并发资源争用且未命中项自动回退几何公式。
3. **100% Roofline 理论上界对照**：传入 `EfficiencySpec.roofline()` 即可在同一工作区一键评估优化空间的上限收益。

运行 [examples/hybrid_moe_serving.py](examples/hybrid_moe_serving.py)（基于公开规格与默认效率先验对 40 层 GDN+GQA+256 专家混合模型做**实测前多设备推演**，非特定主机实测值）：

```text
First-principles prediction across heterogeneous devices (prompt=4096, new_tokens=32)
scenario           weights_GB    TTFT_ms    TPOT_ms       top_bottleneck
gpu_nvfp4_graph         18.19      91.65      1.634    grouped_moe (44%)
gpu_nvfp4_eager         18.19      91.65      2.842    grouped_moe (35%)
gpu_chunk512            18.19     188.69      1.634    grouped_moe (63%)
gpu_nvfp4_spec          18.19      91.65      1.042    grouped_moe (54%)
gpu_spec_skew           18.19      72.06      0.726    grouped_moe (40%)
npu_w8a8_graph          31.89     111.41      2.785    grouped_moe (50%)
tpu_fp8_xla             31.89      86.61      2.748    grouped_moe (58%)
```

<a id="examples"></a>
## 📂 可运行示例工作区

每个示例均可复制到仓库外独立目录下直接运行并修改硬件配置、路由放置与接线策略：

| 示例工作区 | 演示场景 | 运行命令 |
|---|---|---|
| [constrained_dse_v03a.py](examples/constrained_dse_v03a.py) | `v0.3A` 原生 2D 约束 DSE（粗筛剪枝、Pareto、Minimax-Regret 短名单、1D 反转扫描、瓶颈转移与 SVG） | `python -m examples.constrained_dse_v03a` |
| [colocation_and_cluster_v05.py](examples/colocation_and_cluster_v05.py) | `v0.5a` 非线性混部争用、`qos_controller@1` 闭环压制、`fault_profile@1` 与 `hier_collective@1` | `python -m examples.colocation_and_cluster_v05` |
| [hybrid_moe_serving.py](examples/hybrid_moe_serving.py) | 混合 GDN+GQA+MoE 跨 GPU/NPU/TPU 算子归因、图捕获与投机解码对比 | `python -m examples.hybrid_moe_serving` |
| [closed_loop_serving.py](examples/closed_loop_serving.py) | 闭环多轮 Agent 与开环突发混部、`prefix_cache` 与投机接受长度仿真 | `python -m examples.closed_loop_serving` |
| [continuous_batching.py](examples/continuous_batching.py) | 分块/非分块 Prefill、显存不足抢占与 `curve_op` 对比 | `python -m examples.continuous_batching` |
| [tiered_kv_cache.py](examples/tiered_kv_cache.py) | GPU/Host 两级缓存 `write_through` / `write_back` 驱逐与并发回读 | `python -m examples.tiered_kv_cache` |
| [moe_ep.py](examples/moe_ep.py) | 多节点专家并行（EP）、热点路由倾斜、链路降级与局部子系统展开 | `python -m examples.moe_ep` |
| [moe_tbo.py](examples/moe_tbo.py) | 双微批计算—通信重叠（TBO）在 SM 争用下的正反转排名分析 | `python -m examples.moe_tbo` |
| [pd_disagg.py](examples/pd_disagg.py) | 混部 vs PD 分离及跨节点 KV 传输链路降级延迟对比 | `python -m examples.pd_disagg` |
| [analytical_device.py](examples/analytical_device.py) | 逐域回填与独立释放 | `python -m examples.analytical_device` |
| [tilesight_flashmla.py](examples/tilesight_flashmla.py) | 可选 TileSight，H200 已标定预设 | `python -m examples.tilesight_flashmla --splits 4` |
| [operator_stream.py](examples/operator_stream.py) | 最小主机提交线程 + 多流 Roofline 算子争用模型 | `python -m examples.operator_stream` |
| [compare_granularity.py](examples/compare_granularity.py) | [staging.json](examples/staging.json) 独占近似 vs 共享资源争用策略反转对照 | `python -m examples.compare_granularity` |

此外，离线实验切片与核验研究入口位于 [experiments](experiments)（执行 `python -m experiments` 可脱离 GPU 离线复核）。

## 📦 仓库结构

```text
InfraRig/
├── infrarig/
│   ├── core/          # 纯标准库内核：虚拟时钟、有理数流求解、容量租约、可见性、调度器
│   ├── components/    # 分层状态机与回调（operators / execution / device / comm / workloads）
│   ├── assembly/      # 端口契约校验、Model JSON Manifest 解析、@subsystem 展开与 expand
│   ├── analysis/      # 区间/作用域统计、`v0.2B` 混合轨迹回放、`v0.3A` 决策/边界内核，Perfetto / Mermaid / DOT / SVG 导出
│   ├── library/       # 异构 DeviceSpec、DType/QuantPolicy、ModelArch、CalibrationStore、Workspace、原生 DSE 与 52 积木目录
│   └── pipeline/      # 内置有界暂存模型重放与策略替换
├── docs/              # 中英双语文档（zh/ 与 en/）：项目原理、核心契约、模型库、工作区与开发规范（含 assets/）
├── examples/          # 独立可复制的 Python 工作区示例与 JSON 模型
├── experiments/       # 独立离线实验切片与研究核验包（不随运行库打包）
├── tests/             # 单元测试、C1–C11 反例回归、依赖边界与研究切片测试
└── AGENTS.md          # 面向工程协作者与 Coding Agent 的仓库入口指引
```

<a id="docs"></a>
## 📚 文档导航

| 文档 | 内容说明 |
|---|---|
| [工作区指南](docs/zh/WORKSPACE.md) | 职责边界、`@subsystem` 封装、混合粒度、开/闭环流量配置与导出命令行手册 |
| [模型库规范](docs/zh/MODEL_LIBRARY.md) | 7 层标准组件、领域端口契约、算子参数语义与局部细化不变量 |
| [解析性能参考实现](docs/zh/ARCHITECTURE_V02A.md#reference) | T0–T3 工作区、成本契约、TileSight 与 DES 重放 |
| [解析实验与盲测结果](docs/zh/T4_T6_RESULTS.md) | T4 分组执行、T5 负优化回溯、T6 实机评分 |
| [原生约束 DSE 架构（v0.3A）](docs/zh/ARCHITECTURE_V03A.md) | 双层无 Agent 约束 DSE 契约、Minimax-Regret 短名单、1D/2D 反转扫描与离线跨结构验证 |
| [模型充分性与阶段 3 盲测](docs/zh/SUFFICIENCY.md#phase3-gates) | 三道事前盲测闸门、WDDM 显存溢页诊断与混部闭环实测结果 |
| [外部仿真器源码调研](docs/zh/SIMULATOR_SURVEY.md) | gem5 / GPGPU-Sim / SimGrid / ASTRA-sim / Vidur / 混部仿真器结构不变量映射 |
| [核心契约](docs/zh/ARCHITECTURE_V01.md) | 五阶段微步调度、租约与原地覆写规则、Schema v1 JSON 规范、C1–C11 最小反例 |
| [项目原理](docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md) | 通用推理仿真理论框架、置信度与停止判据、跨架构迁移原理及参考文献 |
| [工程组织](docs/zh/DEVELOPMENT.md) | 目录职责、依赖方向约束、新增离线研究规范与验证/构建命令 |
| [路线图](docs/zh/ROADMAP.md) | 当前能力、模型充分性研究、独立验证与后续版本规划 |
| [贡献指南](docs/zh/CONTRIBUTING.md) · [行为准则](docs/zh/CODE_OF_CONDUCT.md) | 验证标准、实测与预测区分要求、Git 提交流程与协作规范 |

## 🧪 测试与开发验证

```powershell
# 运行全量测试套件（含 SimPy 对照后端与不装 SimPy 时的纯标准库回归）
uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --offline --no-project --with pytest python -m pytest -q

# 代码静态检查与格式化校验
uv run --offline --no-project --with ruff ruff check infrarig experiments examples review tests
uv run --offline --no-project --with ruff ruff format --check infrarig experiments examples tests
```

## 📄 开源协议

本项目采用 [Apache License 2.0](LICENSE) 许可协议。
