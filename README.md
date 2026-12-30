<div align="center">

中文 | [English](./README_en.md)

</div>

<div align="center">

<img src="docs/assets/logo.svg" alt="InfraRig" width="360">

<h3>面向大模型推理基础设施的离散事件仿真、瓶颈归因与设计空间探索平台</h3>

<p>
  第一性原理算子建模 · 异构硬件抽象（GPU / NPU / TPU）· 原生约束 DSE 与混合轨迹回放 · 零代码导出重放
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/DES_Kernel-Exact_Rational-0EA5E9?style=flat-square" alt="Exact Rational DES Kernel">
  <img src="https://img.shields.io/badge/Catalog-62_Blocks_%C2%B7_7_Layers-10B981?style=flat-square" alt="Catalog 62 Blocks">
  <img src="https://img.shields.io/badge/Exports-Perfetto_%7C_Mermaid_%7C_SVG-F59E0B?style=flat-square" alt="Trace and Topology Exports">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache-2.0 License">
</p>

<p>
  <a href="#benchmarks">实测精度与验证</a> ·
  <a href="#quickstart">快速开始</a> ·
  <a href="#why-infrarig">设计理念</a> ·
  <a href="#layers">7 层模型库</a> ·
  <a href="#calibration">算子建模与标定</a> ·
  <a href="#examples">示例工作区</a> ·
  <a href="#docs">文档导航</a>
</p>

</div>

---

**InfraRig** 是一款面向推理基础设施工程师与 AI Agent 的通用离散事件仿真（DES）与性能调优实验场。使用纯 Python 组合硬件规格、模型结构、调度策略与通信拓扑，在投入昂贵真机压测前推演资源争用、缓存生命周期、流量突增、混部压制与链路降级，自动化筛选约束设计空间，并在获得实机轨迹后精准定位最早分歧。

<a id="benchmarks"></a>
## 📊 实测精度与能力实证

InfraRig 在单卡实机留出与公开大规模集群一手 Profiling 上均提供可离线复现的精度与决策验证（所有结果严格区分**零实测先验推导**、**单卡/单层标定外推**与**真机留出实测**）。

### 1. 大规模集群真实 Trace 精度对账（DeepSeek-V3 H800 公开 Profiling）

对照 [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data) 公开 H800 实测 Trace（Prefill：4 节点 EP32、61 层、16,384 tok/GPU、4K Prompt，实测 Wall `2120.38 ms`；Decode：16 节点 EP128、60 层、128 reqs/GPU、4K KV，实测 Wall `95.90 ms`），以下为三档建模精度对比：

| 场景 | 建模档位 | 证据边界 | Wall 预测 (ms) | Wall 实测 (ms) | Wall 误差 | 8 大阶段 MAPE |
|---|---|---|---:|---:|---:|---:|
| **Prefill (EP32)** | 粗略零标定 | 默认效率先验，对称注意力，忽略通信同步/胶水/发射空泡 | `1958.73` | `2120.38` | `-7.62%` | `41.63%` |
| **Prefill (EP32)** | 结构完整零标定 | **零实测拟合**；补齐非对称 MLA、EP 胶水、通信同步与边界露尾 | `2260.45` | `2120.38` | `+6.61%` | `20.16%` |
| **Prefill (EP32)** | **单卡/单层标定外推** | 同一多机拓扑注入单卡算子 MFU/MBU 与单层 IB/同步标定 | **`2095.77`** | `2120.38` | **`-1.16%`** | **`0.71%`** |
| **Decode (EP128)** | 粗略零标定 | 默认效率先验，未启共享潜在 KV，忽略计算流 RDMA 钩子与空泡 | `45.98` | `95.90` | `-52.05%` | `55.89%` |
| **Decode (EP128)** | 结构完整零标定 | **零实测拟合**；启用共享潜在 MLA、BF16 吸收 `bmm`、RDMA 钩子与空泡 | `67.68` | `95.90` | `-29.42%` | `23.07%` |
| **Decode (EP128)** | **单卡/单层标定外推** | 同一多机拓扑注入单卡小 Batch MBU 与单层 RDMA 钩子标定 | **`97.96`** | `95.90` | **`+2.15%`** | **`2.80%`** |

### 2. 标定沙盘上的 What-If 优化推演：避开陷阱、发现协同与策略反转

模型对齐基线之后，InfraRig 的 **What-If 迭代沙盘（`WhatIfSandbox`）** 让工程师与 AI Agent 在不投入昂贵真机试错的前提下反复推演优化组合——自动给出**重叠感知关键路径净空**、**并行流重叠吸收归因**与**标定外推漂移护栏**，明确区分确定收益与需要单卡补测的激进外推：

<p align="center">
  <img src="docs/assets/whatif_simulation_model.svg" alt="InfraRig 标准积木仿真模型拓扑与 Agent What-If 迭代闭环" width="100%">
</p>

> 上图展示了 **EP32 Prefill 双流重叠拓扑**（Compute 流与 91.2% 被掩蔽的 Comm 流及 5/58 露尾层）、**EP128 Decode 流水线**（含共享潜在 MLA、`~30 ms` RDMA 钩子底噪与可选 MTP）、右侧共享物理硬件资源池，以及底部 5 步 What-If 迭代试错闭环。

| 推演场景与证据边界 | 直觉做法为何踩坑 | 沙盘推演发现的有效策略 |
|---|---|---|
| **大模型 Prefill 并行重叠**<br>DeepSeek-V3 H800 EP32<br>（*单卡/单层标定外推*） | 按 Profile 耗时先升级最大单核对应的 2× IB，吞吐仅 **`+3.20%`**（`689.8 ms` 被并行计算吞掉）；单切 FP4 则撞上通信翻转崖停在 **`+17.85%`** | 沙盘提前预警重叠陷阱并锁定跨流配对：**`FP4 + IB 2×`** 释放 **`+17.33 pp`** 超加性协同，全栈推至 **`+63.68%`**（`12,796 tok/s/GPU`）；同时定位 **`1.5× IB (57 GB/s)`** 已拿走 `98.3%` 收益的性价比拐点，直接否决收益 `< 0.15 pp` 的 NVLink 升级 |
| **长上下文 Decode 策略反转**<br>DeepSeek-V3 H800 EP128 `4K→32K`<br>（*单卡/单层标定外推*） | 4K 下猛提 `2.39×` HBM 仅换来 **`1.29×`** TPOT（受刚性底噪与 128-head BF16 MLA 算力上限限制）；将 4K 胜出的软件组合与 MTP 照搬到 32K 会**击穿 500 tok/s/GPU SLA**，MTP 更由正收益反转为倒退 **`-20% ~ -31%`** | 沙盘推演出**按上下文长度动态切换的路由策略**：4K 用 `CUDA Graph + RDMA 钩子削减 + FP4 权重 + MTP`（全栈降 TPOT **`-61.39%`**）；32K 及时关闭 MTP、以 **FlashMLA-FP8** 独占恢复 SLA 可行性并配合缩批，降 TPOT **`-66.32% ~ -73.29%`** |
| **多目标冲突真机留出回测**<br>RTX 5090 D 实机服务<br>（*零重拟合真机留出实测*） | 盲目拉大上下文配额触发隐性 WDDM 显存溢页悬崖，吞噬投机解码收益；且高吞吐与低 TPOT 指向互斥配置 | 从单一自回归基线出发零重拟合推演，可区分配置两两排序 **`13/13 (100%)`** 命中真机，准确识破显存溢页悬崖（预测 `+18.96%` vs 实测 `+27.86%`），以 **`0.000%`** 选型损失同时命中真机吞吐赢家与 TPOT 赢家 |
| **零提示外部 AI Agent 自主试错**<br>H800 Prefill + Decode 沙盘<br>（*无答案盲测闭环*） | 无人工先验提示与预设策略，仅读项目源码与起步器 | 外部 Coding Agent 借助沙盘净空、因果差分与外推护栏自主完成 **55 轮分支试错**，满分达成目标（**`100.0 / 100.0`**，0 违规），并主动生成按不确定度排序的**最小单卡微基准补测清单** |

> 完整实验数据与离线复现见 [What-If 沙盘验证报告](experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md)，直接上手可运行起步器 [examples/whatif_h800_sandbox_starter.py](examples/whatif_h800_sandbox_starter.py)（或一键复算 `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q tests/research/test_v05c_whatif_studies.py`）。

### 3. 更多单机留出与集群验证亮点

- **约束 DSE 与跨模型迁移（RTX 5090 D 实机留出）**：12 候选 3D 约束 DSE 达到 `K=2` 选型损失 **`0.000%`**（搜索缩减 `83.33%`、端到端 MAPE `2.56%`）；同引擎跨模型迁移（`Qwen3.8-27B → DeepSeek-R1-32B`）显存 MAPE **`1.47%`**，仅补测 1 个探针后 TPOT MAPE 降至 **`3.47%`**。
- **超长上下文与分层缓存（8K–502K 真实 Coding Agent 实机）**：16 组运行 `0` OOM，500K/8K 扩展斜率误差 **`2.57%`**，支持 Radix 树页级尾部驱逐、混合 SSM 延迟分叉检查点及 L2 Swap/Recompute 抢占。
- **PD 分离、在线迁移与集群选型（[公开基准](experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md) + 盲测复现）**：精确复现 [pd-bench](https://github.com/mantuoluozk/pd-bench) 公开 24 卡 `1P2D` 锚点与 [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB) 专家冗余均衡示例，并定位 RDMA 降速反转拐点；[Llumnix](https://github.com/AlibabaPAI/llumnix) 两阶段 Pre-copy 在 `4K → 128K` 扩展下停顿恒为 $O(1)$ 且断网零池泄漏；零提示外部 Coding Agent 仅凭文档与目录自主完成 4 卡集群选型，选型损失 **`0.000%`**（详见 [多机集群与公开基准验证报告](experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)）。

<a id="why-infrarig"></a>
## 🎯 为什么选择 InfraRig？

传统的推理评估要么依赖昂贵的真机穷举试错，要么依赖静态固定延迟估算或黑盒拟合曲线，面对**并发争用、计算与传输重叠、分层缓存驱逐、多轮闭环回流、异构硬件切换**时极易给出相反的决策排序。

| 能力维度 | 黑盒经验拟合 / 固定延迟估算 | InfraRig |
|---|---|---|
| **共享资源争用** | 将并发路径各自算作独占带宽或累加固定重叠 | 基于唯一物理资源身份与精确有理数流求解器动态重算进度（支持线性共享、非竞争上限与非线性并发折损） |
| **执行边界与因果** | 将准备、排队、DMA 与消费揉成单段时长 | 显式区分 `Intent → Submission → Span → Visibility` 与容量租约生命周期 |
| **未实测前预推演** | 必须先拿到端到端压测数据拟合经验曲线 | 从 `DeviceSpec` + HuggingFace `ModelArch` + `QuantPolicy` 直接推导逐算子流水线 |
| **微基准与理论界** | 仅支持单一黑盒回放，缺乏分算子调优参照 | 支持按单层签名加载 CSV 微基准实测（`CalibrationStore`），未命中自动回退几何 Roofline；一键测算 `EfficiencySpec.roofline()` 理论上限 |
| **系统拓扑自由度** | 把特定架构或框架规则写死进仿真引擎 | **标准库提供积木，用户工作区拥有拓扑**；用 `@subsystem` 自由混配粗细粒度并支持 `refine` / `expand` |
| **设计空间探索与对齐** | 人工试错与端到端对比难以定位反转点与根因 | 内置原生约束 DSE（Pareto 前沿、Minimax-Regret 短名单、连续反转边界扫描与瓶颈转移归因）与混合轨迹回放 |
| **可审计与可重放** | 仿真逻辑与脚本强耦合，难以跨环境核验 | 纯标准组件工作区可编译为零代码 JSON，跨 `Heap` / `SimPy` 后端逐比特等价重放 |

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
# 查询 7 层标准目录与参数契约（共 62 个积木、7 个硬件/构图模板）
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

# 结构差异体检、跨模型迁移审计与研究审阅报告导出
python -m infrarig.research --help
```

<a id="layers"></a>
## 🧱 7 层标准模型库

标准库按照推理系统的结构尺度统一分层，底层资源角色全部去厂商化（`compute` / `memory`），支持跨层级精确绑定同一物理硬件实例：

| 结构层级 (`layer`) | 核心积木与抽象（目录共 **62** 个组件） | 负责刻画的物理机制与争用边界 |
|---|---|---|
| **1. 算子级** (`operator`) | `gemm_op@1`、`gqa_attention_op@1`（含 `v_head_dim`/`shared_kv_latent` 非对称与潜在 MLA、`kv_budget`/`kv_stride`/`topk_select_budget`/`sector_bytes` 及多请求精确二次项）、`linear_attn_op@1`、`grouped_moe_op@1`（含热点 `straggler_factor`）、`expert_cache_op@1`（CPU/GPU 混合 MoE 专家缓存、跨步驻留预热与 H2D 卸载隔离）、`elementwise_op@1`（含可选 `fixed_ns` 微核发射/钩子底噪）、`attention_op@1`、`roofline_op@1`、`curve_op@1`、`expert_stage@1`、`expert_work@1`、`batch_fork@1`、`batch_join@1`、`step_finish@1` | 运算量与必经访存字节、精度倍率 `precision_mult`、事务对齐放大、稀疏索引 Top-K 选页、EP 热点木桶放大、MoE 专家缓存预热与 H2D 带宽争用、`calib_points` 微基准标定 `Flow` |
| **2. 线程与执行流** (`execution`) | `command_ring_buffer@1`（有限深度 Host–GPU 命令环与显式同步栅栏）、`request_ingress@1`（HTTP/分词/IPC 主机流，`max_worker_rate` 单核封顶）、`launch_overhead_op@1`（Eager vs Graph + 分相主机固定开销）、`host_thread@1`、`fork_join@1`、`submit_tail@1`、`submit_burst@1`、`pair_sequence@1` | 流内 FIFO 顺序、有界队列背压、图捕获批上限（`graph_max_tokens` / `graph_max_seqs`）与主机提交偏序 |
| **3. 亚卡与卡级** (`device`) | 硬件抽象 `DeviceSpec`（`GPU` 共享算力 / `NPU` Cube+Vector 解耦 / `TPU` MXU+VPU）；调度与缓存 `continuous_batcher@1`、`serving_batcher@1`、`cached_serving_batcher@1`、`spec_batcher@1`（无前缀缓存独立 Draft+Verify）、`spec_serving_batcher@1`（含前缀缓存 Draft+Verify，支持 `use_cache=False`、`allow_mixed_batch`、`watermark_pages` 与 `recompute/swap` 抢占）、`state_pool_gate@1`、`prefix_cache@1`、`tiered_cache@1`（支持命中阈值与异步两级回写）、`radix_prefix_cache@1`（树形前缀部分命中、节点/页级尾部 LRU 驱逐、延迟分叉检查点与可选耦合辅助状态池）、`admission@1`、`staging@1`、`compute@1` | 分页 KV 容量租约与水位准入保护、L2 换出/重算双抢占模式、前缀树部分命中与页级局部驱逐、混合递归状态槽驱逐与延迟分叉检查点、投机验证吞吐与驱动降级 |
| **4. 节点级** (`node@1` / `gpu_node@1`) | `NodeSpec`（支持同构及多架构异构设备混部）、`device@1`、`gpu@1` | 主机多核周期流 `host`、节点内高速互连 `local`、网卡发/收方向 `tx` / `rx` 物理边界 |
| **5. 通信与集合** (`comm`) | `hier_collective@1`（两级机内+跨机流水集合、协议阶跃、同步偏斜与热点/跨机缩放）、`topk_router@1`、`barrier@1`、`loopback@1`、`p2p_link@1`、`rdma_path@1`、`rdma_compute_path@1`、`all_reduce@1`、`all_reduce_compute@1`、`kv_transfer@1`（含预分配/传输双队列统计）、`batch_transfer_op@1` | $\alpha$-$\beta$ 链路共享争用、分层流水重叠、小包协议阶跃与反向控制流开销、多卡同步偏斜、EP 热点放大、通信内嵌归约算力与租约背压 |
| **6. 网络与集群** (`cluster`) | `qos_controller@1`（延迟遥测闭环压制）、`qos_escalation_controller@1`（持续违约升级迁出）、`fault_profile@1`（定时降级/断流/恢复）、`rate_control@1`、`live_kv_migrator@1`（两阶段在线 KV 迁移与零泄漏回退）、`pd_router@1`、`pd_prefill_endpoint@1`、`pd_decode_endpoint@1`（`xPyD` Prefill–Decode 分离路由与 D 端前缀共享） | 在线混部 QoS 闭环压制与升级迁出、精确时刻链路降级/故障注入、并发 Pre-copy + 末轮冻结毛刺计费，以及 `xPyD` 集群联合 TTFT/TPOT Goodput 统计 |
| **7. 横切流量源** (`workload`) | `open_workload@1`、`closed_loop_source@1`、`request_source@1`（支持可选 `ingress_ns_per_token`）、`operator_source@1`、`cache_driver@1`、`comm_driver@1`、`migration_driver@1` | 恒定/泊松/潮汐突发开环流量、可选客户端入口解析延迟、带 `think_jitter_ns` 与超时统计的闭环多轮会话，以及独立在线 KV 迁移驱动 |

<a id="calibration"></a>
## 🔬 本机环境评估、标定外推与 What-If 优化闭环

以一台 **RTX 5090 D 工作站**（`32,607 MiB` 显存、`PCIe Gen5 x16`、`63.37 GiB` 内存、WSL2）上的 **128K 共享前缀 + 6 请求错峰并发长上下文负载**（每轮 `614,400` prompt tokens，峰值唯一 KV `221,952` tokens）为例，完整演示从**硬件探测 → 量化显存评估 → Roofline 理论上限 → Qwen4 单卡/单层锚点标定外推 → Agent 盲测 What-If 推演 → 应用新策略真机实测**的全流程：

<p align="center">
  <img src="docs/assets/local_longctx_advisor_model.svg" alt="RTX 5090 D 超长上下文混合推理仿真建模图与 6 步本地评估闭环" width="100%">
</p>

1. **探测当前硬件**：实时读取 `NVIDIA GeForce RTX 5090 D`（`32,607 MiB`、max SM `3090 MHz`、`575 W`、`PCIe Gen5 x16`）、`Core Ultra 7 265K`（20 线程）与 `63.37 GiB` 宿主机内存（WSL2 `50 GiB`）。
2. **评估可部署模型与量化档位（含显存余量）**：基于 `ModelArch.from_hf_config()` + `QuantPolicy` + `RecurrentStateMemorySpec` + `RuntimeMemorySpec`（按 `92%` 可用预算 `29,998 MiB` 与软水位 `29,346 MiB` 核算）：
   - `Qwen4-35B-A3B` **BF16**（`68–76 GiB`）与 **FP8**（`36–40 GiB`）直接判 **OOM**；
   - **NVFP4 MoE + FP4 KV**（主 KV `5,760 B/tok` + 压缩稀疏索引 `320 B/tok`，有效页大小 `64`）在 `262K` KV 池下空载实测 **`26.0 GiB`**，叠加 **DFlash2 投机草稿模型**后空载 **`27.8–29.0 GiB`**（`524K` KV 池空载 **`29.6 GiB`** 已越过软水位）。跨 7 组真机实测的**峰值显存预测 MAPE 仅 `0.75%`**。
3. **预测性能与 100% Roofline 理论上限差距**：在同负载下，`EfficiencySpec.roofline()` 给出纯自回归理论上限 **`9.02 s`**（默认解析基线 **`15.90 s`**，算子效率 **`59.15%`**、活跃系统效率 **`44.43%`**），叠加 DFlash2 后的理论上限为 **`7.39 s`**。
4. **Qwen4 单卡/单层锚点标定外推 → 实测误差**：仅向零提示盲测 Agent 提供**单流（并发=1）锚点**（自回归 `128K` 单请求 + DFlash2 并发=1 空载与接受率分布，**不提供任何并发≥2 或 `524K` 实测**）。外推对比自回归基线（`262K` 池、`chunk=2048`、并发 `1`）：预测 **`13.94 s`** vs 实测 **`14.93 s`**（`-6.6%`）；DFlash2 单流（`chunk=4096`、并发 `1`）：预测 **`10.67 s`** vs 实测 **`11.50 s`**（`-7.2%`），TPOT **`2.49` vs `2.68 ms/tok`**。
5. **Agent 沙盘 What-If 推演 → 主动避坑并发现 2 个更优新方案**：
   - **自动揪出 3 个隐蔽陷阱**：(a) 默认 `11` 个循环状态槽在投机模式每请求占 `5` 槽下，会静默把配置的并发 `4` 截断成有效并发 **`2`**；(b) 将状态槽扩到 `21` 虽可解锁真并发 `4`，但额外增加 **`+1,020 MiB`** 显存，搭配大 `chunk=8192` 会冲过软水位触发冷启动溢页悬崖；(c) `524K` KV 池空载已超线（`TRANSIENT_SPILL`）。
   - **沙盘新推荐的 2 个零溢页优化方案（具体做法）**：
     - **主推均衡赢家（零溢页 + 最快冷启动 + 更低 TPOT）**：保持 `262K` KV 池与默认 **`11` 个循环状态槽**，开启 **DFlash2 投机解码**，显式将并发上限设为 **`2`**，并把分块预填充大小从 `8192` **收紧至 `4096`**——在不增加状态池显存税的前提下将峰值压回软水位线以下。
     - **零溢页高并发备选（最平冷启动曲线）**：将循环状态槽从 `11` **扩容至 `21`** 以真正解锁**并发 `4`**，同时将分块预填充大小**进一步降至 `2048`**，用更小的单步激活工作区抵消 `+1,020 MiB` 的状态池开销，保持峰值贴近软水位安全区。
6. **应用优化策略 → RTX 5090 D 隔离真机实测对照**：

| 配置方案（具体做法） | 来源 | 盲测稳态 / 实测稳态 (误差) | 盲测冷首轮 / 实测冷首轮 | 冷热落差 (`W0−Med`) | 盲测峰值 / 实测峰值 (误差) | 实测 TPOT | 风险分级（盲测） |
|---|---|---:|---:|---:|---:|---:|---|
| 自回归基线（`262K` 池、`chunk=2048`、并发 `1`） | 锚点 | `13.94 s / 14.93 s` (`-6.6%`) | `13.94 s / 15.39 s` | `+0.47 s` | `26.5 / 26.6 GiB` (`-0.32%`) | `6.07 ms` | `SAFE` |
| DFlash2 单流（`262K` 池、`chunk=4096`、并发 `1`） | 锚点 | `10.67 s / 11.50 s` (`-7.2%`) | `10.67 s / 11.83 s` | `+0.33 s` | `28.7 / 29.0 GiB` (`-0.92%`) | **`2.68 ms`** | `TIGHT_JITTER` |
| **DFlash2 主推（`262K` 池、`chunk=4096`、并发 `2`、`11` 槽）** | **新发现** | `10.20 s /` **`10.85 s`** (`-6.0%`) | `10.20 s /` **`11.44 s`** | **`+0.58 s`** | `28.9 /` **`29.2 GiB`** (`-1.07%`) | **`4.29 ms`** | `TIGHT_JITTER` |
| DFlash2 大分块被截断（`chunk=8192`、配并发 `4` 但 `11` 槽→实为 `2`） | 对照 | `11.56 s / 11.21 s` (`+3.1%`) | `11.56 s / 12.86 s` | **`+1.65 s`** | `29.8 / 30.3 GiB` (`-1.57%`) | `4.39 ms` | `TRANSIENT_SPILL` |
| **DFlash2 零溢页并发 4（`262K` 池、`chunk=2048`、并发 `4`、`21` 槽）** | **新发现** | `10.74 s /` **`11.51 s`** (`-6.8%`) | `10.74 s /` **`11.68 s`** | **`+0.16 s`** | `29.3 /` **`29.5 GiB`** (`-0.78%`) | `7.43 ms` | `TIGHT_JITTER` |
| DFlash2 `524K` 陷阱（`524K` 池、`chunk=8192`、并发 `2`、`11` 槽） | 对照 | `10.10 s / 11.63 s` (`-13.2%`) | **`15.90 s / 16.00 s`** | **`+4.37 s`** | `31.3 / 31.2 GiB` (`+0.42%`) | `4.60 ms` | `TRANSIENT_SPILL` |
| DFlash2 满并发峰值（`262K` 池、`chunk=8192`、并发 `4`、`21` 槽） | 对照 | `9.87 s /` **`10.17 s`** (`-2.9%`) | **`13.95 s / 13.07 s`** | **`+2.90 s`** | `30.6 / 30.5 GiB` (`+0.14%`) | `5.64 ms` | `TRANSIENT_SPILL` |

> **关键结果**：(1) **风险分级 `7/7` 全中**——零溢页组冷热落差均在 **`+0.16 ~ +0.58 s`**，瞬态溢页组均飙升至 **`+1.65 ~ +4.37 s`** 且与盲测 `f_cold` 严格同序；(2) 沙盘新推荐的「`chunk=4096` + 并发 `2` + `11` 槽」全面击败旧「`chunk=8192` + `11` 槽」方案（稳态快 **`363 ms`**、冷启动快 **`1,426 ms`**、省显存 **`1.0 GiB`**），且比「`chunk=8192` + `21` 槽并发 `4`」冷启动快 **`1,632 ms`（`-12.5%`）**、省显存 **`1.3 GiB`**、TPOT 低 **`23.9%`**；(3) 完整实验脚本与原始 JSON 见 [实测报告](experiments/qwen/LONGCTX_ADVISOR_LIVE_REPORT.md)、[盲测推演报告](experiments/qwen/LONGCTX_BLIND_AGENT_WHATIF.md) 与 [已知未闭合误差说明](docs/zh/ROADMAP.md#open-issues)。快速体验本机硬件评估可运行 [examples/local_env_advisor.py](examples/local_env_advisor.py)（`python -m examples.local_env_advisor --preset campus-target`）。

<a id="examples"></a>
## 📂 可运行示例工作区

每个示例均可复制到仓库外独立目录下直接运行并自由修改硬件配置、路由放置与接线策略：

| 示例工作区 | 演示场景 | 运行命令 |
|---|---|---|
| [local_env_advisor.py](examples/local_env_advisor.py) | 本机硬件探测 → 模型/量化显存评估 → Roofline 差距 → Qwen4 标定外推 → What-If 优化 → 真机误差核对全流程 | `python -m examples.local_env_advisor --preset campus-target` |
| [whatif_h800_sandbox_starter.py](examples/whatif_h800_sandbox_starter.py) | 标定基线 What-If 迭代试错沙盘起步器（重叠感知关键路径净空、外推漂移护栏、物理杠杆边界与台账导出） | `python -m examples.whatif_h800_sandbox_starter` |
| [llm_migration_study_v03b.py](examples/llm_migration_study_v03b.py) | 跨模型迁移预估（显存裕度跃迁、四级算子标定覆盖、负迁移风险与最小微基准补测计划） | `python -m examples.llm_migration_study_v03b` |
| [multi_opt_comparison_v03b.py](examples/multi_opt_comparison_v03b.py) | 多结构优化方案对比（结构 Diff 体检、竞争假设区分探针规划、多指标权衡与审阅报告导出） | `python -m examples.multi_opt_comparison_v03b` |
| [uncertainty_sensitivity_v03b.py](examples/uncertainty_sensitivity_v03b.py) | 高不确定性模块参数化分布与无先验全谱系敏感性报告（投机接受长度分布、稀疏注意力索引与分布形状检验） | `python -m examples.uncertainty_sensitivity_v03b` |
| [constrained_dse_v03a.py](examples/constrained_dse_v03a.py) | 二维约束设计空间探索（粗筛剪枝、Pareto 前沿、Minimax-Regret 短名单、1D 反转扫描、瓶颈转移与 SVG 导出） | `python -m examples.constrained_dse_v03a` |
| [colocation_and_cluster_v05.py](examples/colocation_and_cluster_v05.py) | 非线性混部争用、`qos_controller@1` 闭环压制、`fault_profile@1` 故障注入与 `hier_collective@1` 分层集合通信 | `python -m examples.colocation_and_cluster_v05` |
| [hybrid_moe_serving.py](examples/hybrid_moe_serving.py) | 混合 GDN+GQA+MoE 跨 GPU/NPU/TPU 算子归因、图捕获与投机解码对比 | `python -m examples.hybrid_moe_serving` |
| [closed_loop_serving.py](examples/closed_loop_serving.py) | 闭环多轮 Agent 与开环突发混部、`prefix_cache` 与投机接受长度仿真 | `python -m examples.closed_loop_serving` |
| [continuous_batching.py](examples/continuous_batching.py) | 分块/非分块 Prefill、显存不足抢占与 `curve_op` 对比 | `python -m examples.continuous_batching` |
| [tiered_kv_cache.py](examples/tiered_kv_cache.py) | GPU/Host 两级缓存 `write_through` / `write_back` 驱逐与并发回读 | `python -m examples.tiered_kv_cache` |
| [moe_ep.py](examples/moe_ep.py) | 多节点专家并行（EP）、热点路由倾斜、链路降级与局部子系统展开 | `python -m examples.moe_ep` |
| [moe_tbo.py](examples/moe_tbo.py) | 双微批计算—通信重叠（TBO）在 SM 争用下的正反转排名分析 | `python -m examples.moe_tbo` |
| [pd_disagg.py](examples/pd_disagg.py) | 混部 vs PD 分离及跨节点 KV 传输链路降级延迟对比 | `python -m examples.pd_disagg` |
| [analytical_device.py](examples/analytical_device.py) | 设备域驻留、逐域回填与独立释放 | `python -m examples.analytical_device` |
| [tilesight_flashmla.py](examples/tilesight_flashmla.py) | 可选 TileSight 解析后端与 H200 FlashMLA 预设 | `python -m examples.tilesight_flashmla --splits 4` |
| [operator_stream.py](examples/operator_stream.py) | 最小主机提交线程 + 多流 Roofline 算子争用模型 | `python -m examples.operator_stream` |
| [compare_granularity.py](examples/compare_granularity.py) | [staging.json](examples/staging.json) 独占近似 vs 共享资源争用策略反转对照 | `python -m examples.compare_granularity` |

<a id="docs"></a>
## 📚 文档导航

### 使用指南

| 文档 | 内容说明 |
|---|---|
| [工作区指南](docs/zh/WORKSPACE.md) | 职责边界、`@subsystem` 封装、混合粒度、开/闭环流量配置与导出命令行手册 |
| [模型库规范](docs/zh/MODEL_LIBRARY.md) | 7 层标准组件、领域端口契约、算子参数语义与局部细化不变量 |
| [约束设计空间探索指南](docs/zh/ARCHITECTURE_V03A.md) | `Workspace` / `Model` 原生约束搜索、Pareto 前沿、Minimax-Regret 短名单与反转边界扫描 |
| [建模迁移与研究审阅指南](docs/zh/ARCHITECTURE_V03B.md) | Schema v1 结构化模型 Diff、跨模型迁移与负迁移审计、区分探针规划及多方案决策报告 CLI |
| [多机集群、在线迁移与容灾指南](docs/zh/ARCHITECTURE_V05B.md) | `xPyD` PD 分离路由、两阶段在线 KV 迁移与零泄漏回退、EP 热点偏斜与混部升级治理 |
| [What-If 反事实沙盘与迭代推演指南](docs/zh/ARCHITECTURE_V05C.md) | `WhatIfSandbox` / `WhatIfLedger` 关键路径净空、重叠吸收与流翻转崖、外推漂移护栏及 `headroom` / `whatif-report` CLI |
| [项目原理](docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md) | 通用推理仿真理论框架、决策损失、置信边界与跨架构迁移方法 |

### 参与开发与研究文档

面向内核维护者、贡献者与研究协作者的底层契约、路线规划及实证报告：

- **开发与协作**：[工程组织](docs/zh/DEVELOPMENT.md) · [贡献指南](docs/zh/CONTRIBUTING.md) · [行为准则](docs/zh/CODE_OF_CONDUCT.md) · [路线图](docs/zh/ROADMAP.md)
- **底层语义与研究实证**：[内核语义契约](docs/zh/ARCHITECTURE_V01.md) · [解析性能契约](docs/zh/ARCHITECTURE_V02A.md#reference) · [模型充分性与验证研究](docs/research/zh/SUFFICIENCY.md) · [外部仿真器源码调研](docs/research/zh/SIMULATOR_SURVEY.md)

## 🧪 运行测试

```powershell
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
```

完整开发验证命令（含纯标准库回归、代码检查与打包）见 [工程组织](docs/zh/DEVELOPMENT.md#验证)。

## 🙏 致谢与参考项目

InfraRig 在设计与验证过程中从以下开源仿真器、推理系统与公开基准中抽离了可检验的结构不变量与对账锚点（主运行内核仍保持纯 Python 标准库零外部依赖）：

- **体系结构与分布式仿真器**：[gem5](https://github.com/gem5/gem5)、[GPGPU-Sim](https://github.com/gpgpu-sim/gpgpu-sim_distribution)、[Accel-Sim](https://github.com/accel-sim/accel-sim-framework)、[SimGrid](https://simgrid.org/)、[ASTRA-sim](https://github.com/astra-sim/astra-sim)、[Vidur](https://github.com/microsoft/vidur)、[Ptolemy II](https://ptolemy.berkeley.edu/ptolemyII/ptII10.0/ptII10.0.1/doc/main.htm)、[SystemC TLM](https://systemc.org/overview/systemc-tlm/)
- **推理引擎、调度与混部系统**：[vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang)、[Alibaba Koordinator](https://github.com/koordinator-sh/koordinator)、[Llumnix](https://github.com/AlibabaPAI/llumnix)、[DeepEP](https://github.com/deepseek-ai/DeepEP)、[EPLB](https://github.com/deepseek-ai/EPLB)、[llama.cpp](https://github.com/ggml-org/llama.cpp)
- **公开 Profiling 与基准锚点**：[deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data)、[deepseek-ai/open-infra-index](https://github.com/deepseek-ai/open-infra-index)、[mantuoluozk/pd-bench](https://github.com/mantuoluozk/pd-bench)

更多机制映射与边界说明见 [外部仿真器与开源引擎调研](docs/research/zh/SIMULATOR_SURVEY.md)。

## 📄 开源协议

本项目采用 [Apache License 2.0](LICENSE) 许可协议。
