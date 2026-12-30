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

运行 [examples/local_env_advisor.py](examples/local_env_advisor.py)（纯标准库自动探测 `nvidia-smi` 与系统内存；附加 `--preset campus-target` 可离线复现以下 **RTX 5090 D** 工作站全流程），一次串通**硬件探测 → 可部署模型与显存评估 → 100% Roofline 差距 → 单卡标定基线误差 → What-If 优化推演 → 应用后实测误差**：

```text
=== [1] Hardware Probe ===
gpu     : NVIDIA GeForce RTX 5090 D (32,607 MiB VRAM, 32,187 MiB free, driver 621.47)
cpu/ram : Intel(R) Core(TM) Ultra 7 265K (20 threads) · 63.37 GiB RAM

=== [2] Deployable Models & Quantization Tiers (estimate_memory_budget) ===
model_and_quant                    weights_GiB est_total_GiB headroom_GiB  deploy?
Llama-3-8B (BF16)                        13.98         17.98        13.86      YES
DeepSeek-R1-32B (W4A16)                  16.44         22.44         9.41      YES
Qwen4-35B-A3B (NVFP4)                    18.19         21.01        10.83      YES
Qwen4-35B-A3B (NVFP4 + DFlash2)          18.19         23.11         8.73      YES
Qwen4-35B-A3B (FP8)                      31.89         35.26        -3.41 NO (OOM)
Qwen4-35B-A3B (BF16)                     63.20         67.81       -35.97 NO (OOM)

=== [3] First-Principles Qwen4-35B-A3B-NVFP4 vs 100% Roofline (prompt=4096, out=128) ===
tier                     TTFT_ms   TPOT_ms     tok_s  top_bottleneck
roofline_100%              54.65     1.193     838.0  grouped_moe (38%)
default_zero_fit_prior     91.65     1.634     611.9  grouped_moe (37%)
-> TPOT gap vs 100% Roofline: +36.9% (op_eff=69.5%, sys_eff=68.9%)

=== [4] Qwen4 Single-GPU Calibrated Baseline vs Live RTX 5090 D (campus-target) ===
workload: 4 simultaneous cold requests [2048, 4096, 8192, 12288] -> 128 out tok each
baseline: ar_mt131k_c4096_cap2 (autoregressive, mt=131k, chunk=4096, cap=2)
  makespan_ms  : pred  2721.11  obs  2745.27  err -0.88%
  mean_tpot_ms : pred    7.506  obs    6.973  err +7.64%

=== [5] What-If Counterfactual Optimization Exploration (WhatIfSandbox) ===
candidate                    pred_mk  vs_base  pred_tpot  f_spill  note
ar_mt524k_c8192_cap2         2793.58    +2.7%      7.596    0.116
dflash_mt131k_c4096_cap2     1653.79   -39.2%      3.920    0.000
dflash_mt131k_c8192_cap2     1645.54   -39.5%      3.903    0.000  makespan/goodput pick
dflash_mt131k_c4096_cap1     1914.64   -29.6%      1.550    0.000  low-TPOT pick
dflash_mt524k_c8192_cap2     2030.45   -25.4%      4.603    0.551  WDDM SPILL TRAP

=== [6] Applied Strategies vs Live RTX 5090 D Measurements (Zero Refit) ===
strategy                    pred_mk   obs_mk   mk_err pred_tpot obs_tpot  vs_base_mk
ar_mt131k_c4096_cap2        2721.11  2745.27   -0.88%     7.506    6.973       +0.0%
dflash_mt131k_c8192_cap2    1645.54  1416.84  +16.14%     3.904    1.527      -48.4%
dflash_mt131k_c4096_cap1    1914.64  1781.40   +7.48%     1.550    1.295      -35.1%
dflash_mt524k_c8192_cap2    2030.45  1964.12   +3.38%     4.603    1.704      -28.5%
```

> **证据边界说明**：第 1 步为 `campus-target` 主机实时探测；第 2–3 步为基于公开规格与默认效率先验的实测前推导（可随时传入 `CalibrationStore` CSV 微基准实测替代默认先验）；第 4–6 步对照 [v03b_multi_opt_reveal_observed.jsonl](experiments/qwen/data/v03b_multi_opt_reveal_observed.jsonl) 归档的 RTX 5090 D SGLang 真机实测。应用推荐策略后 makespan 降 **`-48.4%`**（Goodput `0.91 → 2.82 req/s`）、最低 TPOT 降 **`-81.4%`**，沙盘提前预警的 `mt=524k` 显存溢页陷阱实测比 `mt=131k` 慢 **`+38.6%`**。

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
