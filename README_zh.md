<div align="center">

[English](./README.md) | 简体中文

<img src="docs/assets/logo.svg" alt="InfraRig" width="340">

<h3>零依赖大模型推理离散事件仿真与 What-If 反事实调优实验场</h3>

<p>
  在投入昂贵 GPU 集群压测之前，提前算清显存溢页悬崖、计算—通信重叠陷阱与推理配置权衡。
</p>

<p>
  <a href="https://github.com/giansha/InfraRig/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/giansha/InfraRig/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.6.0-6366F1?style=flat-square" alt="Release v0.6.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Runtime_Deps-Zero_(Stdlib)-10B981?style=flat-square" alt="零运行依赖">
  <img src="https://img.shields.io/badge/Catalog-62_Blocks_%C2%B7_7_Layers-0EA5E9?style=flat-square" alt="7 层 62 个标准积木">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="#quickstart">快速开始</a> ·
  <a href="#ai-agents">搭配 AI Agent</a> ·
  <a href="#benchmarks">实测精度与验证</a> ·
  <a href="#local-sizing">本机 GPU 评估</a> ·
  <a href="#why-infrarig">为什么选择</a> ·
  <a href="#layers">7 层模型库</a> ·
  <a href="#examples">示例</a> ·
  <a href="#docs">文档</a>
</p>

</div>

---

**InfraRig** 是一款面向推理基础设施工程师与 AI Coding Agent 的确定性离散事件仿真（DES）与反事实调优工作台。使用纯 Python 组合异构硬件（`GPU` / `NPU` / `TPU`）、HuggingFace 模型结构、调度器、分层缓存与通信拓扑——无需真实 GPU 即可探索约束设计空间、定位隐蔽瓶颈，并在获得实机 Trace 后精准对账。

- **真实 Trace 与真机留出实证**：DeepSeek-V3 H800 EP32 Prefill / EP128 Decode 单卡单层标定后 Wall 误差仅 **`-1.16%` / `+2.15%`**；RTX 5090 D 128K–524K 超长上下文真机留出峰值显存 MAPE **`0.75%`**，风险分级 **`7/7`** 全中。
- **纯 Python 3.11+ 标准库**：零第三方运行依赖、精确有理数流求解器、零代码 JSON 编译重放，原生导出 Perfetto Trace、Mermaid 拓扑与独立 SVG 泳道图。
- **工程师与 AI Agent 双原生**：内置约束 DSE、`WhatIfSandbox` 重叠感知关键路径净空、外推漂移护栏与静态结构审计。

<p align="center">
  <img src="docs/assets/terminal_demo.svg" alt="InfraRig 本机硬件评估与 What-If 沙盘终端演示" width="94%">
</p>

<a id="quickstart"></a>
## ⚡️ 30 秒快速开始

### 1. 立即运行（无需 GPU）

```bash
git clone https://github.com/giansha/InfraRig.git
cd InfraRig

# 在隔离环境中直接运行本机硬件评估与 What-If 推演全流程
uv run --no-project python -m examples.local_env_advisor --preset rtx-5090d-32g

# 或可编辑安装（含 pytest 与可选 SimPy 等价校验后端）
python -m pip install -e ".[test]"
```

> 去掉 `--preset` 参数即可自动探测你当前机器的 NVIDIA GPU、显存、CPU 与内存。

### 2. 用 Python 搭建并重放第一个仿真模型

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

### 3. 命令行目录查询、独立重放与可视化导出

```bash
# 查询 7 层标准目录（62 个积木、7 个硬件/构图模板）
python -m infrarig.library --layer operator
python -m infrarig.library grouped_moe_op@1

# 重放零代码 JSON 并导出 Perfetto Trace、Mermaid 拓扑与纯 SVG 泳道图
python -m infrarig examples/moe_ep.json \
  --export-trace /tmp/moe.perfetto.json \
  --export-mermaid /tmp/moe.mmd \
  --export-svg /tmp/moe.svg \
  --collapse dispatch --collapse combine
```

<a id="ai-agents"></a>
## 🤖 搭配 AI Coding Agent 使用

InfraRig 原生面向 Claude Code、Codex、Cursor、Antigravity 等 Coding Agent 设计：标准库可通过命令行自省（`python -m infrarig.library`），`WhatIfSandbox` 会自动输出重叠感知净空、因果差分与外推漂移警告，防止 Agent 凭空臆造加速比。

在仓库内直接把下面这段提示词交给你的 Coding Agent：

```text
阅读 infrarig/library/ 与 docs/zh/WORKSPACE.md，用标准积木为 <你的模型> 在
<你的 GPU/集群> 上搭建 <上下文长度与并发> 仿真模型，先审计显存裕度与结构不变量，
再使用 WhatIfSandbox 推演最优延迟/吞吐权衡方案，并列出需要单卡微基准补测的假设项。
```

在 H800 多机沙盘与 RTX 5090 D 128K 超长上下文的零提示盲测中，仅读源码与文档的外部 Coding Agent 取得了 **`100.0 / 100.0`**（0 违规杠杆），并自主发现了**两个经真机实测验证的零溢页更优配置**。

<a id="benchmarks"></a>
## 📊 实测精度与 What-If 策略发现

所有实验均严格区分**零实测先验推导**、**单卡/单层标定外推**与**真机留出实测**。

### 1. 大规模集群真实 Trace 对账（DeepSeek-V3 H800 公开 Profiling）

对照 [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data) 公开 H800 实测 Trace（Prefill：4 节点 EP32、61 层、16,384 tok/GPU、4K Prompt，实测 `2120.38 ms`；Decode：16 节点 EP128、60 层、128 reqs/GPU、4K KV，实测 `95.90 ms`）：

| 场景 | 建模档位 | 证据边界 | Wall 预测 | Wall 实测 | Wall 误差 | 8 大阶段 MAPE |
|---|---|---|---:|---:|---:|---:|
| **Prefill (EP32)** | 粗略零标定 | 默认效率先验，对称注意力，忽略通信同步/胶水 | `1958.73 ms` | `2120.38 ms` | `-7.62%` | `41.63%` |
| **Prefill (EP32)** | 结构完整零标定 | **零实测拟合**；补齐非对称 MLA、EP 胶水、通信同步与露尾 | `2260.45 ms` | `2120.38 ms` | `+6.61%` | `20.16%` |
| **Prefill (EP32)** | **单卡/单层标定外推** | 同一多机拓扑注入单卡 MFU/MBU 与单层 IB/同步标定 | **`2095.77 ms`** | `2120.38 ms` | **`-1.16%`** | **`0.71%`** |
| **Decode (EP128)** | 粗略零标定 | 默认效率先验，未启共享潜在 KV，忽略 RDMA 钩子与空泡 | `45.98 ms` | `95.90 ms` | `-52.05%` | `55.89%` |
| **Decode (EP128)** | 结构完整零标定 | **零实测拟合**；共享潜在 MLA、吸收 `bmm`、RDMA 钩子 | `67.68 ms` | `95.90 ms` | `-29.42%` | `23.07%` |
| **Decode (EP128)** | **单卡/单层标定外推** | 同一多机拓扑注入单卡小 Batch MBU 与单层 RDMA 钩子 | **`97.96 ms`** | `95.90 ms` | **`+2.15%`** | **`2.80%`** |

### 2. What-If 反事实沙盘：避开陷阱、发现协同与策略反转

<p align="center">
  <img src="docs/assets/whatif_simulation_model.svg" alt="InfraRig 标准积木仿真模型拓扑与 Agent What-If 迭代闭环" width="100%">
</p>

| 推演场景与证据边界 | 直觉做法为何踩坑 | `WhatIfSandbox` 推演发现的有效策略 |
|---|---|---|
| **大模型 Prefill 并行重叠**<br>DeepSeek-V3 H800 EP32（*单卡/单层外推*） | IB 翻倍吞吐仅 **`+3.20%`**（`689.8 ms` 被并行计算掩蔽）；单切 FP4 撞上通信崖停在 **`+17.85%`** | 跨流配对 **`FP4 + IB 2×`** 释放 **`+17.33 pp`** 超加性协同（全栈 **`+63.68%`**，`12,796 tok/s/GPU`）；锁定 **`1.5× IB`**（`98.3%` 收益拐点），否决 2× NVLink（`< 0.15 pp`） |
| **长上下文 Decode 策略反转**<br>DeepSeek-V3 H800 EP128 `4K→32K`（*单卡/单层外推*） | 4K 猛提 `2.39×` HBM 仅换 **`1.29×`** TPOT；将 4K 胜出组合 + MTP 照搬到 32K 会**击穿 500 tok/s/GPU SLA**（MTP 反跌 **`-20% ~ -31%`**） | 按上下文动态切换：4K 用 `CUDA Graph + 钩子削减 + FP4 + MTP`（降 TPOT **`-61.39%`**）；32K 及时关闭 MTP、以 **FlashMLA-FP8** 独占恢复 SLA 并缩批（降 TPOT **`-66.32% ~ -73.29%`**） |
| **多目标冲突真机留出回测**<br>RTX 5090 D 服务（*零重拟合真机留出*） | 盲目拉大上下文配额触发隐性 WDDM 显存溢页悬崖；高吞吐与低 TPOT 指向互斥配置 | 从单一自回归基线出发零重拟合推演：两两排序 **`13/13 (100%)`** 命中真机，提前识破溢页悬崖（预测 `+18.96%` vs 实测 `+27.86%`），**`0.000%`** 选型损失同时命中双赢家 |
| **零提示外部 AI Agent 盲测**<br>H800 Prefill + Decode（*无答案盲测*） | 无人工先验提示，仅读源码与中性起步器 | 自主完成 **55 轮分支试错**，满分 **`100.0 / 100.0`**（0 违规杠杆），并输出按风险排序的**最小单卡补测清单** |

- **更多实证亮点**：
  - **约束 DSE 与跨模型迁移（RTX 5090 D 真机留出）**：3D 约束 DSE 达到 `K=2` 选型损失 **`0.000%`**（搜索缩减 `83.33%`、MAPE `2.56%`）；跨模型迁移（`Qwen3.8-27B → DeepSeek-R1-32B`）显存 MAPE **`1.47%`**，补测 1 个探针后 TPOT MAPE **`3.47%`**。
  - **超长上下文与分层缓存（8K–502K 真实 Agent 运行）**：16 组运行 `0` OOM，500K/8K 扩展斜率误差 **`2.57%`**，覆盖 Radix 页级尾部驱逐、混合 SSM 延迟分叉检查点与 L2 Swap/Recompute 抢占。
  - **PD 分离与在线迁移（公开锚点）**：精确复现 [pd-bench](https://github.com/mantuoluozk/pd-bench) 24 卡 `1P2D` 与 [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB) 专家均衡；[Llumnix](https://github.com/AlibabaPAI/llumnix) 两阶段 Pre-copy 在 `4K → 128K` 下停顿恒为 $O(1)$ 且断网零池泄漏。详见 [集群验证报告](experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md) 与 [What-If 验证报告](experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md)。

<a id="local-sizing"></a>
## 🔬 本机 GPU 评估、标定外推与真机验证（RTX 5090 D · 128K 长上下文）

在单卡 **RTX 5090 D 32 GB 工作站**上运行 **128K 共享前缀 + 6 请求错峰并发长上下文负载**（每轮 `614,400` prompt tokens，峰值唯一 KV `221,952` tokens），完整走通 **硬件探测 → 量化显存评估 → 100% Roofline 上限 → 单流锚点标定外推 → 盲测 Agent What-If 发现新方案 → 真机实测对照**：

<p align="center">
  <img src="docs/assets/local_longctx_advisor_model.svg" alt="RTX 5090 D 超长上下文混合推理仿真建模图与 6 步本地评估闭环" width="100%">
</p>

1. **硬件与量化筛查**：直接判定 `Qwen4-35B-A3B` BF16（`68–76 GiB`）与 FP8（`36–40 GiB`）**OOM**；NVFP4 MoE + FP4 KV + DFlash2 跨 7 组真机实测的**峰值显存预测 MAPE 仅 `0.75%`**。
2. **Roofline 上限与单流外推发现新方案**：`EfficiencySpec.roofline()` 给出纯自回归上限 `9.02 s`、DFlash2 上限 `7.39 s`。仅向盲测 Agent 提供**单流（并发=1）锚点**（不提供任何并发≥2 或 `524K` 实测），Agent 自动揪出 3 个隐蔽陷阱——(a) 默认 `11` 个循环状态槽在投机模式下静默将并发 `4` 截断为 `2`；(b) 扩容至 `21` 槽增加 `+1,020 MiB` 显存，搭配 `chunk=8192` 会触发冷启动溢页悬崖；(c) `524K` KV 池空载即越过软水位——并新发现 **2 个零溢页优化方案**：
   - **主推均衡赢家**：保持 `262K` KV 池与默认 **`11` 个循环状态槽**，开启 **DFlash2**，显式设**并发上限为 `2`**，并将**分块预填充从 `8192` 收紧至 `4096`**，不付额外状态池显存税即可把峰值压回安全区。
   - **零溢页并发 4 备选**：将循环状态槽扩至 **`21`** 以解锁真**并发 `4`**，同时将**分块预填充进一步降至 `2048`**，用更小的单步激活工作区抵消 `+1,020 MiB` 状态池开销。

| 配置方案 | 来源 | 盲测 / 实测稳态 (误差) | 盲测 / 实测冷首轮 | 冷热落差 (`W0−Med`) | 盲测 / 实测峰值 (误差) | 实测 TPOT | 风险分级 |
|---|---|---:|---:|---:|---:|---:|---|
| 自回归基线（`262K`、`chunk=2048`、并发 `1`） | 锚点 | `13.94 / 14.93 s` (`-6.6%`) | `13.94 / 15.39 s` | `+0.47 s` | `26.5 / 26.6 GiB` (`-0.32%`) | `6.07 ms` | `SAFE` |
| DFlash2 单流（`262K`、`chunk=4096`、并发 `1`） | 锚点 | `10.67 / 11.50 s` (`-7.2%`) | `10.67 / 11.83 s` | `+0.33 s` | `28.7 / 29.0 GiB` (`-0.92%`) | **`2.68 ms`** | `TIGHT_JITTER` |
| **DFlash2 主推（`262K`、`chunk=4096`、并发 `2`、`11` 槽）** | **新发现** | `10.20 /` **`10.85 s`** (`-6.0%`) | `10.20 /` **`11.44 s`** | **`+0.58 s`** | `28.9 /` **`29.2 GiB`** (`-1.07%`) | **`4.29 ms`** | `TIGHT_JITTER` |
| DFlash2 大分块被截断（`chunk=8192`、`11` 槽→实为 `2`） | 对照 | `11.56 / 11.21 s` (`+3.1%`) | `11.56 / 12.86 s` | **`+1.65 s`** | `29.8 / 30.3 GiB` (`-1.57%`) | `4.39 ms` | `TRANSIENT_SPILL` |
| **DFlash2 零溢页并发 4（`262K`、`chunk=2048`、并发 `4`、`21` 槽）** | **新发现** | `10.74 /` **`11.51 s`** (`-6.8%`) | `10.74 /` **`11.68 s`** | **`+0.16 s`** | `29.3 /` **`29.5 GiB`** (`-0.78%`) | `7.43 ms` | `TIGHT_JITTER` |
| DFlash2 `524K` 陷阱（`524K`、`chunk=8192`、并发 `2`、`11` 槽） | 对照 | `10.10 / 11.63 s` (`-13.2%`) | **`15.90 / 16.00 s`** | **`+4.37 s`** | `31.3 / 31.2 GiB` (`+0.42%`) | `4.60 ms` | `TRANSIENT_SPILL` |
| DFlash2 满并发峰值（`262K`、`chunk=8192`、并发 `4`、`21` 槽） | 对照 | `9.87 /` **`10.17 s`** (`-2.9%`) | **`13.95 / 13.07 s`** | **`+2.90 s`** | `30.6 / 30.5 GiB` (`+0.14%`) | `5.64 ms` | `TRANSIENT_SPILL` |

> **关键结果**：风险分级 **`7/7`** 全中；沙盘主推的「`chunk=4096` + 并发 `2` + `11` 槽」全面击败旧「`chunk=8192` + `11` 槽」（稳态快 `363 ms`、冷启动快 `1,426 ms`、省显存 `1.0 GiB`），且比「`chunk=8192` + `21` 槽」冷启动快 `12.5%`、省显存 `1.3 GiB`、TPOT 低 `23.9%`。完整报告：[实测报告](experiments/qwen/LONGCTX_ADVISOR_LIVE_REPORT.md) · [盲测报告](experiments/qwen/LONGCTX_BLIND_AGENT_WHATIF.md) · [已知未闭合误差](docs/zh/ROADMAP.md#open-issues)。

<a id="why-infrarig"></a>
## 🎯 为什么选择 InfraRig？

| 能力维度 | 静态估算 / 黑盒曲线拟合 | InfraRig |
|---|---|---|
| **共享资源争用** | 将并发流算作独占带宽或叠加固定重叠 | 基于唯一物理资源身份与精确有理数流求解器动态重算（支持线性共享、上限与非线性并发折损） |
| **执行边界与因果** | 将准备、排队、DMA 与计算揉成单段时长 | 显式区分 `Intent → Submission → Span → Visibility` 与容量租约生命周期 |
| **未实测前预推演** | 必须先拿到端到端真机压测数据 | 从 `DeviceSpec` + HuggingFace `ModelArch` + `QuantPolicy` 第一性原理推导，可选接入逐层 CSV `CalibrationStore` |
| **系统拓扑自由度** | 把特定推理引擎或集群模板写死在引擎里 | **标准库提供积木，用户工作区拥有拓扑**——用 `@subsystem`、`refine`、`expand` 自由混配粗细粒度 |
| **可审计与可重放** | 仿真逻辑与临时脚本强耦合 | 纯标准工作区可编译为零代码 JSON，跨 `Heap` / `SimPy` 后端逐比特等价重放 |

<a id="layers"></a>
## 🧱 7 层标准模型库（62 个积木）

| 结构层级 | 核心积木 | 刻画的物理机制 |
|---|---|---|
| **1. 算子级** (`operator`) | `gemm_op@1`、`gqa_attention_op@1`、`linear_attn_op@1`、`grouped_moe_op@1`、`expert_cache_op@1`、`elementwise_op@1`、`roofline_op@1` | FLOPs/访存、非对称与共享潜在 MLA、稀疏 Top-K 选页、事务对齐、EP 热点木桶、CPU/GPU 专家缓存预热、微基准 `calib_points` |
| **2. 执行流** (`execution`) | `command_ring_buffer@1`、`request_ingress@1`、`launch_overhead_op@1`、`host_thread@1`、`fork_join@1` | 有界 Host–GPU 命令环、主机分词/IPC 限速、Eager vs Graph 图捕获批上限 |
| **3. 设备级** (`device`) | `GPU`/`NPU`/`TPU` 抽象、`spec_serving_batcher@1`、`radix_prefix_cache@1`、`tiered_cache@1`、`state_pool_gate@1` | 分页 KV 租约、水位 `swap`/`recompute` 抢占、树形 Radix 驱逐、耦合混合 SSM 状态池、投机草稿+验证 |
| **4. 节点级** (`node`) | `NodeSpec`、`node@1`、`device@1` | 多核 `host` 周期、机内 `local` 互连、单向网卡 `tx`/`rx` 物理边界 |
| **5. 通信级** (`comm`) | `hier_collective@1`、`rdma_path@1`、`all_reduce@1`、`kv_transfer@1`、`topk_router@1` | $\alpha$-$\beta$ 链路争用、机内/跨机分层流水、小包协议阶跃、启动偏斜、KV 租约背压 |
| **6. 集群级** (`cluster`) | `pd_router@1`、`live_kv_migrator@1`、`qos_controller@1`、`qos_escalation_controller@1`、`fault_profile@1` | `xPyD` PD 分离路由、两阶段 Pre-copy 在线迁移、延迟遥测 QoS 闭环压制、定时故障注入 |
| **7. 流量源** (`workload`) | `open_workload@1`、`closed_loop_source@1`、`request_source@1`、`migration_driver@1` | 恒定/泊松/突发开环流量、带思考时间抖动与 SLO 统计的闭环多轮会话 |

完整参数契约与端口规范见 [模型库规范](docs/zh/MODEL_LIBRARY.md)。

<a id="examples"></a>
## 📂 可运行示例

| 示例工作区 | 演示场景 | 运行命令 |
|---|---|---|
| [local_env_advisor.py](examples/local_env_advisor.py) | 本机 GPU 探测 → 量化显存评估 → Roofline 差距 → What-If 推演 → 真机误差核对 | `python -m examples.local_env_advisor --preset rtx-5090d-32g` |
| [whatif_h800_sandbox_starter.py](examples/whatif_h800_sandbox_starter.py) | 标定 H800 What-If 沙盘起步器（重叠感知净空、漂移护栏与台账导出） | `python -m examples.whatif_h800_sandbox_starter` |
| [constrained_dse.py](examples/constrained_dse.py) | 二维约束 DSE（Pareto 前沿、Minimax-Regret 短名单、反转边界扫描与 SVG） | `python -m examples.constrained_dse` |
| [llm_migration_study.py](examples/llm_migration_study.py) | 跨模型迁移预估、负迁移审计与最小微基准补测计划 | `python -m examples.llm_migration_study` |
| [colocation_and_cluster.py](examples/colocation_and_cluster.py) | 非线性混部争用、QoS 闭环压制、故障注入与分层集合通信 | `python -m examples.colocation_and_cluster` |
| [hybrid_moe_serving.py](examples/hybrid_moe_serving.py) | 混合 GDN+GQA+MoE 跨 GPU/NPU/TPU 图捕获与投机解码对比 | `python -m examples.hybrid_moe_serving` |

<details>
<summary><b>展开查看全部 18 个可运行示例</b></summary>

| 示例工作区 | 场景 | 运行命令 |
|---|---|---|
| [multi_opt_comparison.py](examples/multi_opt_comparison.py) | 多优化方案结构 Diff、竞争假设探针与审阅报告 | `python -m examples.multi_opt_comparison` |
| [uncertainty_sensitivity.py](examples/uncertainty_sensitivity.py) | 高不确定性模块参数化分布与无先验全谱系敏感性报告 | `python -m examples.uncertainty_sensitivity` |
| [closed_loop_serving.py](examples/closed_loop_serving.py) | 闭环多轮 Agent 与开环突发混部、`prefix_cache` 仿真 | `python -m examples.closed_loop_serving` |
| [continuous_batching.py](examples/continuous_batching.py) | 分块/非分块 Prefill 与显存不足抢占 | `python -m examples.continuous_batching` |
| [tiered_kv_cache.py](examples/tiered_kv_cache.py) | GPU/Host 两级缓存 `write_through` / `write_back` | `python -m examples.tiered_kv_cache` |
| [moe_ep.py](examples/moe_ep.py) | 多节点专家并行、热点倾斜与局部子系统展开 | `python -m examples.moe_ep` |
| [moe_tbo.py](examples/moe_tbo.py) | 双微批计算—通信重叠（TBO）在 SM 争用下的反转分析 | `python -m examples.moe_tbo` |
| [pd_disagg.py](examples/pd_disagg.py) | 混部 vs PD 分离与跨节点 KV 链路降级延迟 | `python -m examples.pd_disagg` |
| [analytical_device.py](examples/analytical_device.py) | 设备域驻留、逐域回填与独立释放 | `python -m examples.analytical_device` |
| [tilesight_flashmla.py](examples/tilesight_flashmla.py) | 可选 TileSight 解析后端与 H200 FlashMLA 预设 | `python -m examples.tilesight_flashmla --splits 4` |
| [operator_stream.py](examples/operator_stream.py) | 最小主机提交线程 + 多流 Roofline 算子争用 | `python -m examples.operator_stream` |
| [compare_granularity.py](examples/compare_granularity.py) | 独占近似 vs 共享资源争用决策反转对照 | `python -m examples.compare_granularity` |

</details>

<a id="docs"></a>
## 📚 文档导航

- **使用指南**：
  [工作区指南](docs/zh/WORKSPACE.md) ·
  [模型库规范](docs/zh/MODEL_LIBRARY.md) ·
  [约束设计空间探索](docs/zh/CONSTRAINED_DSE.md) ·
  [建模迁移与审阅](docs/zh/MIGRATION_AND_REVIEW.md) ·
  [多机集群与在线迁移](docs/zh/CLUSTER_AND_MIGRATION.md) ·
  [What-If 反事实沙盘](docs/zh/WHATIF_SANDBOX.md) ·
  [项目原理](docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md)
- **内核契约、路线图与贡献**：
  [内核语义契约](docs/zh/CORE_CONTRACT.md) ·
  [解析性能契约](docs/zh/ANALYTICAL_MODEL.md#reference) ·
  [模型充分性研究](docs/research/zh/SUFFICIENCY.md) ·
  [外部仿真器调研](docs/research/zh/SIMULATOR_SURVEY.md) ·
  [路线图](docs/zh/ROADMAP.md) ·
  [更新日志](CHANGELOG.md) ·
  [贡献指南](docs/zh/CONTRIBUTING.md)

## 🧪 运行测试

```bash
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
```

## 🙏 致谢与参考项目

InfraRig 在设计与验证过程中从以下开源项目抽离了可检验的结构不变量与公开锚点（运行内核保持纯 Python 标准库零依赖）：

- **仿真器**：[gem5](https://github.com/gem5/gem5)、[GPGPU-Sim](https://github.com/gpgpu-sim/gpgpu-sim_distribution)、[Accel-Sim](https://github.com/accel-sim/accel-sim-framework)、[SimGrid](https://simgrid.org/)、[ASTRA-sim](https://github.com/astra-sim/astra-sim)、[Vidur](https://github.com/microsoft/vidur)、[Ptolemy II](https://ptolemy.berkeley.edu/ptolemyII/ptII10.0/ptII10.0.1/doc/main.htm)、[SystemC TLM](https://systemc.org/overview/systemc-tlm/)
- **推理引擎与系统**：[vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang)、[Alibaba Koordinator](https://github.com/koordinator-sh/koordinator)、[Llumnix](https://github.com/AlibabaPAI/llumnix)、[DeepEP](https://github.com/deepseek-ai/DeepEP)、[EPLB](https://github.com/deepseek-ai/EPLB)、[llama.cpp](https://github.com/ggml-org/llama.cpp)
- **公开 Profiling 与基准**：[deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data)、[deepseek-ai/open-infra-index](https://github.com/deepseek-ai/open-infra-index)、[mantuoluozk/pd-bench](https://github.com/mantuoluozk/pd-bench)

## 📄 开源协议

本项目采用 [Apache License 2.0](LICENSE) 许可协议。
