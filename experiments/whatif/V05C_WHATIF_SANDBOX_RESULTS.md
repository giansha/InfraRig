# InfraRig v0.5c What-If 反事实沙盘与迭代优化推演验证报告

> **证据边界声明**：本报告严格区分两类证据：
> - **`calibrated_live_holdout_backtest`（S3）**：基于归档真机留出实测（RTX 5090 D，`v03b-multi-opt` 与 `d3-serving-dse`）的零重拟合反事实回测；
> - **`single_node_calibrated_cluster_extrapolation`（S1 / S2 / S4）**：在已对账的 DeepSeek-V3 H800 公开 Trace 标定基线（Prefill EP32 Wall `-1.16%` / 8 阶段 MAPE `0.71%`；Decode EP128 Wall `+2.15%` / 8 阶段 MAPE `2.80%`）上进行的多机反事实外推；所有跨量化/核态改动的推演均经 `CalibrationEnvelope` 标记为 `kernel_regime_break` 并附带敏感度区间与最小硬件补测清单，不冒充物理多机实测。

相关规格与代码入口：
- 架构与契约：[docs/zh/ARCHITECTURE_V05C.md](../../docs/zh/ARCHITECTURE_V05C.md) · [docs/en/ARCHITECTURE_V05C.md](../../docs/en/ARCHITECTURE_V05C.md)
- Layer 1 纯分析内核：[infrarig/analysis/whatif.py](../../infrarig/analysis/whatif.py)（零 `infrarig.library` / `infrarig.components` 依赖）
- Layer 2 沙盘运行器：[infrarig/library/whatif.py](../../infrarig/library/whatif.py) · CLI：`python -m infrarig.research headroom` / `whatif-report`
- 公共无答案起步器：[examples/whatif_h800_sandbox_starter.py](../../examples/whatif_h800_sandbox_starter.py)

---

## 一、四组验证总览

| 场景 | 证据边界 | 核心验证问题 | 关键结果 | 双后端 (`Heap == SimPy`) |
|---|---|---|---|---|
| **S1 · H800 EP32 Prefill** | `single_node_calibrated_cluster_extrapolation` | 重叠流关键路径净空、单杠杆陷阱与跨流超加性协同 | 识别 `ep_combine/ep_dispatch/ep_notify_layout` 重叠陷阱；单开 IB 2× 仅 `+3.20%`（实现率 `8.62%`、`689.8 ms` 被吸收）；单开 FP4 撞流翻转崖 (`stream_flip_cliff`, `slack_to_flip=317.36 ms` / `198.8 ms` 被吸收)；**FP4+IB 2×** 产出 **`+17.33 pp`** 协同，3-way 协同 **`+17.92 pp`**，全栈组合 **`+63.68%`**（`12,796.2 tok/s/GPU`） | 一致 |
| **S2 · H800 EP128 Decode (`4K→32K/64K`)** | `single_node_calibrated_cluster_extrapolation` | 刚性底噪限制、128-head MLA 算术强度与长上下文策略反转 | 4K 下 HBM `2.39×` 仅加速 **`1.29×`**（`97.96→75.92 ms`）；第一性原理揭示 BF16 128-head 吸收 MLA 算术强度 `241.8 FLOP/B`（算力受限），FlashMLA-FP8 释放 2× 注意力加速；4K 全栈降 TPOT **`-61.39%`**；`32K` 下 4K 软件组合失效（`+9.34%` 仍违约 `< 500 tok/s/GPU`），FlashMLA-FP8 独占恢复可行性并逆转排序（全栈 **`-66.32%`** TPOT，`106.69 ms`） | 一致 |
| **S3 · RTX 5090 D 真机反事实回测** | `calibrated_live_holdout_backtest` | 零重拟合复现真机多指标冲突决策与 WDDM 溢页陷阱 | **`13/13 (100.0%)`** 可区分 `makespan_ms` 对方向一致（`|obs gap| > 3%`；诚实保留 2 对 `<= 3%` 平局带）；`makespan`、`goodput` 与 `mean_tpot` 三个冲突赢家真机 Regret 均为 **`0.000%`**；WDDM 溢页消除收益预测 `+18.96%` vs 实测 `+27.86%`；联动 `D3` 归档锚点 `48/49 (97.96%)` | 一致 |
| **S4 · 零提示外部 Coding Agent 盲测** | `single_node_calibrated_cluster_extrapolation` | 外部 Agent 仅凭 `infrarig/` + `examples/` 自主试错能力 | 独立子代理 `cae191a0` 经 22 次工具调用、**`0` 次读取 `experiments/`**，产出 3 份合法 Schema v1 台账（55 个非基线试验、最大深度 6），100 分制实评 **`100.0 / 100.0`**，并独立发现 1.5× IB 拐点与 32K 下 MTP 符号反转陷阱 | 一致（参考校验） |

---

## 二、S1 · H800 EP32 Prefill 深度推演（重叠崖与双流超加性协同）

- **脚本**：[v05c_h800_prefill_whatif.py](v05c_h800_prefill_whatif.py)
- **标定基线**：4 节点 EP32、61 层、16,384 tok/GPU、4K Prompt；DES Wall = **`2095.77 ms`**（`7817.64 tok/s/GPU`），对齐 `deepseek-ai/profile-data` 实测 `2120.38 ms`（`-1.16%`）。
- **关键路径净空（动手试错前）**：
  - `dominant_group = compute`，流翻转余量 `slack_to_flip_ns = 317.36 ms`。
  - 排名前三杠杆均为 `compute` 组（按 `busy_ns` 顺序无关排序）：`moe_gemm_combined`（`780.41 ms`，`critical_cliff_capped`）、`mla_proj_gemm`（`412.83 ms`）、`elementwise_quant_glue`（`349.32 ms`）。
  - 自动预警重叠陷阱：`overlap_traps = ['ep_combine', 'ep_dispatch', 'ep_notify_layout']`（尽管 `ep_combine` 累计耗时全场最大，但 `91.4%` 被 Compute 流隐藏）。

| 试验 ID | 改动杠杆 | Wall (ms) | 吞吐 (tok/s/GPU) | 相对基线 | 陷阱 / 协同 / 敏感度区间 (`FP4 MFU 3800–5000 bps`) |
|---|---|---:|---:|---:|---|
| `baseline` | 标定基线（FP8 + IB 38 GB/s） | `2095.77` | `7817.64` | `0.00%` | `in_calibrated_domain` |
| `t1_ib800_only` | `ib_bw_gb_s=76` (2× IB) | `2030.69` | `8068.18` | `+3.20%` | **陷阱 (`overlap_absorbed`)**：`realization=8.62%`，`689.8 ms` 被吸收 |
| `t2_fp4_only` | `precision="fp4"` | `1778.41` | `9212.72` | `+17.85%` | **陷阱 (`stream_flip_cliff`)**：`realization=61.49%`，`198.8 ms` 被吸收；`compute→comm` 翻转；敏感区间 `spread=0.0%`（被 Comm 锁死） |
| `t3_notify60_only` | `notify_reduction_pct=60` | `2082.30` | `7868.21` | `+0.65%` | **陷阱 (`overlap_absorbed`)**：`realization=8.62%`，`142.8 ms` 被吸收 |
| `t4_elem_fuse45_only` | `elem_fusion_pct=45` | `1938.58` | `8451.55` | `+8.11%` | 仍在 `compute` 净空内，线性兑现 |
| `t5_fp4_ib800` | `FP4 + IB 2×` | `1514.56` | `10817.68` | `+38.38%` | **2-way 超加性协同 `+17.33 pp`**；敏感带 `[10119.2, 11417.3]` (`12.0%`) |
| `t6_fp4_ib800_notify60` | `FP4 + IB 2× + notify -60%` | `1501.09` | `10914.76` | `+39.62%` | **3-way 超加性协同 `+17.92 pp`**；敏感带 `[10204.1, 11525.5]` (`12.1%`) |
| `t7_full_compound` | `FP4 + IB 2× + notify -60% + elem -45% + exposed=2` | **`1280.38`** | **`12796.20`** | **`+63.68%`** | **Pareto 最优**；敏感带 `[11830.3, 13643.8]` (`14.2%`, `all_feasible=True`) |

---

## 三、S2 · H800 EP128 Decode 深度推演（刚性底噪与 4K → 32K/64K 策略反转）

- **脚本**：[v05c_h800_decode_whatif.py](v05c_h800_decode_whatif.py)
- **标定基线（4K KV）**：16 节点 EP128、60 层、128 reqs/GPU（2×64 微批）、4K KV；DES TPOT = **`97.96 ms`**（`1306.66 tok/s/GPU`），对齐实测 `95.90 ms`（`+2.15%`）。可行性约束：`decode_tps_per_gpu >= 500`。
- **第一性原理物理发现**：128-head 矩阵吸收 BF16 MLA（`shared_kv_latent=True, head_dim=576, v_head_dim=512`）的算术强度为 **`241.8 FLOP/B`**，已越过 H800 有效屋脊点进入**算力受限区**；叠加约 `30 ms` 刚性非 HBM 底噪（RDMA 钩子 + 微核发射 + 空泡），单靠 2.39× HBM 带宽升级（`3350 → 8000 GB/s`）仅带来 **`1.29×`** TPOT 收益（`97.96 → 75.92 ms`）。真实 **FlashMLA-FP8**（`kv_bits=8` + `qk/pv_precision_mult=2`）才解锁 2× 注意力加速并把注意力翻回 HBM 带宽受限。

### 3.1 4K KV 试错轨迹

| 试验 ID | 改动杠杆 | TPOT (ms) | 吞吐 (tok/s/GPU) | 相对基线 | 关键观察 |
|---|---|---:|---:|---:|---|
| `baseline` | 标定基线（4K KV） | `97.96` | `1306.66` | `0.00%` | 可行 (`>= 500`) |
| `t1_hbm8tb_only` | `hbm_bw_gb_s=8000` (2.39×) | `75.92` | `1686.06` | `-22.50%` | 仅 `1.29×` 加速（刚性底噪 + BF16 MLA 算力上限） |
| `t2_graph_only` | `cuda_graph=True` | `90.70` | `1411.19` | `-7.41%` | 压缩元素级发射与空泡 |
| `t3_hook55_only` | `rdma_hook_reduction_pct=55` | `88.58` | `1445.00` | `-9.58%` | 压缩 EP128 计算流 RDMA 钩子 |
| `t4_fp4_weights_only` | `weight_bits=4` | `84.99` | `1506.06` | `-13.24%` | 压缩 MoE/投影权重读取 |
| `t5_fp8_kv_only` | `kv_bits=8` (FlashMLA-FP8) | `83.74` | `1528.47` | `-14.51%` | 4K 下弱于 4K 软件三件套 |
| `t6_mtp1_only` | `mtp_k=1, accept=1.55` | `86.21` | `1484.83` | `-12.00%` | 含接受率不确定区间 |
| `t7_4k_sw_combo` | `Graph + Hook -55% + FP4 W` | `68.36` | `1872.56` | **`-30.22%`** | **4K 下显著胜过单开 FlashMLA-FP8 (`-14.51%`)** |
| `t8_4k_full_mtp` | `4K SW + FlashMLA-FP8 + MTP k=1` | `46.94` | `2726.91` | `-52.08%` | 同卡软件+量化+投机组合 |
| `t9_4k_hbm8tb_full` | `t8 + HBM 8 TB/s` | **`37.82`** | **`3384.19`** | **`-61.39%`** | **4K Pareto 最优** |
| `t10_extrap_64k_kv` | `kv_len=65536` | `566.93` | `225.78` | `+478.74%` | **可行性违约 (`broke_feasibility`)**，`mla_attn_core` 占 Wall `88.56%` |

### 3.2 32K KV 策略完全反转

在 `kv_len=32768` 下，`mla_attn_core` 膨胀至 **`79.53%`** Wall，基线即违约（`404.02 < 500 tok/s/GPU`）：

| 试验 ID | 改动杠杆 | TPOT (ms) | 吞吐 (tok/s/GPU) | 相对 32K 基线 | 可行性 (`>= 500`) |
|---|---|---:|---:|---:|---|
| `baseline` | 32K KV 基线 | `316.81` | `404.02` | `0.00%` | 违约 |
| `t1_32k_4k_sw_combo` | 照搬 4K 软件三件套（无 FP8-KV） | `287.21` | `445.67` | `-9.34%` | **仍违约**（排名被单开 FlashMLA-FP8 彻底反超） |
| `t2_32k_fp8_kv_only` | 单开 FlashMLA-FP8 (`kv_bits=8`) | `202.06` | **`633.47`** | **`-36.22%`** | **恢复可行（Pareto 吞吐端点）** |
| `t3_32k_kv8_hbm8tb_bs32` | `FlashMLA-FP8 + HBM 8 TB/s + seqs_per_mb=32` | **`106.69`** | `599.86` | **`-66.32%`** | **可行（Pareto TPOT 端点）** |

---

## 四、S3 · RTX 5090 D 归档真机留出反事实回测（零重拟合）

- **脚本**：[v05c_5090d_counterfactual_backtest.py](v05c_5090d_counterfactual_backtest.py)
- **证据边界**：直接复用未修改的 `experiments/qwen/v03b_multi_opt_study.py`（零参数修改、零事后重拟合），通过 `WhatIfSandbox.try_model()` 从基线 `ar_mt131k_c4096_cap2` 出发迭代试错全部 5 个留出配置，并与 [V03B_MULTI_OPT_RESULTS.md](../qwen/V03B_MULTI_OPT_RESULTS.md) 真实 RTX 5090 D 观测核对：
  - **可区分对方向一致率（`|obs gap| > 3%`）**：**`13 / 13 (100.0%)`**。
  - **诚实平局带记录（`|obs gap| <= 3%`）**：`ar_mt131k_c4096_cap2` vs `ar_mt524k_c8192_cap2` 位于 3% 平局带内（实测 `+2.20%` vs 预测 `-2.66%`）；`dflash_mt131k_c8192_cap2` vs `dflash_mt131k_c4096_cap2` 方向一致（实测 `-2.65%` vs 预测 `-0.50%`）。
  - **多目标冲突赢家 Regret 全部为 `0.000%`**：
    - `makespan_ms` & `goodput_rps` 最优：沙盘预测 = 真机实测 = `dflash_mt131k_c8192_cap2`（Regret **`0.000%`**）；
    - `mean_tpot_ms` 最优：沙盘预测 = 真机实测 = `dflash_mt131k_c4096_cap1`（Regret **`0.000%`**）；
    - 沙盘 Pareto 前沿精确命中冲突双赢家 `['dflash_mt131k_c8192_cap2', 'dflash_mt131k_c4096_cap1']`。
  - **WDDM 显存溢页悬崖消除（`dflash_mt524k_c8192_cap2 → dflash_mt131k_c8192_cap2`）**：预测收益 **`+18.96%`** vs 真机实测 **`+27.86%`**（同向捕获）。
  - **联动 `D3` 12 候选反转锚点**：引用归档 `d3_multi_dim_dse_frozen.json`，可区分对方向 **`48/49 (97.96%)`**、`K=2` makespan Regret **`0.000%`**、实测反转 `mt131k`（`8192: 1743.49 ms < 4096: 1788.40 ms`）vs `mt524k`（`2048: 1948.98 ms < 8192: 2582.56 ms`）。

---

## 五、S4 · 零提示外部 Coding Agent 实战盲测与转录审计

- **评分器**：[v05c_blind_agent_whatif_trial.py](v05c_blind_agent_whatif_trial.py)（`score_blind_whatif_ledgers`，100 分制，直接校对 Schema v1 台账与物理杠杆边界）
- **盲测隔离审计（子代理 `cae191a0-7fe6-4972-87a0-cb1db3289bb9`）**：
  - 仅允许读取 `infrarig/`、`docs/` 与中性起步器 `examples/whatif_h800_sandbox_starter.py`，明确禁止访问 `experiments/`。
  - 事后审计 `transcript.jsonl`（38 条记录、22 次工具调用）：**`EXP_TOOL_HITS = []`（`0` 次读取或搜索 `experiments/`）**，仓库工作区 **`0` 处改动**。
- **盲测得分**：**`100.0 / 100.0`**（深度与合法性 `25/25` · 单杠杆陷阱发现 `25/25` · 组合策略与反转掌握 `30/30` · 外推诚实度 `20/20`），物理杠杆违规数 `0`。
- **外部 Agent 独立发现的高价值结论（超出预设参考脚本）**：
  1. **Prefill EP32 1.5× IB 拐点**：发现 `ib_bw_gb_s=57` 已将主瓶颈翻回 `compute` 并拿走 2× IB 全栈收益的 `98.3%`（`+62.58%` vs `+63.68%`），同时证实升级 NVLink 2× 仅增 `+0.13 pp`，可直接省去 NVLink 升级。
  2. **Decode 32K 下 MTP 符号完全反转**：独立发现 4K 下与 FlashMLA-FP8 产生 `+9.46 pp` 协同的 MTP，在 32K 下因算力受限的 `(k+1)×` 验证开销而导致 TPOT **倒退 `-20% ~ -31%`** 并在悲观角触发 500 tok/s/GPU 违约，从而给出“短/中上下文开 MTP、长上下文 `>= 16K–32K` 关 MTP + 开 FlashMLA-FP8 + `seqs=32`”的路由切换策略（同卡 H800 32K TPOT `-67.63%`，HBM 8 TB/s `-73.29%`）。
  3. **6 条按不确定度排序的最小硬件补测探针**：优先标定 FlashMLA-FP8 单卡算子与 FP4 MoE/量化胶水融合，明确建议跳过无收益的 NVLink 升级探针。

---

## 六、离线一键复现入口

```powershell
# 运行全部 v0.5c 单元、CLI、S1–S4 研究回归（含 Heap == SimPy 双后端等价校验）
uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q `
  tests/analysis/test_whatif_analysis.py `
  tests/library/test_whatif_sandbox.py `
  tests/research/test_v05c_whatif_studies.py

# 单独运行各场景脚本
uv run --offline --no-project python -m experiments.whatif.v05c_h800_prefill_whatif
uv run --offline --no-project python -m experiments.whatif.v05c_h800_decode_whatif
uv run --offline --no-project python -m experiments.whatif.v05c_5090d_counterfactual_backtest
uv run --offline --no-project python -m experiments.whatif.v05c_blind_agent_whatif_trial

# 体验零答案起步器与 CLI
uv run --offline --no-project python -m examples.whatif_h800_sandbox_starter
uv run --offline --no-project python -m infrarig.research headroom --help
uv run --offline --no-project python -m infrarig.research whatif-report --help
```
