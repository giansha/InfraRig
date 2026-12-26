# Qwen4 `chunked_prefill_size=8192` 异常慢速诊断报告（Gate 3.2）

> 证据边界：本文所有实测数据来自 `campus-target` RTX 5090 D（`32,607 MiB` GDDR7，WSL2 `Ubuntu-Qwen4` / Windows WDDM，`nsys 2026.1.3` + CUDA 13.0 + PyTorch `2.14.1+cu130`），归档切片见 [p0_8192_clean_trace.json](../../../experiments/qwen/data/p0_8192_clean_trace.json)，离线复现脚本见 [prefill_8192_diagnosis.py](../../../experiments/qwen/prefill_8192_diagnosis.py)。`/opt/qwen4/run_qwen4.sh` 与仓库核心层均未改动。

## 一、核心结论（一句话）

`p0_serving` 中 `chunked_prefill_size=8192` 相比 `4096` 出现的 `+514.9 ms` 端到端倒挂（相对 `host_backpressure.py` 无溢出基线的 **`+532.8 ms`** 残差），**并非**主机调度、同步等待、CUDA Graph、`Exact-V FP16 PV`、`memcpy`、或降频导致，而是 **Windows WDDM/WSL2 下的隐式显存溢出（Silent VRAM Spill / Residency Eviction）**：

- 当 `max_total_tokens=524288`（`available_gpu_mem=2.36 GB`）时，`8192` 分块将 PyTorch 峰值保留显存推高至 **`30,300 MiB`**（较 `4096` 的 `29,284 MiB` 多 `+1,016 MiB`），运行期 Triton kernel 加载告警 `free device mem` 跌至 **`0.06 GiB`**（历史 `p0_serving` 日志跌至 `0.00 GiB`），且 `num_alloc_retries=0`、`num_ooms=0`（WDDM 未抛出 OOM，而是静默将缓冲驱逐至系统内存经 PCIe 5.0 ×16 换页）。
- **2×2 因果干预验证**：仅将 `--max-total-tokens` 从 `524288` 降至 `131072`（释放 `2.28 GiB` KV 池，`available_gpu_mem: 2.36 → 4.64 GB`），保持 `chunked_prefill_size=8192`、模型、内核与 DFLASH 配置完全不变，`4×10K` 冷启动突发墙钟时间立即从 **`3,140.5 ms` 降至 `2,220.1 ms`（`-920.4 ms`）**，**重新快于 `4096`（`2,327.7 ms`）**，`MOE_GROUP_GEMM` 加速 **`8.14×`**（`GEMM_odd` 加速 **`13.15×`**），`QSA_Q_PREP` 加速 **`36.0×`**。
- **意外发现**：即使在 `4096 @ 524288`（`peak_reserved = 29,284 MiB`）下，也已发生**轻微部分溢出**（相对 `4096 @ 131072`，`GEMM_odd` 增加 `+114.7 ms`、`QSA_Q_PREP` 增加 `+11.4 ms`、突发墙钟增加 `+98.4 ms`）。

---

## 二、干净时钟验证（HARD GATE：0 跨时钟域违例）

此前 PyTorch Profiler 采集的 `p0-trace8192.gz` 在 `96,019` 个 kernel 中出现 `15,181` 处 `host_after_kernel_end` 跨时钟域违例，不可用于算子归因。本次改用 `nsys launch / start / stop`（`--trace=cuda,nvtx,osrt --cuda-graph-trace=node --cuda-memory-usage=true --sample=none --cpuctxsw=none`），仅包裹 `4×10K` 稳态冷突发窗口，并通过外部 `sitecustomize` 对 `Scheduler.run_batch` 注入零同步 NVTX 标签与 PyTorch 分配器计数器采样。

全部 4 组实验（2×2 因子设计）均通过最严格单调性校验：

| 实验组 | `CUPTI` 总 kernel | `RUNTIME` 关联匹配 | `k.end < r.start` / `host > k.end` 违例 | `k.start < r.start`（更严） | `min(k.start - r.start)` | 判定 |
|---|---:|---:|---:|---:|---:|---|
| `4096_mt131072` | 101,985 | 101,985 | **0** | **0** | `+6,391 ns` | PASS |
| `8192_mt131072` | 86,468 | 86,468 | **0** | **0** | `+12,704 ns` | PASS |
| `4096_mt524288` | 93,783 | 93,783 | **0** | **0** | `+13,903 ns` | PASS |
| `8192_mt524288` | 98,791 | 98,791 | **0** | **0** | `+12,862 ns` | PASS |

注：无插桩对照与 `nsys` 采集开销极低（如 `4096_mt524288` 无插桩 `2,421.6 / 2,434.2 ms` vs `nsys_r0` `2,426.1 ms`，差异 `<0.4%`）。

---

## 三、Prefill 步级与算子类分解（`4096` vs `8192`，`max_total_tokens=524288`）

在同一 `4×10K` 冷突发（总计 `40,960` 新 prefill tokens）下：

- `4096_mt524288`（10 步）：prefill NVTX 墙钟合计 **`1,734.56 ms`**，GPU kernel 合计 **`1,629.38 ms`**，inter-kernel gap **`122.56 ms`**，`memcpy/memset` 合计 **`2.98 ms`**。
- `8192_mt524288`（7 步）：prefill NVTX 墙钟合计 **`2,353.82 ms`**（**`+619.26 ms`**），GPU kernel 合计 **`2,297.82 ms`**（**`+668.44 ms`**），inter-kernel gap **`94.93 ms`**（**`-27.63 ms`**，步数减少反而变小），`memcpy/memset` 合计 **`3.19 ms`**。
- Decode 步中位数几乎完全一致：`4096` 为 `0.285 ms` kernel union（墙钟 `4.04 ms`），`8192` 为 `0.283 ms`（墙钟 `3.92 ms`）。

### 3.1 按算子类汇总（总计 40,960 tokens，实测）

| 算子类 | `4096_mt524288` (ms) | `8192_mt524288` (ms) | 差值 `Δ` (ms) | `8192 / 4096` | 占 `+668.4 ms` 比重 |
|---|---:|---:|---:|---:|---:|
| **`GEMM_Linear`（含 MoE GroupGEMM）** | **1,016.97** | **1,604.79** | **+587.82** | **1.578×** | **87.9%** |
| `QSA_Indexer_Cache`（含 `q_prep` / `union_attn_exact`） | 98.29 | 127.81 | +29.53 | 1.300× | 4.4% |
| `Grouped_MoE`（路由/激活/RMSNorm 辅助核） | 137.59 | 158.34 | +20.75 | 1.151× | 3.1% |
| `Elementwise_Norm_RoPE` | 132.40 | 147.41 | +15.01 | 1.113× | 2.2% |
| `Other_Kernel` | 146.53 | 156.41 | +9.88 | 1.067× | 1.5% |
| `GQA_Attention` | 18.50 | 21.48 | +2.98 | 1.161× | 0.4% |
| `GDN_LinearAttn` | 79.02 | 81.51 | +2.49 | 1.032× | 0.4% |
| `KV_Quant_CacheWrite` | 0.08 | 0.07 | -0.01 | 0.819× | 0.0% |

### 3.2 关键证据：同形状、同 Launch 配置的单步对比（`seq=1, tok=4096, kv=10240`）

`8192` 突发中恰好出现一个与 `4096` 完全同形状的 `(seq=1, tok=4096, kv=10240)` 尾块，且 **`cutlass::GemmUniversal<GroupProblemShape...>`**（`grid=(1,170), blk=384, reg=168, dsm=89088, lmem_per_thread=0`）与 **`qsa_index_q_prep_kernel`**（`grid=(4096,1), blk=128, reg=38`）的 launch 配置完全一致：

| 单步指标 (`seq=1, tok=4096, kv=10240`) | `8192_mt131072`（无溢出） | `4096_mt524288`（轻度溢出） | `8192_mt524288`（重度溢出） |
|---|---:|---:|---:|
| `MOE_GROUP_GEMM` 合计（80 次 = 40 层 × 2） | **15.38 ms** | 26.94 ms（`1.75×`） | **89.08 ms（`5.79×`）** |
| └─ `GEMM_even`（40 次，`w1` gate+up） | 9.11 ms | 9.07 ms（`1.00×`） | 9.09 ms（`1.00×`） |
| └─ `GEMM_odd`（40 次，`w2` down-proj） | **6.27 ms** | **17.87 ms（`2.85×`）** | **80.00 ms（`12.76×`）** |
| **`QSA_Q_PREP`（10 次）** | **0.11 ms** | **1.24 ms（`11.3×`）** | **5.73 ms（`52.1×`）** |
| `BF16_GEMM`（稠密线性层） | 73.34 ms | 73.72 ms（`1.01×`） | 73.29 ms（`1.00×`） |
| `QSA_EXACT_V`（`union_attn_exact`） | 10.84 ms | 10.97 ms（`1.01×`） | 10.80 ms（`1.00×`） |
| 单步 NVTX 墙钟 | **162.37 ms** | 176.63 ms（`+14.26`） | **241.36 ms（`+78.99`）** |

在 `8192_mt524288` 服务上，**全部 40 层的 `GEMM_odd` 均等比例慢化**（`tok=2048/4096/8192` 的超额耗时分别为 `+31.1 / +73.7 / +123.5 ms`，即稳定在 **`15.1–18.0 µs/tok`**），说明被换出的不是固定大小的权重矩阵，而是随分块 token 数 `p` 线性缩放、跨 40 层复用的 **`w2` 展开输出激活缓冲**；`GEMM_even` 则仅在 `tok=8192`（`+33.4 ms/step`）触及换页区。`QSA_Q_PREP` 在 `2048/4096/8192` 上均呈现近似常量的 **`+0.56–0.60 ms/call`** 额外时延，指向其访问的固定状态缓冲驻留退化。

---

## 四、2×2 因果干预矩阵与硬件遥测

| 实验组 | `nsys_r0` 突发墙钟 (ms) | 无插桩对照 r0/r1 (ms) | Prefill 合计 (ms) | `moe_even` / `moe_odd` / `q_prep` (ms) | `peak_alloc` / `peak_res` (MiB) | `nvidia-smi` 峰值 / 最小空闲 (MiB) | Active SM p50 (MHz) | Active 峰值功耗 (W) | 分配重试 / OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4096_mt131072` | 2,327.7 | 2,289.2 / 2,302.9 | 1,617.9 | 93.5 / 64.1 / 1.07 | 26,634 / 26,950 | 28,267 / 3,921 | 2,812 | **531.9** | 0 / 0 |
| `8192_mt131072` | **2,220.1** | 2,641.3 / 2,254.8 | **1,541.1** | **65.6 / 53.4 / 0.88** | 27,491 / 27,966 | 29,283 / 2,905 | 2,805 | **533.5** | 0 / 0 |
| `4096_mt524288` | 2,426.1 | 2,421.6 / 2,434.2 | 1,734.6 | 90.7 / **178.8** / **12.47** | 28,933 / 29,284 | 30,409 / 1,779 | 2,820 | 521.0 | 0 / 0 |
| `8192_mt524288` | **3,140.5** | 3,270.3 / 2,986.3 | **2,353.8** | **202.2 / 685.1 / 41.48** | 29,789 / **30,300** | 31,041 / **1,147** | **2,835** | **450.1** | 0 / 0 |

关键物理佐证：
1. **无降频/无热节流**：`8192_mt524288` 活跃 SM 时钟 `2,835 MHz`（最高），温度 `58.1 °C`（低于无溢出的 `61.7 °C`）。
2. **SM 功耗骤降 `-83.4 W`**（`533.5 → 450.1 W`）：GPU 核心在等待低速 PCIe 5.0 ×16 换页数据，而非算力打满。
3. **工作集随 `chunked_prefill_size` 严格线性翻倍**：`ws_delta = peak_alloc - base_alloc` 在 `4096` 为 **`872.4 MiB`**（`0.213 MiB/tok`），在 `8192` 为 **`1,729.3 MiB`**（`0.211 MiB/tok`），与 `max_total_tokens` 无关。
4. **Windows WDDM 宿主计数器**（RTX 5090 D `luid_0x00000000_0x0000F99A_phys_0`）：
   - `4096_mt524288`：Dedicated 峰值 `30,474.7 MiB`，Shared 峰值 `30,683.8 MiB`，Total Committed `61,159.3 MiB`。
   - `8192_mt524288`：Dedicated 峰值 `31,107.5 MiB`，Shared 峰值 `31,067.8 MiB`（**`+384.0 MiB`**），Total Committed `62,176.1 MiB`。
   - （注：WDDM `Shared Usage` 包含约 10 GB HiCache 钉住主机内存及 PLE offload embedding，且在 `8192_mt524288` warmup 期间 `16:17:14 → 16:17:15` 伴随 `free device mem: 0.06 GiB` 告警瞬跳 `+604 MiB`。）
5. **账目闭合**：`8192_mt524288 - 8192_mt131072` 的 GPU kernel 增量 `+808.2 ms` 中，`moe_odd`（`+631.7 ms`, `78.2%`）+ `moe_even`（`+136.6 ms`, `16.9%`）+ `qsa_q_prep`（`+40.6 ms`, `5.0%`）= **`+808.9 ms`（`100.1%`）**；`bf16_gemm`（`+0.5 ms`）与 `qsa_exact_v`（`+0.8 ms`）完全不变。

---

## 五、外部标杆仿真器结构不变量映射

按 [CONTRIBUTING.md](../../zh/CONTRIBUTING.md#优先参考业界标杆仿真器实现) 与 [SIMULATOR_SURVEY.md](SIMULATOR_SURVEY.md)：

| 机制维度 | 上游标杆实现 | 抽离的轻量结构不变量 |
|---|---|---|
| **显存容量悬崖与非线性传输退化** | **SimGrid** `src/kernel/lmm/maxmin.cpp`（`NONLINEAR` 动态并发/容量折损回调） | 当峰值保留显存 `R_peak > V_cap` 时，按溢出比例 `f_spill = clip((R_peak - V_cap)/W_chunk, 0, 1)` 将对应层激活缓冲流量折算为 PCIe 带宽传输成本，保持 `Fraction` 精确有理数求解 |
| **主机提交与异步背压** | **gem5** `AQLRingBuffer` / `BLOCKED_BBIT`（复用既有 `host_backpressure.py`） | 保持不变：在无溢出区（`mt131072`），既有 `host_backpressure.py` 模型已正确预测 `8192 < 4096`（实测 `2,220.1 < 2,327.7 ms`，预测 `2,366.0 < 2,381.5 ms`） |
| **工作集驱逐直觉** | **GPGPU-Sim** `gpu-cache.cc` 容量工作集淘汰 | `W_chunk` 随 `chunked_prefill_size` 线性增长，跨过有效驻留上限 `V_cap` 后触发对复用最密集的 `w2` 输出缓冲逐层换页 |

---

## 六、零拟合结构消融结果（`prefill_8192_diagnosis.py`，预测）

在不修改 `host_backpressure.py` 的前提下，直接从 `experiments/qwen/data/v3_burst.json` 读取架构与链路常数（**零新增拟合参数**）：

- `B_moe_w2_out(p) = L_moe * top_k * H * 2 * p = 40 * 8 * 2048 * 2 * p = 1,310,720 * p` 字节
- `B_pcie = 50 B/ns`（来自 `v3_burst.json` 的 `resources.pcie_d2h.capacity`）
- `T_spill(p) = f_spill * B_moe_w2_out(p) / B_pcie`
- 主零拟合有效显存上限：`V_cap = 0.90 * 32,607 MiB = 29,346.3 MiB`（为 WDDM/CUDA 上下文预留 10%）

对比基线 `p0_serving` 实测中位数（`4096 = 2,383.88 ms`，`8192 = 2,898.79 ms`，无溢出残差 **`+532.79 ms`**）：

| 方案（标签） | 口径 / `V_cap` (MiB) | `524K`: `4K` / `8K` (ms) | `8192` 残差解释率 | `524K` 排序 `4K<8K` | `131K`: `4K` / `8K` (ms) | `131K` 排序 `8K<4K` |
|---|---|---:|---:|---|---:|---|
| 实测 `p0_serving` | — | 2,383.9 / 2,898.8 | — | True | — | — |
| 实测 `nsys_r0` (2×2) | — | 2,426.1 / 3,140.5 | — | True | 2,327.7 / 2,220.1 | True |
| `baseline_no_spill`（预测） | 无上限 | 2,381.5 / 2,366.0 | 0.0% | **False** | 2,381.5 / 2,366.0 | True |
| **`zero_fit_res_0p90_vram_total`（主预测）** | **`peak_reserved`, `29,346.3`** | **2,381.5 / 2,958.2** | **111.1%** | **True** | **2,381.5 / 2,366.0** | **True** |
| `sens_res_0p89_vram_total`（敏感性） | `peak_reserved`, `29,020.2` | 2,706.1 / 3,160.6 | 149.1% | True | 2,381.5 / 2,366.0 | True |
| `sens_res_0p92_vram_total`（敏感性） | `peak_reserved`, `29,998.4` | 2,381.5 / 2,553.2 | 35.1% | True | 2,381.5 / 2,366.0 | True |
| `sens_nv_0p92_vram_total`（敏感性） | `vram_used_max`, `29,998.4` | 2,886.8 / 3,013.3 | 121.5% | True | 2,381.5 / 2,366.0 | True |
| `sens_nv_minus_2304mib`（敏感性） | `vram_used_max`, `30,303.0` | 2,511.9 / 2,824.2 | 86.0% | True | 2,381.5 / 2,366.0 | True |

**诚实边界说明**：
1. 主方案 `0.90 * V_total` **零劣化保留 `4096`（`2,381.5` vs 基线 `2,381.5` / 实测 `2,383.9 ms`）**，解释 **`111.1%`**（`>80%`）的 `+532.8 ms` 残差，同时在 `524K`（`4K < 8K`）与 `131K`（`8K < 4K`）两侧同时命中排序反转。
2. 简化项：硬阈值 `29,346.3 MiB` 高于 `4096_mt524288` 实测 `peak_reserved = 29,284 MiB` 仅 `62 MiB`，因此预测 `4096_mt524288` 为零溢出；但 2×2 实测显示 `4096_mt524288` 实际上已发生轻微部分溢出（`+98.4 ms` 墙钟 / `+114.7 ms` `moe_odd`）。真实 WDDM 驱逐是受碎片化影响的**软悬崖**，而非锐利阶跃。
3. 未分解项：未单独拆分 `QSA_Q_PREP` 的常量每调用慢化（`+0.56 ms/call`）与 `GEMM_even` 在 `tok=8192` 的局部溢出（`+33.4 ms/step`）。

---

## 七、对 Gate 3.3a（`service-mixed-cold` 预测模型）的建议

1. **必须先区分“物理无溢出区”与“WDDM 溢出区”**：
   - 在 Windows WDDM/WSL2 RTX 5090 D 上，`chunked_prefill_size=8192` 与 `max_total_tokens=524288` 组合默认处于 **WDDM 隐式换页区**，而非纯算力/调度区。
   - **建议**在运行 `service-mixed-cold` 留出验证前，明确锁定内存条件：若目标是评估推理引擎本身（而非 WDDM 驱动换页），应在测试配置中预留 ≥3.5 GiB 显存余量（如 `--max-total-tokens 131072` 或 `--mem-fraction-static 0.85`）；若必须保留 `524288` 上下文配置，则 **Gate 3.3a 预测模型必须将显存容量溢出项作为一等机制纳入**（否则在长上下文 / 大 batch 下会出现非单调反转）。
2. **显存预算前置校验（Zero-Run Guardrail）**：在 `InfraRig` 运行期/预测前加入轻量显存账本（静态权重 + KV 池 + Mamba 池 + `W_chunk(chunked_prefill_size)` + 平台驱动预留），一旦接近 `0.90 * V_total`（WDDM）即显式发出溢出告警或自动切换至 `NONLINEAR` 溢出传输分支。
3. **待验证项**：原生 Linux（非 WDDM，真实 CUDA OOM 语义）下 `8192 @ 524288` 的行为、不同 `max_total_tokens` 扫描点（如 `262144` / `393216`）的软悬崖斜率、`128K` 长提示在溢出区的定量误差，尚未实测验证。

---

## 八、重跑与归档入口

```powershell
# 离线复现（100% 离线，读取仓库切片 p0_8192_clean_trace.json）
python -m experiments.qwen.prefill_8192_diagnosis
```

远端 `campus-target` 清理确认：已移除大体积 `.nsys-rep` / `.sqlite` 原始追踪（仅保留 `32 MB` 紧凑日志与 JSON），无残留 SGLang/`nsys` 进程，`nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader` 实测返回 `0 MiB, 0 %`。
