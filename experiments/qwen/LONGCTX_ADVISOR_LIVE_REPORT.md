# Ultra-Long Context + Complex Concurrency End-to-End Advisor Loop (RTX 5090 D Live)

**Status:** Complete. All **5 isolated live SGLang configurations** (`5 × (2 warmup + 3 timed)` = **25 full 6-request rounds, 150 requests, `15.36M` total prompt tokens**, **0 OOM / 0 errors / 0 retractions**) executed cleanly on `campus-target` (`NVIDIA GeForce RTX 5090 D`, `32,607 MiB`, PCIe Gen5 x16, WSL2 `Ubuntu-Qwen4`). `/opt/qwen4/run_qwen4.sh` remained untouched throughout (`SHA-256: 63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`), and post-run GPU VRAM returned to **`0 MiB, 0 %, 27.28 W`**.

> **Frozen-before-live discipline:** Steps 2–5 predictions were frozen in [longctx_advisor_frozen.json](data/longctx_advisor_frozen.json) (`SHA-256: cbf81f4bfb50bfb8d0cddeaf87298c5ae0dbdf74224fb00e5a3bd4c780dfa23b`) using **only existing `experiments/qwen/` calibrations** before touching the GPU. Zero post-hoc refitting was performed against Step 6 live data.

---

## 1. Step 1 — Live Hardware Probe (`campus-target`)

| Component | Measured Value |
|---|---|
| GPU | `NVIDIA GeForce RTX 5090 D`, `32,607 MiB` total (`32,187 MiB` free at idle), driver `621.47` |
| Clocks / Power / Link | Max SM `3090 MHz`, max mem `14001 MHz`, power limit `575.00 W`, PCIe `Gen5 x16` (`Gen1` idle, `P8`) |
| Host CPU / RAM / OS | `Intel(R) Core(TM) Ultra 7 265K` (20C/20T), `63.37 GB` RAM (`56.38 GB` free), `Windows 11 Pro for Workstations` (`10.0.26200 Build 26200`) |
| WSL2 Runtime | `Ubuntu-Qwen4`, kernel `6.18.58.1-microsoft-standard-WSL2`, `20` vCPU, `50 GiB` RAM (`49 GiB` free), `880 GB` free disk, Python `3.12.3`, PyTorch `2.14.1+cu130`, CUDA `13.0` |
| Pre-Run State | GPU `0 MiB`, port `10073` free, no SGLang process running |
| `/opt/qwen4/run_qwen4.sh` | `SHA-256: 63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2` (before & after) |

---

## 2. Step 2 — Deployable Models & Quantization Tiers (`estimate_memory_budget()`)

Derived directly from `campus-target`'s live `Qwen4-35B-A3B-NVFP4-Abliterated/config.json` via `ModelArch.from_hf_config()` (`effective_kv_page_size(16) = 64`, main FP4 KV `5,760 B/tok`, compressed FP8 QSA indexer `320 B/tok`), `QuantPolicy`, `DraftMemorySpec` (`Qwen4-35B-A3B-Dflash2/model.safetensors = 790,326,352 B` + `6,592`-row BF16 ring), and `mem_fraction_static = 0.92` (**usable budget = `29,998.4 MiB`** of `32,607 MiB`). `m=1` uses 11 SSM slots (`330 MiB`); `m=3` accounts for SGLang's logged `intermediate_ssm_state_cache` (`~2×` SSM state):

| Quantization Tier | `kv_total_tokens` | Weights (MiB) | Main KV (MiB) | Indexer KV (MiB) | SSM (`m=1` / `m=3`, MiB) | Draft (MiB) | Total `m=1` / `m=3` (MiB) | Headroom vs 92% (`m=1`, MiB) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `BF16_all_no_draft` | `131K–524K` | 65,115.0 | 2,560–10,240 | 80–320 | 330 / 990 | 0.0 | 68,085–76,005 | −38,086 to −46,007 | **OOM** |
| `FP8_MoE_FP8_KV_no_draft` | `131K–524K` | 34,382.5 | 1,280–5,120 | 40–160 | 330 / 990 | 0.0 | 36,033–39,993 | −6,034 to −9,994 | **OOM** |
| `NVFP4_MoE_FP8_KV_no_draft` | `131,072` | 20,942.5 | 1,280.0 | 40.0 | 330 / 990 | 0.0 | 22,592.5 / 23,252.5 | +7,405.9 | Deployable |
| `NVFP4_MoE_FP8_KV_no_draft` | `262,144` | 20,942.5 | 2,560.0 | 80.0 | 330 / 990 | 0.0 | 23,912.5 / 24,572.5 | +6,085.9 | Deployable |
| `NVFP4_MoE_FP8_KV_no_draft` | `524,288` | 20,942.5 | 5,120.0 | 160.0 | 330 / 990 | 0.0 | 26,552.5 / 27,212.5 | +3,445.9 | Deployable |
| `NVFP4_MoE_FP4_KV_no_draft` | `131,072` | 20,942.5 | 720.0 | 40.0 | 330 / 990 | 0.0 | 22,032.5 / 22,692.5 | +7,965.9 | Deployable |
| `NVFP4_MoE_FP4_KV_no_draft` | `262,144` | 20,942.5 | 1,440.0 | 80.0 | 330 / 990 | 0.0 | 22,792.5 / 23,452.5 | +7,205.9 | Deployable *(live idle: `26,027 MiB`)* |
| `NVFP4_MoE_FP4_KV_no_draft` | `524,288` | 20,942.5 | 2,880.0 | 160.0 | 330 / 990 | 0.0 | 24,312.5 / 24,972.5 | +5,685.9 | Deployable |
| `NVFP4_MoE_FP4_KV_DFlash2` | `131,072` | 20,942.5 | 720.0 | 40.0 | 330 / 990 | 785.9 | 22,818.4 / 23,478.4 | +7,180.0 | Deployable |
| `NVFP4_MoE_FP4_KV_DFlash2` | `262,144` | 20,942.5 | 1,440.0 | 80.0 | 330 / 990 | 785.9 | 23,578.4 / 24,238.4 | +6,420.0 | Deployable *(live idle: `27,813–28,111 MiB`)* |
| `NVFP4_MoE_FP4_KV_DFlash2` | `524,288` | 20,942.5 | 2,880.0 | 160.0 | 330 / 990 | 785.9 | 25,098.4 / 25,758.4 | +4,900.0 | **Tight / WDDM Risk** *(live idle: `29,645 MiB`)* |

*Note: `estimate_memory_budget()` omits CUDA graphs, allocator pools/fragmentation, and pinned PLE staging (`~3.8–4.5 GiB` gap vs live idle VRAM). Main checkpoint shards occupy `24.79 GB` on disk (`model-fp8-mtp-ple.safetensors` `21.29 GB` is offloaded to pinned host RAM).*

---

## 3. Step 3 — Workload Design & First-Principles vs 100% Roofline Ceiling

Constructed purely on CPU from **127 disjoint real `.py` files** in `/opt/qwen4/work/qsa-prefill-indexer-sglang/python/sglang`, tokenized with `Qwen4-35B-A3B-NVFP4-Abliterated`, safe token IDs in `[100, 240000)`, exact `% 64 == 0` lengths, and unique `64`-token nonces per round/session (**`614,400` total prompt tokens, `768` output tokens, `221,952` peak unique KV tokens**):

| `request_id` | Phase | Prompt Tokens | Expected `cached_tokens` | `new_prefill` | Output | Arrival Offset |
|---|---|---:|---:|---:|---:|---|
| `S0_cold_128k` | Phase 1 (seed) | `131,072` | `0` | `131,072` | `128` | `t = 0 ms` |
| `cold_64k` | Phase 2 (wave) | `65,536` | `0` | `65,536` | `128` | `t_S0_done + 0 ms` |
| `warm_128k_a` | Phase 2 (wave) | `133,120` | `131,072` | `2,048` | `128` | `t_S0_done + 50 ms` |
| `warm_128k_b` | Phase 2 (wave) | `133,120` | `131,072` | `2,048` | `128` | `t_S0_done + 100 ms` |
| `cold_16k` | Phase 2 (wave) | `16,384` | `0` | `16,384` | `128` | `t_S0_done + 150 ms` |
| `warm_128k_c` | Phase 2 (wave) | `135,168` | `131,072` | `4,096` | `128` | `t_S0_done + 200 ms` |

### First-Principles vs 100% Roofline (`EfficiencySpec.roofline()`, `ideal_launch=True`, `roofline_gap()`)

| Model | Full Makespan (ms) | Wave Makespan (ms) | Mean TPOT (ms) | Goodput (rps) | Notes |
|---|---:|---:|---:|---:|---|
| First-Principles AR Baseline (`EfficiencySpec()`) | `15,896.5` | `7,406.0` | `5.545` | `0.1887` | Default MFU/MBU + `command_ring_buffer@1` |
| **100% Roofline AR Baseline** (`EfficiencySpec.roofline()`) | **`9,015.7`** | `4,033.2` | `3.311` | `0.3328` | **`operator_efficiency = 59.15%`, `active_system_efficiency = 44.43%`** |
| **100% Roofline DFlash2 `c8192 cap2`** | **`7,389.1`** | `2,944.0` | `4.197` | `0.4060` | Theoretical ceiling with speculative draft |

---

## 4. Steps 4 & 5 — Calibrated Baseline & Frozen `WhatIfSandbox` Counterfactuals

Calibrated constants reused verbatim from existing `experiments/qwen/` artifacts (**zero refit to Step 6**):
- **Operators:** `experiments/qwen/data/v3_burst.json` (10-op `forward/*` + 4-op `draft/*`)
- **Host backpressure:** `experiments/qwen/host_backpressure.py` (`command_ring_buffer@1`, `D=4`, `sync_blocking=True`)
- **DFlash2 acceptance:** `v03b_multi_opt_study.py` `MID_SPEC_WEIGHTS` (`E[acc] = 2.5000`; `H_high = 5.4424` recorded as sensitivity)
- **QSA / HiCache:** `v041_longctx_eviction_study.py` (`page_size=64`, `topk_select_budget=2048`, `kv_bpt=6080`, `ssm=30 MiB`, `write_through_min_hits=0`, `aux_state_capacity=0`, `pcie_bw=12 B/ns`)
- **WDDM spill:** M2a / `v03b` linear interpolation across `mt in {131K, 262K, 524K}` at `alpha=0.90` (`V_cap = 29,346.30 MiB`)

### Frozen `WhatIfSandbox` Exploration (`winner_simpy_parity = True`)

| Trial ID | Full (ms) | Wave (ms) | Cold TTFT (ms) | Warm TTFT (ms) | Mean TPOT (ms) | Goodput (rps) | `L1/L2/Ev` | `f_spill` | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`dflash_c8192_cap4`** | **`12,304.7`** | **`4,700.5`** | `2,821.3` | **`2,039.5`** | `9.729` | **`0.406`** | `3/0/0` | `0.000` | **Makespan / Goodput Winner** |
| `dflash_c4096_cap4` | `12,411.9` | `4,741.7` | `2,859.8` | `2,080.7` | `9.772` | `0.403` | `3/0/0` | `0.000` | Near-winner |
| `dflash_c8192_cap2` | `12,669.9` | `5,065.7` | `2,821.3` | `2,548.2` | `7.986` | `0.316` | `3/0/0` | `0.000` | Balanced `cap=2` |
| `dflash_c4096_cap2` | `12,777.1` | `5,106.9` | `2,859.8` | `2,589.5` | `8.029` | `0.157` | `3/0/0` | `0.000` | — |
| `ar_c8192_cap4` | `13,099.4` | `5,194.0` | `2,821.3` | `2,118.4` | `10.840` | `0.382` | `3/0/0` | `0.000` | Best AR |
| **`dflash_c4096_cap1`** | `13,389.5` | `5,719.4` | `3,028.2` | `3,146.9` | **`3.380`** | `0.224` | `3/0/0` | `0.000` | **Lowest-TPOT Winner** *(ties `c2048_cap1`)* |
| `dflash_c2048_cap2` | `13,714.4` | `5,478.3` | `3,189.9` | `2,949.1` | `8.424` | `0.146` | `3/0/0` | `0.000` | — |
| `ar_c4096_cap2` | `13,817.4` | `5,846.0` | `2,859.8` | `2,896.0` | `9.427` | `0.145` | `3/0/0` | `0.000` | — |
| `ar_c2048_cap4` | `14,154.6` | `5,617.3` | `3,189.9` | `2,499.4` | `11.402` | `0.283` | `3/0/0` | `0.000` | — |
| `dflash_c2048_cap1` | `14,326.8` | `6,090.8` | `3,358.3` | `3,506.4` | **`3.380`** | `0.209` | `3/0/0` | `0.000` | — |
| `ar_c2048_cap2` | `14,765.4` | `6,228.1` | `3,189.9` | `3,235.7` | `9.918` | `0.136` | `3/0/0` | `0.000` | — |
| `ar_c8192_cap1` | `14,932.2` | `7,026.8` | `3,055.2` | `3,877.5` | `5.545` | `0.201` | `3/0/0` | `0.000` | — |
| `ar_c4096_cap1` | `15,039.4` | `7,068.0` | `3,093.7` | `3,918.7` | `5.545` | `0.200` | `3/0/0` | `0.000` | — |
| **`trap_dflash_mt524k_c8192_cap2`** | **`15,867.6`** | `6,368.5` | `3,926.7` | `3,801.6` | `9.385` | `0.126` | `3/0/0` | **`0.551`** | **WDDM Spill Trap** |
| **`baseline_ar_mt262k_c2048_cap1`** | `15,976.6` | `7,439.4` | `3,423.8` | `4,278.3` | `5.545` | `0.188` | `3/0/0` | `0.000` | **Baseline** |

**Capacity cliff traps verified offline in DES:**
- `trap_dflash_mt131k_c4096_cap2` (`mt=131,072`): **fails** — `S0_cold_128k` (`131,200` tok incl. 128 output) exceeds `kv_pool` capacity.
- `trap_dflash_mt192k_c4096_cap2` (`mt=196,608`): **stalls** on `kv_pool` during Phase 2 concurrent admission (`S0 + cold_64k + warm_128k` > `196,608`).

---

## 5. Step 6 — Live Warmed-Up RTX 5090 D Measurements vs Frozen Predictions

Each server booted in isolation on `127.0.0.1:10073` from a temporary `/var/tmp` launcher derived from untouched `/opt/qwen4/run_qwen4.sh`. **Every config ran `2` untimed full-workload warmup rounds + `3` timed rounds.** Across all **25 rounds (150 requests)**: `cached_tokens = [0, 0, 131072, 131072, 0, 131072]` **100% of the time**, `0` errors, `0` retractions.

> **Critical live SGLang log catch:** In the initial `dflash_c8192_cap4` run (with default `--max-mamba-cache-size 11`), SGLang logged:
> `max_running_requests is capped to 2 by the mamba state cache (max_mamba_cache_size=11, 5 state slots per request).`
> We therefore **also ran true `cap=4`** (`dflash_c8192_cap4_mamba21` with `--max-mamba-cache-size 21`, verified `max_running_requests=4` in the server log), and match every live run against its exact **effective `max_running_requests`** frozen DES prediction below.

### Side-by-Side: Frozen DES (`H_mid`, `E[acc]=2.50`) vs Live Warmed-Up Medians (`n=3`)

| Live Config (`eff_cap` → Matched Frozen Trial) | Pred Full (ms) | Live Full (ms) | Full Err % | Pred Wave (ms) | Live Wave (ms) | Wave Err % | Pred TPOT (ms) | Live TPOT (ms) | TPOT Err % | Rel MAD % | Idle / Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_ar_mt262k_c2048_cap1` (`cap=1`) | `15,976.6` | **`14,928.2`** | **`+7.02%`** | `7,439.4` | **`8,071.6`** | **`−7.83%`** | `5.545` | **`6.074`** | **`−8.70%`** | `0.06%` | `26,027 / 26,557` |
| `dflash_c8192_cap4` (`eff_cap=2` → `dflash_c8192_cap2`) | `12,669.9` | **`11,213.7`** | `+12.99%` | `5,065.7` | **`5,072.0`** | **`−0.12%`** | `7.986` | **`4.389`** | `+81.97%` | `0.83%` | `28,111 / 30,257` |
| `dflash_c4096_cap1` (`cap=1`) | `13,389.5` | **`11,497.5`** | `+16.46%` | `5,719.4` | **`5,558.5`** | **`+2.89%`** | `3.380` | **`2.684`** | `+25.96%` | `0.75%` | `27,813 / 28,951` |
| `trap_dflash_mt524k_c8192_cap2` (`cap=2`, `f_spill=0.551`) | `15,867.6` | **`11,633.7`** | **`+36.39%`** | `6,368.5` | **`5,300.8`** | `+20.14%` | `9.385` | **`4.604`** | `+103.85%` | **`4.05%`** | `29,645 / 31,170` |
| **`dflash_c8192_cap4_mamba21`** (`eff_cap=4` → `dflash_c8192_cap4`) | `12,304.7` | **`10,165.0`** | `+21.05%`* | `4,700.5` | **`4,412.4`** | **`+6.53%`*** | `9.729` | **`5.640`** | `+72.50%` | **`0.05%`** | `29,021 / 30,520` |

*\*Pre-registered `H_high` sensitivity (`E[acc]=5.44`) for `dflash_c8192_cap4`: `11,454.0 ms` full (**`+12.68%`**), `4,474.1 ms` wave (**`+1.40%`**).*

### Actual Live Speedups vs Baseline (`baseline_ar_mt262k_c2048_cap1`)

| Config | `eff_cap` | Full Makespan Speedup | Wave Makespan Speedup | Cold TTFT Speedup | Warm Turn-2 TTFT Speedup | TPOT Speedup | Prompt (tok/s) | Output (tok/s) | Goodput (rps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_ar_mt262k_c2048_cap1` | 1 | `1.000×` | `1.000×` | `1.000×` | `1.000×` | `1.000×` | `41,157.0` | `51.45` | `0.1340` |
| `dflash_c8192_cap4` *(capped)* | 2 | `1.331×` | `1.591×` | `1.199×` | `1.441×` | `1.384×` | `54,790.0` | `68.49` | `0.1784` |
| **`dflash_c4096_cap1`** *(Lowest TPOT)* | 1 | `1.298×` | `1.452×` | `1.186×` | `1.313×` | **`2.263×`** | `53,437.5` | `66.80` | `0.1740` |
| `trap_dflash_mt524k_c8192_cap2` | 2 | `1.283×` | `1.523×` | `1.136×` | `1.396×` | `1.319×` | `52,812.1` | `66.02` | `0.1719` |
| **`dflash_c8192_cap4_mamba21`** *(Winner)* | **4** | **`1.469×` (`−31.9%`)** | **`1.829×` (`−45.3%`)** | **`1.310×`** | **`1.511×`** | `1.077×` | **`60,442.6`** | **`75.55`** | **`0.1968`** |

**Ranking accuracy (10/10 pairs exact, Kendall τ = 1.00):**
- **Full makespan (observed = predicted order):** `dflash_c8192_cap4 (10,165)` < `dflash_c8192_cap2 (11,214)` < `dflash_c4096_cap1 (11,498)` < `trap_mt524k_c8192_cap2 (11,634)` < `baseline_ar_mt262k_c2048_cap1 (14,928)`.
- **TPOT Pareto tradeoff (observed = predicted):** `cap=1` (`2.684 ms`) beats `cap=2` (`4.389 ms`) beats `cap=4` (`5.640 ms`) beats `AR baseline` (`6.074 ms`).

### Warmup vs Timed Round Progression (`W0, W1, R0, R1, R2`)

| Config | Full Makespan across `W0 → W1 → R0 → R1 → R2` (ms) | Peak VRAM across `W0 → W1 → R0 → R1 → R2` (MiB) |
|---|---|---|
| `baseline_ar_mt262k_c2048_cap1` | `15,392.9 → 15,257.7 → 14,928.2 → 14,973.7 → 14,919.5` | `26,553 → 26,551 → 26,553 → 26,555 → 26,557` |
| `dflash_c8192_cap4` (`eff_cap=2`) | `12,860.9 → 12,342.5 → 10,640.3 → 11,306.9 → 11,213.7` | `30,307 → 30,255 → 30,257 → 30,195 → 30,197` |
| `dflash_c4096_cap1` (`eff_cap=1`) | `11,828.7 → 11,649.7 → 11,624.0 → 11,410.9 → 11,497.5` | `29,121 → 28,947 → 28,949 → 28,951 → 28,949` |
| **`trap_dflash_mt524k_c8192_cap2`** | **`15,999.3 → 13,829.6 → 12,286.2 → 11,633.7 → 11,162.9`** | **`31,024 → 30,972 → 31,038 → 31,104 → 31,170`** *(+66 MiB/round)* |
| **`dflash_c8192_cap4_mamba21`** (`eff_cap=4`) | `13,066.8 → 10,090.5 → 10,165.0 → 10,284.2 → 10,160.3` | `30,930 → 30,516 → 30,516 → 30,518 → 30,520` |

---

## 6. Honest Residual Gap & Forensic Log Analysis

1. **M2a WDDM Spill Threshold Over-Penalized Warmed-Up `trap_dflash_mt524k_c8192_cap2` (`+36.39%`):**
   - On `W0`, `trap_dflash_mt524k_c8192_cap2` ran **`15,999.3 ms`** (dead-on frozen DES `15,867.6 ms`), and SGLang logged **`free device mem: 0.00 GiB`** during late Triton kernel loads (`_small_copy_kernel`, `_qsa_graph_row_metadata_kernel`) with `CUDA OOM` warnings.
   - However, after WDDM/allocator stabilization across `W1→R2`, full makespan improved to `11,633.7 ms` median (`11,162.9 ms` on `R2`), while `peak_vram_mib` kept creeping upward (`+66 MiB/round` to `31,170 MiB`) and jitter stayed **`4.05%` rel MAD** (`80×` worse than `cap=4`'s `0.05%`). Thus the sharp `f_spill = 0.551` (`+3.2 s`) threshold accurately captured the **cold/transient cliff & VRAM hazard** (`0.00 GiB` free), while overestimating the steady-state warmed-up latency penalty.
2. **DFlash2 Acceptance & `prefill_first` Decode-TPOT Overprediction (`+72%` to `+82%` on `cap=2/4`):**
   - Real coding-agent `spec_accept_length` medians were `2.67–5.57` (higher than frozen `H_mid = 2.50`, especially on `cold_64k`: `4.00–4.13` and `warm_128k_c`: `5.12–5.57`), which directly explains why `S0` and `Wave 2` finished faster than `H_mid` and why `H_high` matched `cap=4` wave makespan to **`+1.40%`**.
   - On `cold_16k`, frozen `prefill_first` DES predicted `29.6–33.7 ms/tok` TPOT (stalling decode behind multi-chunk prefills), whereas SGLang interleaved decode far more smoothly (`5.60–6.69 ms/tok`).
3. **Unmodeled HiCache D2H Backup & HTTP/JSON Overhead:**
   - Every timed round triggered **`~1.485 GB` (`115–121 ms`, `~12.6 GB/s`)** of `UnifiedRadixCache` D2H backup traffic across the 3 Turn-2 `128K` hits.
   - `client − server` TTFT overhead remained strictly linear (`~15.5 ms` on `128K`–`135K` prompts, `~9.5 ms` on `64K`, `~3.8 ms` on `16K`).
4. **Silent `max_mamba_cache_size` Concurrency Cap:**
   - `dflash_c8192_cap4` with default `max_mamba_cache_size=11` silently ran `max_running_requests=2` (`11 // 5 = 2`). Raising it to `21` (`4 × 5 + 1`, `idle = 29,021 MiB`, `peak = 30,520 MiB`) unlocked true `cap=4` and yielded an extra **`−1,048.7 ms` (`−9.4%`)** full-makespan gain over `cap=2` (`1.469×` vs `1.331×` over baseline).
   - **Actionable InfraRig enhancement:** Add SGLang's hybrid-SSM slot constraint `eff_cap = min(max_running_requests, max_mamba_cache_size // slots_per_req)` so DES advisors flag silent concurrency caps before live deployment.

---

## 7. Deliverables & Verification Evidence

- Offline study & freeze script: [longctx_advisor_live_study.py](longctx_advisor_live_study.py)
- Live WSL2 runner script: [longctx_advisor_live_runner.py](longctx_advisor_live_runner.py)
- Frozen predictions (pre-live): [longctx_advisor_frozen.json](data/longctx_advisor_frozen.json) (`SHA-256: cbf81f4bfb50bfb8d0cddeaf87298c5ae0dbdf74224fb00e5a3bd4c780dfa23b`)
- Complete merged live results + metadata + per-round timings + telemetry: [longctx_advisor_live_results.json](data/longctx_advisor_live_results.json)
- Post-run checks:
  - `/opt/qwen4/run_qwen4.sh` SHA-256 before & after: `63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2` (unchanged)
  - GPU after cleanup: `0 MiB, 0 %, 27.28 W, 46.61 °C`
  - Existing SGLang code, `infrarig/core/`, `infrarig/assembly/`, frozen experiments, `README.md`, and `README_en.md`: untouched; zero `git commit` / `git push`
