# Qwen4 Long-Context Blind What-If Optimization Report

- **Study ID:** `qwen4-longctx-blind-whatif`
- **Evidence Tier:** `blind_pure_cpu_single_stream_cap1_anchored` (pure CPU DES; zero concurrent live measurements, zero SSH/GPU)
- **Payload SHA-256:** `b6fb43f7525075244d2f3726c4115996925ab72c519c1668330f719ff2e0df77`
- **Heap == SimPy Parity:** ALL 5 checked models exact match

## 1. First-Principles Derivation & Single-Stream Anchor Check

Derived strictly via `ModelArch.from_hf_config` + `derive_layer_params`:
- Effective KV page size: `page_size_eff(16) = 64` tokens/page (`indexer_compress_ratio = 4`)
- KV bytes/token: `6,080` B/tok (`5,760` NVFP4 main + `320` FP8 indexer)
- Linear SSM state: `30.0 MiB/slot` (BF16)
- Target weights: `20,942.5 MiB`
- Runtime calibration (AR `cap=1` idle `26,027.0 MiB`): embed `970.0 MiB` + fixed runtime/graph `2264.5 MiB`
- Draft calibration (DFlash2 `cap=1` idle `27,813.0 MiB`): weights `753.7 MiB` + draft KV(2048) `10.0 MiB` + workspace/graph `542.2 MiB`
- Logged `intermediate_ssm_state_cache` (`cap=1, mamba=11`): `480.0 MiB` (`0.469 GiB`, matches logged `0.47 GB`)
- Weight-only `DraftMemorySpec` warning triggered: `['draft model accounts for weights only; omitting draft KV ring and CUDA/runtime workspace can severely underestimate VRAM footprint']`

| Anchor | Metric | Predicted | Measured (`cap=1`) | Error |
| --- | --- | ---: | ---: | ---: |
| AR `mt=262K, c=2048, cap=1` | `S0_cold_128k` TTFT client | 5780.15 ms | 6091.13 ms | -5.11% |
| AR `mt=262K, c=2048, cap=1` | `S0_cold_128k` TPOT | 5.5514 ms | 6.1016 ms | -9.02% |
| DFlash2 `cap=1` | `S0_cold_128k` TPOT (`acc=3.122`) | 2.7724 ms | 3.0990 ms | -10.54% |
| DFlash2 `cap=1` | `cold_64k` TPOT (`acc=4.129`) | 2.0924 ms | 2.3000 ms | -9.03% |
| DFlash2 `cap=1` | `warm_128k_a` TPOT (`acc=3.122`) | 2.8402 ms | 3.0990 ms | -8.35% |
| DFlash2 `cap=1` | `warm_128k_b` TPOT (`acc=3.2`) | 2.8402 ms | 2.9910 ms | -5.04% |
| DFlash2 `cap=1` | `cold_16k` TPOT (`acc=3.048`) | 2.8310 ms | 3.0920 ms | -8.44% |
| DFlash2 `cap=1` | `warm_128k_c` TPOT (`acc=5.333`) | 1.5554 ms | 1.8090 ms | -14.02% |

## 2. Traps Caught *Before* Running Live Benchmarks

### A. Static Model Invariant Audits (`audit_model_invariants`)
| Case | Warnings | Codes |
| --- | ---: | --- |
| `trap_cap4_mamba11_shared_pcie` | 1 | `['state_pool_caps_concurrency']` |
| `trap_naive_slots_per_req_1` | 1 | `['spec_hybrid_state_slots_unverified']` |
| `trap_disjoint_pcie_mt524k` | 1 | `['disjoint_pcie_links']` |
| `fixed_cap4_mamba21_shared_pcie` | 0 | `[]` |

1. **Silent concurrency cap (`state_pool_caps_concurrency`)**: Under default `--max-mamba-cache-size 11` with `slots_per_req = 5`, requesting `max_running_requests = 4` silently caps `eff_cap = floor(11 / 5) = 2`. `dflash_c8192_cap4_mamba11` behaves identically to `dflash_c8192_cap2_mamba11`.
2. **Raising `mamba: 11 -> 21` carries a hidden `+1,020 MiB` VRAM tax**: `RecurrentStateMemorySpec` shows base pool `+300 MiB` (`330 -> 630 MiB`) plus `intermediate_ssm_state_cache` `+720 MiB` vs `cap=1` (`480 -> 1,200 MiB`; `+780 MiB` total vs `cap=2`). At `chunk=8192`, `dflash_c8192_cap4_mamba21` climbs to **`30,562.3 MiB` peak** (`f_cold = 0.703`, **`TRANSIENT_SPILL`**). Shrinking chunk to `2048` (`W_chunk = 444.0 MiB`) drops peak VRAM to **`29,277.0 MiB`** (`f_cold = 0.000`, **`TIGHT_JITTER`**).
3. **`mt=524K` oversubscription cliff (`trap_dflash_mt524k_c8192_cap2`)**: Idle VRAM alone is **`29,573.0 MiB`** (`+226.7 MiB` above `V_soft = 29,346.3 MiB` *before* any prefill arrives!), and active peak hits **`31,302.3 MiB`** (`f_cold = 1.000`, **`+1,303.9 MiB` over `mem_fraction_static = 0.92`**).
4. **`mt=131K` KV-pool infeasibility**: INFEASIBLE (KV pool capacity): warm_128k_c requires 135,168 prompt + 128 output = 135,296 tokens (2,114 pages), exceeding max_total_tokens=131,072 (2,048 pages).
5. **Shared `pcie_bus` write-through contention**: Unifying `ple_h2d`, `wddm_spill`, and `radix_prefix_cache@1` `evict_link`/`restore_link` onto one `50 B/ns` flow eliminates `disjoint_pcie_links` and exposes real D2H/H2D/spill interference:

| Config | Shared PCIe Round (ms) | Disjoint PCIe Round (ms) | Contention Delta (ms) |
| --- | ---: | ---: | ---: |
| `dflash_c4096_cap2_mamba11` | 10201.23 | 10201.22 | +0.00 |
| `trap_dflash_mt524k_c8192_cap2_cold` | 15899.02 | 15899.02 | +0.00 |

## 3. Multi-Round `WhatIfSandbox` Exploration & Frozen Predictions

- **Recommended Zero-Spill Cold Winner:** `dflash_c4096_cap2_mamba11`
- **Fastest Overall Cold (with transient spill risk):** `dflash_c4096_cap2_mamba11`
- **Cold Pareto Frontier:** `['dflash_c4096_cap2_mamba11', 'dflash_c4096_cap2_mamba11_mcps2', 'dflash_c4096_cap2_mamba11_mcps1', 'dflash_c4096_cap1', 'dflash_c2048_cap4_mamba21']`

| Trial | `eff_cap` | Idle (MiB) | Peak (MiB) | `f_spill` | Risk (`ret=0 / 25%`) | Round (ms) | P2 (ms) | Mean TPOT (ms) | P95 TTFT (ms) | Peak Active |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_ar_mt262k_c2048_cap1` | 1 | 26027.0 | 26471.0 | 0.000 | `SAFE` / `SAFE` | 13936.2 | 7451.1 | 5.545 | 6545.9 | 5 |
| `ar_mt262k_c4096_cap1` | 1 | 26027.0 | 26899.4 | 0.000 | `SAFE` / `SAFE` | 12999.0 | 7079.7 | 5.545 | 6174.5 | 5 |
| `ar_mt262k_c4096_cap4` | 4 | 26027.0 | 26899.4 | 0.000 | `SAFE` / `SAFE` | 11335.1 | 5415.8 | 17.267 | 4510.6 | 5 |
| `ar_mt262k_c8192_cap4` | 4 | 26027.0 | 27756.3 | 0.000 | `SAFE` / `SAFE` | 11251.9 | 5398.6 | 15.727 | 4493.4 | 5 |
| `dflash_c4096_cap1` | 1 | 27813.0 | 28685.4 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10670.3 | 5103.9 | 2.489 | 4706.4 | 2 |
| `dflash_c2048_cap2_mamba11` | 2 | 28053.0 | 28497.0 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 11128.3 | 4996.1 | 7.880 | 4569.7 | 2 |
| `dflash_c4096_cap2_mamba11` | 2 | 28053.0 | 28925.4 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10201.2 | 4634.9 | 7.208 | 4208.5 | 2 |
| `dflash_c8192_cap2_mamba11` | 2 | 28053.0 | 29782.3 | 0.252 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 11562.7 | 5196.0 | 7.371 | 4769.6 | 2 |
| `dflash_c8192_cap4_mamba11` | 2 | 28053.0 | 29782.3 | 0.252 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 11562.7 | 5196.0 | 7.371 | 4769.6 | 2 |
| `dflash_c8192_cap4_mamba21` | 4 | 28833.0 | 30562.3 | 0.703 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 13947.8 | 6031.3 | 16.897 | 5549.5 | 4 |
| `dflash_c4096_cap4_mamba21` | 4 | 28833.0 | 29705.4 | 0.412 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 12340.7 | 5359.9 | 17.159 | 4878.1 | 4 |
| `dflash_c2048_cap4_mamba21` | 4 | 28833.0 | 29277.0 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10737.0 | 4604.7 | 15.982 | 4122.9 | 4 |
| `dflash_c2048_cap4_mamba21_mcps1` | 4 | 28833.0 | 29277.0 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10833.4 | 4701.1 | 15.324 | 4232.7 | 4 |
| `dflash_c2048_cap4_mamba21_mcps2` | 4 | 28833.0 | 29277.0 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10813.4 | 4681.1 | 15.506 | 4264.1 | 4 |
| `dflash_c4096_cap2_mamba11_mcps1` | 2 | 28053.0 | 28925.4 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10263.6 | 4697.3 | 7.124 | 4285.3 | 2 |
| `dflash_c4096_cap2_mamba11_mcps2` | 2 | 28053.0 | 28925.4 | 0.000 | `TIGHT_JITTER` / `TIGHT_JITTER` | 10240.9 | 4674.6 | 7.155 | 4265.5 | 2 |
| `dflash_c4096_cap4_mamba21_mcps1` | 4 | 28833.0 | 29705.4 | 0.412 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 12415.3 | 5434.6 | 16.648 | 5024.0 | 4 |
| `trap_dflash_mt524k_c8192_cap2` | 2 | 29573.0 | 31302.3 | 1.000 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 15899.0 | 6962.7 | 9.215 | 6536.2 | 2 |
| `trap_dflash_mt524k_c8192_cap2_steady` | 2 | 29573.0 | 31302.3 | 0.000 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 10100.8 | 4600.4 | 6.749 | 4174.0 | 2 |
| `dflash_c8192_cap4_mamba21_steady` | 4 | 28833.0 | 30562.3 | 0.000 | `TRANSIENT_SPILL` / `SUSTAINED_SPILL` | 9870.6 | 4370.2 | 12.835 | 3888.4 | 4 |

## 4. Sensitivity Envelopes (`anchor_prefix`, `H_mid=2.50`, `H_high=5.44`)

| Frozen Config | `anchor_prefix` Round (ms) | `H_mid` Round (ms) | `H_high` Round (ms) | Spread (ms) |
| --- | ---: | ---: | ---: | ---: |
| `baseline_ar_mt262k_c2048_cap1` | 13936.2 (AR) | n/a | n/a | 0.0 |
| `dflash_c8192_cap4_mamba11` | 11562.7 | 12104.3 | 11069.2 | 1035.1 |
| `dflash_c4096_cap1` | 10670.3 | 11348.0 | 10018.0 | 1330.0 |
| `trap_dflash_mt524k_c8192_cap2` | 15899.0 | 16440.7 | 15405.5 | 1035.1 |
| `trap_dflash_mt524k_c8192_cap2_steady` | 10100.8 | 10642.4 | 9607.3 | 1035.1 |
| `dflash_c8192_cap4_mamba21` | 13947.8 | 14447.7 | 13571.3 | 876.4 |
| `dflash_c8192_cap4_mamba21_steady` | 9870.6 | 10370.4 | 9494.0 | 876.4 |
| `dflash_c4096_cap2_mamba11` | 10201.2 | 10742.9 | 9707.7 | 1035.1 |
| `dflash_c2048_cap4_mamba21` | 10737.0 | 11236.8 | 10360.4 | 876.4 |
| `dflash_c2048_cap4_mamba21_mcps1` | 10833.4 | 11283.5 | 10436.3 | 847.3 |
| `dflash_c4096_cap4_mamba21` | 12340.7 | 12840.5 | 11964.1 | 876.4 |

## 5. Steady-State Retention Sensitivity (`steady_retention_bps = 2500`)

| Steady Trial | `f_spill` (`ret=0.25`) | Round (ms) | P2 (ms) | Mean TPOT (ms) | P95 TTFT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `trap_dflash_mt524k_c8192_cap2_steady` | 0.2500 | 11550.4 | 5191.0 | 7.366 | 4764.6 |
| `dflash_c8192_cap4_mamba21_steady` | 0.1758 | 10889.9 | 4785.5 | 13.850 | 4303.7 |

## 6. Heap == SimPy Bit-Exact Verification

| Config | `model_sha256` | `sim_end_ns` | Parity |
| --- | --- | --- | --- |
| `baseline_ar_mt262k_c2048_cap1` | `17d538d87ac6...` | `92998175401987306/6672575` | `True` |
| `dflash_c4096_cap2_mamba11` | `0184a3a6b549...` | `13858328595287324234/1358345625` | `True` |
| `dflash_c8192_cap4_mamba11` | `df1f6244ad96...` | `15707698783547791834/1358345625` | `True` |
| `dflash_c8192_cap4_mamba21` | `83585b60f128...` | `44210851757324173074/3169473125` | `True` |
| `trap_dflash_mt524k_c8192_cap2` | `29d67e772883...` | `21597903643167017434/1358345625` | `True` |

> **Scope & Boundaries:** All concurrent numbers above are pure-CPU blind predictions anchored solely to single-stream `cap=1` facts. Zero MFU/MBU fitting, zero live concurrent runs, and zero holdout files were accessed.
