# Gate 3.3a · Mixed-Length Cold-Prefix Serving Reveal Results (`service-mixed-cold`)

**Status:** **REVEALED & SCORED** against immutable frozen forecast [service_mixed_cold_frozen.json](service_mixed_cold_frozen.json).

- **Frozen Payload SHA-256:** `439662f5453c84b216c0d404cd62b4325f2b60a0fc8b3527b998cacf83f42f6a` (`verified = true`, `6` source hashes checked, `12` candidate-scenarios checked, `heap_simpy_parity = true`)
- **Primary Artifacts:**
  - Collection & offline rescore script: [service_mixed_cold_reveal.py](service_mixed_cold_reveal.py)
  - Raw observations (`18` rounds, `54` requests, `0` invalidated): [service_mixed_cold_observed.jsonl](data/service_mixed_cold_observed.jsonl)
  - Per-round GPU / scheduler / startup / WDDM telemetry: [service_mixed_cold_telemetry.json](data/service_mixed_cold_telemetry.json)

## 1. Protocol Adherence & Remote Provenance

- **Zero-Leakage Check (Remote Logs):** Confirmed `0` hits for `service-mixed-cold` in `/opt/qwen4/sglang.log` and `/opt/qwen4/work/infrarig-p0-2a/service-*.log`, and `0` `#new-token: (6144|9216|14336)` hits in `p0-2a` logs.
- **Serving Stack (verbatim `/opt/qwen4/run_qwen4.sh` + `p0_serving_start.sh` overrides only):**
  - Device: `NVIDIA GeForce RTX 5090 D, 32607 MiB, driver 621.47` (WSL2 `Ubuntu-Qwen4` / Windows WDDM)
  - Runtime: Python `3.12.3`, PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`
  - SGLang tree: `/opt/qwen4/work/fp4-pv-prefill-sglang/python` (`git HEAD = 8f304aa56a51ce6bedacc4461ce5a2f2082794c3`, 4 pre-existing dirty files unmodified: `dashboard.py`, `qwen_sparse_attn_backend.py`, `vision.py`, `qwen4_exp.py`)
  - Model path: `/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated`
    - `config.json`: `26,326 B`, SHA-256 `018d75a4c98b57e2fc37708ee25bb8e813f9ee098374309f46c28116d5d48990`
    - `model.safetensors.index.json`: `13,846,407 B`, SHA-256 `8e6a4071a3b4d5ca42c374b9a74f71c6b7d0ba35cff66a136e3f69905f9b8c85`
    - `tokenizer_config.json`: `7,334 B`, SHA-256 `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`
  - Pinned flags: `--max-total-tokens 524288`, `--max-running-requests 2`, non-hybrid batching, `--disable-prefill-cuda-graph`, FP4 KV (`fp4_e4m3_block16`, K=1.41 GB / V=1.41 GB), Exact-V FP16 PV (`FP8_PV=0`, `FP4_PV=0`), DFLASH (`block_size=8`), HiCache (`hicache-size=10`), loopback `127.0.0.1:10073`.
  - Startup capacity log (identical across all 3 budgets): `max_total_num_tokens=524288, max_prefill_tokens=16384, max_running_requests=2, context_len=524288, available_gpu_mem=2.37 GB`.
- **Cold-Prefix Isolation & Validity Assertions:**
  - Seed scheme: `service-mixed-cold:b{block}:c{budget}:r{req_idx}` (`SHA-256` + unique 64-token header), non-special IDs strictly in `[100, 240000)` (all Qwen4 special/added tokens are `>= 248044`).
  - Simultaneous `t=0` arrival via `threading.Barrier(3)`: max `send_offset_ms` spread across 3 requests was `0.418 ms` (`2048`), `0.349 ms` (`4096`), `0.281 ms` (`8192`).
  - **18/18 valid rounds (`0` invalidated, `0` unstable budgets):** `cached_tokens == 0` for `54/54` requests, `completion_tokens == 32` for `54/54` requests, `num_retractions == 0` for `54/54` requests, `triton_late_load_warnings == 0` on all `18/18` timed rounds.
- **Randomized Interleaved Schedule (`6` blocks, `18` fresh isolated servers, `2` untimed warmups each, seed `service-mixed-cold:perm:v1`):**
  - `b0: [8192, 2048, 4096]`, `b1: [4096, 2048, 8192]`, `b2: [8192, 2048, 4096]`, `b3: [4096, 8192, 2048]`, `b4: [8192, 2048, 4096]`, `b5: [4096, 8192, 2048]`.
- **Zero-Timing Preflight:** Separate non-study run (`preflight-only`, `budget=4096`) confirmed `prompt_tokens`, `cached_tokens == 0`, `completion_tokens == 32`, `output_ids` SHA-256 support, and SGLang `meta_info` fields prior to timed collection.

## 2. Measured Summary Table (`[6144, 9216, 14336]`, `output=32`, `n=6` paired blocks)

| Budget | Makespan med (ms) | Rel MAD (%) | Prefill Steps (P) | Decode Logs (D) | TTFT med `r0 / r1 / r2` (ms) | TPOT med `r0 / r1 / r2` (ms) | Passed med | Goodput med (rps) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2048** | **1,473.704** | 3.802 | `15` (all 6) | `0–1` | `721.6 / 559.8 / 1,233.5` | `6.99 / 12.90 / 1.54` | `2.0` (`2–3/3`) | **1.3572** |
| 4096 | 1,893.953 | 0.707 | `8` (all 6) | `0–1` | `1,217.5 / 932.6 / 1,561.2` | `2.18 / 13.13 / 1.76` | `2.0` (`2–3/3`) | 1.1303 |
| 8192 | 1,964.651 | 1.432 | `4–5` (`5`: 4x, `4`: 2x) | `0–1` | `1,278.1 / 1,670.4 / 1,334.1` | `1.97 / 1.78 / 1.80` | `2.5` (`2–3/3`) | 1.2645 |

- **Observed Makespan Pairwise Gaps (ALL 3 pairs decidable; threshold `max(3.0%, 2 * max(MAD))`):**
  - `4096` vs `2048`: **`+420.25 ms` (`+28.52%`)** > `7.60%` threshold (decidable: `2048 < 4096`).
  - `8192` vs `4096`: **`+70.70 ms` (`+3.73%`)** > `3.00%` threshold (decidable: `4096 < 8192`).
  - `8192` vs `2048`: **`+490.95 ms` (`+33.31%`)** > `7.60%` threshold (decidable: `2048 < 8192`).
- **True Best:** Makespan = **`2048`** (`1,473.704 ms`), Goodput = **`2048`** (`1.3572 rps`).
- **Individual Round Makespans (ms):**
  - `2048`: `[1399.76, 1580.71, 1460.82, 1486.59, 1435.60, 1551.33]`
  - `4096`: `[1894.52, 1776.36, 1915.13, 1762.57, 1899.56, 1893.38]`
  - `8192`: `[1994.87, 1901.65, 1997.85, 1950.88, 1978.42, 1938.60]`
- **Prefill Step Count Match vs Frozen Model:** `2048 -> 15` (exact match to frozen `15`), `4096 -> 8` (exact match to frozen `8`), `8192 -> 5` in `4/6` blocks (exact match to frozen `5`; `4` in `b3, b4` when `r1` and `r2` admitted first, packing tail differently).
- **Output Hash & DFLASH Note:** `output_ids` SHA-256 was captured for `54/54` requests; `38/54` synthetic cold requests converged to the same deterministic output sequence (`30571aa7422e...`, `15/54` unique hashes overall). As a result, real DFLASH acceptance was `spec_accept_length = 5.49–6.40` (`spec_verify_ct = 5–6` verify steps) rather than the frozen model's conservative `[80, 20]` (`~1.2` tok/step, `52` decode steps), explaining the lower absolute makespan on unspilled `2048`.

## 3. Forecast vs Measured Across All 4 Frozen Scenarios

Scored via `uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.service_mixed_cold_study --score experiments/qwen/data/service_mixed_cold_observed.jsonl`:

| Scenario (`V_cap`) | `2048` Pred / Obs (err) | `4096` Pred / Obs (err) | `8192` Pred / Obs (err) | MAPE (%) | Pairwise Acc | Makespan Pick (Regret) | Goodput Pick (Regret) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`strict_early_spill` (`0.89`)** | `1,950.30 / 1,473.70` (`+32.3%`) | `2,064.67 / 1,893.95` (`+9.0%`) | `2,390.24 / 1,964.65` (`+21.7%`) | 21.006 | **100.0% (3/3)** | **`2048` (`0.0%`)** | **`2048` (`0.0%`)** |
| `central` (`0.90`, primary) | `1,950.30 / 1,473.70` (`+32.3%`) | `1,829.31 / 1,893.95` (`-3.4%`) | `2,243.46 / 1,964.65` (`+14.2%`) | 16.648 | 66.67% (2/3) | `4096` (`28.517%`) | `4096` (`16.718%`) |
| `mild_spill` (`0.92`) | `1,950.30 / 1,473.70` (`+32.3%`) | `1,829.31 / 1,893.95` (`-3.4%`) | `1,949.89 / 1,964.65` (`-0.8%`) | 12.168 | 33.33% (1/3) | `4096` (`28.517%`) | `4096` (`16.718%`) |
| `optimistic_no_spill` (`0.95`) | `1,950.30 / 1,473.70` (`+32.3%`) | `1,829.31 / 1,893.95` (`-3.4%`) | `1,814.14 / 1,964.65` (`-7.7%`) | 14.471 | 0.0% (0/3) | `null` (tie `4096/8192`) | `4096` (`16.718%`) |

### Key Scientific Takeaways

1. **`strict_early_spill` (`0.89 * V_total`) matched reality 100% on ranking and regret:** Real RTX 5090 D hardware confirmed that **both `4096` and `8192`** crossed the WDDM VRAM-spill cliff under `max_total_tokens=524288`, making **`2048 < 4096 < 8192`** the exact observed order (`3/3` decidable pairs correct, `0.0%` makespan regret, `0.0%` goodput regret).
2. **`8192` is strictly worst on makespan and excluded as predicted:** `+490.95 ms` (`+33.314%`) slower than `2048` and `+70.70 ms` (`+3.73%`) slower than `4096`.
3. **Consensus / Honest Abstention worked as designed:**
   - `mt524288_spill_bracket` (`{strict_early_spill, central, mild_spill}`) **honestly abstained** (`consensus_choice = null`, `abstained = true`) because `strict_early_spill` selected `2048` while `central`/`mild_spill` selected `4096`, and **commonly excluded `[8192]`** on **both** makespan and goodput — confirming the real cliff lay right between `0.89` and `0.90` (`strict_early_spill` vs `central`)!
   - `all_four_scenarios` likewise abstained on both metrics and commonly excluded `[8192]` on goodput.
4. **Why absolute MAPE was `12.2–21.0%` despite `100%` ranking accuracy:** All 4 scenarios overpredicted `2048` by `+32.3%` (`+476.6 ms`) solely because the frozen model assumed DFLASH `[80, 20]` (`52` decode steps), whereas synthetic cold prompts achieved `spec_accept_length = 5.49–6.40` (`5–6` verify steps). Notice the predicted spill penalty deltas from `strict_early_spill` (`2048 -> 8192: +439.9 ms`) are remarkably close to the observed penalty (`+490.95 ms`).

## 4. Naive Baseline Regret Comparison

| Baseline / Selector | Makespan Regret (%) | Goodput Regret (%) | Notes |
|---|---:|---:|---|
| Naive `always_max_8192` | **`+33.314%`** | **`+6.830%`** | Fails `<= 5.0%` regret target on both metrics (severe WDDM spill) |
| Naive `always_min_2048` | `0.000%` | `0.000%` | True best under `mt524288` spill regime |
| Frozen `strict_early_spill` (`0.89`) | **`0.000%`** | **`0.000%`** | Unique winner `2048`; `3/3` pairwise accuracy |
| Frozen `central` (`0.90`) | `+28.517%` | `+16.718%` | Missed `4096` partial soft-cliff spill |
| Frozen `mt524288_spill_bracket` consensus | abstained (`null`) | abstained (`null`) | Honest abstention; excluded `8192` on both metrics |

## 5. Honest WDDM VRAM-Spill & GPU Telemetry Observations

Combined signals from WSL2 `nvidia-smi` (`200 ms` polling), Windows host PerfMon `\GPU Adapter Memory(*)\{Dedicated,Shared} Usage` (`250 ms` polling, `9,768` CSV rows on primary adapter `luid_0x00000000_0x0000f99a_phys_0`), and SGLang server logs:

| Budget | `nvidia-smi` Peak VRAM (MiB) | WDDM Dedicated Peak (MiB) | WDDM Shared Peak (MiB) | Triton Late-Load Warns (Warmup, `free < 1 GiB`) | Prefill `input_tok_s` med | GPU Power med / max (W) | SM Clock med (MHz) | Temp max med (°C) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2048** | `30,093.0` (`30,125` max) | `30,157.8` | `30,235.8` | **`0/6` servers (`0` warns)** | **`23,028.9`** | `370.3 / 485.9` | `2,835` | `56.5` |
| **4096** | `30,459.0` (`+366 MiB`) | `30,524.8` | `30,747.8` (`+512 MiB`) | **`3/6` servers (`1` warn, `0.69 GiB` free)** | `20,713.8` (`-10.1%`) | `335.4 / 397.9` (`-18.1%`) | `2,842` | `53.7` |
| **8192** | `30,708.0` (`31,228` max) | `30,773.6` (`31,293.7` max) | `30,747.8` (`30,811.8` max) | **`6/6` servers (`9–10` warns, `0.00 GiB` free)** | `20,334.3` (`-11.7%`) | `342.6 / 391.5` (`-19.4%`) | `2,850` | `53.5` |

- **Idle WDDM Baseline (`ded < 100 MiB`, `n=215` samples):** `Dedicated = 4.8 MiB`, `Shared med = 0.2 MiB` (max `84.2 MiB`).
- **Caveat on Windows WDDM `Shared Usage`:** On WSL2/WDDM, `Shared Usage` tracks the full virtualized CUDA commit (`~30.2 GiB` even on unspilled `2048`), so the raw `30 GiB` magnitude alone must **not** be misinterpreted as `30 GiB` of spilled pages. What *is* directly diagnostic is the convergence of **four independent physical signals**:
  1. **`+512.0 MiB` WDDM Shared commit step-up** (`30,235.8 -> 30,747.8 MiB`) and `+366–1,135 MiB` `nvidia-smi` / Dedicated peak increase moving from `2048` to `4096`/`8192`.
  2. **SGLang Triton low-memory warnings** escalating monotonically from **`0` (`2048`)** to **`1` at `0.69 GiB` free (`4096`)** to **`9–10` down to `0.00 GiB` free (`8192`)** during warmup (zero warnings during timed rounds because warmups absorbed kernel loading).
  3. **Peak GPU power drop of `-18.1%` (`4096`) and `-19.4%` (`8192`)** relative to `2048` (`485.9 W -> 397.9 / 391.5 W`), alongside flat SM clocks (`2,835–2,850 MHz`) and *lower* GPU temperatures (`56.5 -> 53.7 / 53.5 °C`), ruling out thermal/power throttling and indicating PCIe/WDDM memory stalls.
  4. **Prefill throughput drop** (`23,028.9 -> 20,713.8 / 20,334.3 tok/s`, `-10.1% / -11.7%`).
- **Admission-Order Variance Caveat:** With 3 simultaneous HTTP requests arriving within `< 0.5 ms`, OS/socket scheduling order varied across blocks (e.g., `r0` queued in `3/6` `4096` blocks), shifting individual `ttft_ms <= 0.25 * L` pass/fail counts between `2/3` and `3/3` without altering the decisive makespan order `2048 < 4096 < 8192`.

## 6. Remote Cleanup Verification

- All isolated SGLang server processes and the Windows WDDM PerfMon sampler were stopped cleanly.
- Temporary remote files (`/tmp/infrarig_gate33a` in WSL2 and `C:\Users\sshadmin\AppData\Local\Temp\infrarig_gate33a` on Windows) were deleted (`TMP_EXISTS=no`, `TEMP_EXISTS=False`).
- `/opt/qwen4/run_qwen4.sh` remained untouched (`1975 B`, `Dec 10 13:32`).
- Verified final GPU state on `campus-target`: **`nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader` -> `0 MiB, 0 %`**.

## 7. Reproduction Commands

```powershell
# Verify frozen bundle integrity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.service_mixed_cold_study --verify

# Offline rescore of reveal observations
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.service_mixed_cold_study --score experiments/qwen/data/service_mixed_cold_observed.jsonl
```
