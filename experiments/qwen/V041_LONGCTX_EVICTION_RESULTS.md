# v0.4.1 · Live RTX 5090 D Multi-Session KV/SSM/Radix Eviction Reveal & Honest Hypothesis Falsification (`v041-longctx-eviction`)

**Status:** Complete. All **35 live requests** across 4 scenarios (`a1_onehit_evict`, `a2_twohit_l2_restore`, `evict_b_mamba_state_slots`, `evict_c_forking_prefix_tree`; **0 OOM / 0 errors / 0 dropped runs**) executed cleanly against untouched `/opt/qwen4/run_qwen4.sh` (`SHA-256: 63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`) on **NVIDIA GeForce RTX 5090 D** (`32,607 MiB`, **PCIe Gen5 x16**, WSL2 SGLang), scored against immutable freeze `a8908c683ab8aa0b515b75bee58538639a4b74fd1831274f01da1b8664869103` (commit `96fa09f`). Remote GPU verified returned to **`0 MiB, 0 %` idle**.

---

## 1. Pre-Registered Falsification Verdicts (`--score`)

| Test | Pre-Registered Winner (`--score`) | Observed Probe (`cached_tokens` / `server TTFT`) | Competing Hypotheses | Underlying Real SGLang Mechanism (Source-Verified) |
|---|---|---|---|---|
| **1. HiCache Admission** (`a1_onehit_evict/A0_revisit`, cross-checked on `a2`) | **`H_wb_all`** *(behaviorally)* | **`131,072` (`98.5%`) / `149.47 ms`** (`a2`: `131,072 / 143.10 ms`) | `H_wt_min1`: `0` / `5,844.30 ms` (**`3,809.96%` APE — falsified**); `H_wb_all`: `131,072` / `160.67 ms` (`7.49%` APE) | **Off-by-one `hit_count` convention!** Server runs `hicache_write_policy='write_through'` (NOT `write_back`), which sets `write_through_threshold = 1` (`unified_radix_cache.py:656-658`). Because `node.hit_count` starts at `0` and increments to `1` on the **first insert** (`unified_tree_core.py:138,1265-1283,1548,1613`), `1 >= 1` backs up **every session on first insert** (= `write_through_min_hits = 0` in InfraRig semantics). |
| **2. SSM Slot Eviction** (`evict_b_mamba_state_slots/B0_revisit`, controlled by `B12_control`) | **`H_ssm_host_backup`** | **`32,768` (`94.1%`) / `126.90 ms`** (`B12_ctrl`: `32,768 / 121.96 ms`, **`+4.94 ms`**) | `H_ssm_hard_evict`: `0` / `1,504.73 ms` (**`1,085.79%` APE — falsified**); `H_ssm_host_backup`: `32,768` / `91.75 ms` (`27.70%` APE) | SGLang's **86-slot, `2.84 GB` Host Mamba cache** (`page_first`, `sync torch fallback`) preserved and restored `B0`'s evicted SSM state in **`+4.94 ms`** (`~6.4 GB/s` effective for `30.0 MiB`) while all `32,768` KV tokens stayed resident in GPU L1. |
| **3. Radix Tree vs Flat Cache** (`evict_c_forking_prefix_tree/f0_revisit`, controlled by `f3_control`) | **`radix_H_wb_all`** *(behaviorally)* | **`245,760` (`99.2%`) / `152.50 ms`** (`f3_ctrl`: `245,760 / 143.12 ms`, **`+9.38 ms`**) | `flat_prefix_cache`: `0` / `11,059.58 ms` (**`7,152.05%` APE — falsified**); `radix_H_wt_min1`: `131,072` / `5,306.92 ms` (`3,379.88%` APE); `radix_H_wb_all`: `245,760` / `155.30 ms` (`1.84%` APE) | `UnifiedRadixCache` + eager first-insert `write_through` preserved `f0`'s evicted tail pages in Host L2 and restored them on revisit. **Bonus surprise on branch `f1`:** `f1` got **`0` cached tokens (`12,086.65 ms`)** before `f2`/`f3` hit `131,072` (`5,843.92` / `5,831.40 ms`) because of hybrid-SSM `branching_checkpoint_depth` (§4.3). |

> **Important error-cancellation audit:** The flattering `7.49%` (`a1/A0_revisit`) and `1.84%` (`c/f0_revisit`) TTFT APEs under `H_wb_all` / `radix_H_wb_all` are **partially driven by two opposing errors canceling** (§4.4): real L1-resident controls (`B12`, `A4`, `f3`) are **`+32.8 to +48.6 ms` slower** than frozen DES (`26.9%–33.9%` APE), while real L2→L1 H2D restore deltas on **PCIe Gen5 x16** (`+9.38 to +17.58 ms`) are **`~4×–6×` faster** than frozen `12 B/ns` (`+60.7 to +69.1 ms`).

---

## 2. Experimental Setup & Integrity Checks

- **Immutable Freeze Verified:** `--verify` passed (`verified: true`, `sha_match: true`, `protocol_sha_match: true`, `simpy_parity: 6/6 bit_identical`).
- **Hardware & PCIe Link:** `NVIDIA GeForce RTX 5090 D` (`32,607 MiB`), **`pcie.link.gen = 5/5`, `width = 16/16`** (`Gen5 x16`). Pre-run idle: `0 MiB, 0 %, 24.81 W, 39.7 °C`; loaded idle: `29,741 MiB, 0 %, 78.31 W, 43.4 °C`; post-run idle: **`0 MiB, 0 %, 25.84 W, 44.0 °C`**.
- **Authentic Disjoint Corpus:** `604` distinct `.py` files (`seed = 20261228`) from `/opt/qwen4/work/qsa-prefill-indexer-sglang/python/sglang/**/*.py` (`5,590` available), tokenized with `Qwen4-35B-A3B-NVFP4-Abliterated`. Every distinct session starts with a unique `64`-token nonce header (`0` unintended cross-session prefix overlap; exact `% 64 == 0` lengths verified for all 35 payloads).
- **Flush & Isolation Hygiene:** `POST /flush_cache` returned **HTTP `200 OK` on attempt 1** before all 4 scenarios (`Reset HybridReqToTokenPool` + `Cache flushed successfully!` confirmed in `/opt/qwen4/sglang.log` for each). Sequential dispatch with `2.5 s` post-request drain.
- **SGLang Boot Config (from `/opt/qwen4/sglang.log`):**
  - `Setting page size to 64 for compressed QSA (full//ratio compressed addressing).`
  - `max_total_num_tokens=524288, chunked_prefill_size=2048, max_mamba_cache_size=11, available_gpu_mem=2.37 GB`
  - `hicache_write_policy='write_through'`, `hicache_host_memory_mode='cache'`, `hicache_size=10`, `hicache_io_backend='kernel'`, `hicache_mem_layout='page_first'`
  - Host pools: KV `1,181,120` tok (`6.80 GB`, mlocked), QSA indexer `18,455` pages (`0.38 GB`), **Mamba `86` state slots (`2.84 GB`, mlocked)**; `NPU HiCache Mamba state transfer mode: sync torch fallback.`
  - `mamba_radix_cache_strategy='extra_buffer'`, `mamba_track_interval=256`, `Tree cache: UnifiedRadixCache (Python TreeCore, hybrid_ssm=True, hicache_attached=True)`.
  - Boot healthy after `69.0 s`; warmup (`128` tok): `477.66 ms` server (`488.93 ms` client), `cached = 0`.
- **Data Provenance Note:** Raw observations are archived at [v041_longctx_eviction_observed.jsonl](data/v041_longctx_eviction_observed.jsonl) and [v041_longctx_eviction_telemetry.json](data/v041_longctx_eviction_telemetry.json). Because WSL2 recycled ephemeral `/tmp/v041_eviction` after the SSH session exited, all 35 rows were extracted verbatim from the streamed run stdout (`4`-decimal precision), with `total_ms = round(ttft_srv + (completion_tokens - 1) * tpot_ms, 4)` (`±0.002 ms`). `l2_restore_tokens` and `evicted_tokens` are `0` placeholders because SGLang does not emit per-request HiCache restore/evict token counts at default `INFO` log level.

---

## 3. Target Sim-vs-Real Scorecard (`--score`, `n = 1` per Request)

| Scenario / Request | Prompt (tok) | Obs Cached (`%`) | Obs Server TTFT (ms) | Obs Client TTFT (ms) | Obs TPOT (ms) | Obs Total (ms) | Hypothesis | Pred Cached | Pred TTFT (ms) | TTFT APE | In PCIe Env? | TPOT APE | Total APE |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|
| `a1_onehit_evict / A0_revisit` | 133,120 | **131,072** (98.5%) | **149.47** | 162.75 | 3.117 | 246.09 | `H_wt_min1` | 0 | 5,844.30 | **3,809.96%** | **F** | 24.54% | 2,323.76% |
| `a1_onehit_evict / A0_revisit` | 133,120 | **131,072** (98.5%) | **149.47** | 162.75 | 3.117 | 246.09 | **`H_wb_all`** | **131,072** | **160.67** | **7.49%** | **T** | 24.54% | 14.19% |
| `a2_twohit_l2_restore / A0_revisit` | 133,120 | **131,072** (98.5%) | **143.10** | 156.60 | 2.615 | 224.15 | `H_wt_min1` | 131,072 | 160.71 | 12.31% | T | 48.46% | 25.38% |
| `a2_twohit_l2_restore / A0_revisit` | 133,120 | **131,072** (98.5%) | **143.10** | 156.60 | 2.615 | 224.15 | **`H_wb_all`** | 131,136 | 158.42 | **10.71%** | T | 48.46% | 24.36% |
| `a2_twohit_l2_restore / A4_control` | 133,120 | 131,072 (98.5%) | **131.89** | 144.93 | 3.718 | 247.14 | *(both)* | 131,072 | **91.64** | **30.52%** | **F** | 17.97% | 24.67% |
| `evict_b_mamba_state_slots / B0_revisit` | 34,816 | **32,768** (94.1%) | **126.90** | 131.15 | 3.131 | 223.95 | `H_ssm_hard_evict` | 0 | 1,504.73 | **1,085.79%** | **F** | 14.78% | 621.66% |
| `evict_b_mamba_state_slots / B0_revisit` | 34,816 | **32,768** (94.1%) | **126.90** | 131.15 | 3.131 | 223.95 | **`H_ssm_host_backup`** | **32,768** | **91.75*** | **27.70%** | **F** | 14.78% | 9.29% |
| `evict_b_mamba_state_slots / B12_control` | 34,816 | 32,768 (94.1%) | **121.96** | 126.18 | 2.893 | 211.63 | *(both)* | 32,768 | **89.12** | **26.92%** | **F** | 24.22% | 5.25% |
| `evict_c_forking_prefix_tree / f0_revisit` | 247,808 | **245,760** (99.2%) | **152.50** | 174.97 | 4.913 | 304.80 | `radix_H_wt_min1` | 131,072 | 5,306.92 | **3,379.88%** | **F** | 20.71% | 1,680.72% |
| `evict_c_forking_prefix_tree / f0_revisit` | 247,808 | **245,760** (99.2%) | **152.50** | 174.97 | 4.913 | 304.80 | **`radix_H_wb_all`** | **245,760** | **155.30** | **1.84%** | **T** | 20.71% | 9.43% |
| `evict_c_forking_prefix_tree / f0_revisit` | 247,808 | **245,760** (99.2%) | **152.50** | 174.97 | 4.913 | 304.80 | `flat_prefix_cache` | 0 | 11,059.58 | **7,152.05%** | **F** | 20.71% | 3,568.06% |
| `evict_c_forking_prefix_tree / f3_control` | 247,808 | 245,760 (99.2%) | **143.12** | 167.18 | 4.177 | 272.59 | *(all 3)* | 245,760 | **94.57** | **33.92%** | **F** | 20.06% | 27.34% |

*\*Includes frozen analytical `+31,457,280 B / 12 B/ns + 5 us = +2.626 ms` Host-Mamba-only H2D restore addendum.*

### Full Non-Target Trace Summary (All Cold Fillers, Touches, and Branches)
- **`a1_onehit_evict`:** `A0` cold `6,564.23 ms` (first post-flush 128K), `A1..A4` cold `6,161.22–6,229.65 ms` (mean `6,193.27 ms` vs frozen `5,752.66 ms`, **`+7.66%`**), peak VRAM `30,287 MiB`.
- **`a2_twohit_l2_restore`:** `A0` cold `6,484.04 ms`, `A0_touch` (`+64` tok, `131,072` cached) **`101.63 ms`** server (`114.00 ms` client, `tpot = 8.824 ms` at `acc = 1.78`), `A1..A4` cold `6,169.90–6,228.21 ms` (mean `6,201.28 ms`), peak VRAM `30,227 MiB`.
- **`evict_b_mamba_state_slots`:** `B0` cold `1,732.98 ms` (first post-flush 32K), `B1..B12` cold `1,496.39–1,550.38 ms` (mean `1,522.98 ms` vs frozen `~1,416 ms`), peak VRAM `30,195 MiB`.
- **`evict_c_forking_prefix_tree`:**

| Request | Prompt (tok) | Cached (`%`) | Server TTFT (ms) | Client TTFT (ms) | `mamba usage` (Log Transition) |
|---|---:|---:|---:|---:|---|
| `f0` | 245,760 | `0` (0.0%) | `12,041.90` | `12,065.50` | `0.27` (`3/11` slots) |
| **`f1`** | 245,760 | **`0` (0.0%)** | **`12,086.65`** | `12,109.93` | **`0.27 → 0.36`** at `pending=114,688` (`pos=131,072`!) |
| **`f2`** | 245,760 | **`131,072` (53.3%)** | **`5,843.92`** | `5,865.84` | `0.36` (`4/11` slots) |
| **`f3`** | 245,760 | **`131,072` (53.3%)** | **`5,831.40`** | `5,853.69` | `0.36` (`4/11` slots) |
| `f0_revisit` | 247,808 | **`245,760` (99.2%)** | **`152.50`** | `174.97` | `0.36` (`4/11` slots) |
| `f3_control` | 247,808 | **`245,760` (99.2%)** | **`143.12`** | `167.18` | `0.36` (`4/11` slots) |

- **HTTP JSON `input_ids` parsing overhead (`client − server`):** Strictly linear `~93–101 ns/tok` — `32K`: `4.0–4.3 ms`; `128K`: `12.3–13.5 ms`; `245K`: `22.3–24.1 ms`. Matches `v04-longctx-agent` (`~94–100 ns/tok`).

---

## 4. Root-Cause Analysis of Every Match and Every Surprise

### 4.1 Off-by-One `write_through` Admission Semantics (Why `a1/A0_revisit` and `c/f0_revisit` Both Restored from L2)
The live server runs **`hicache_write_policy = 'write_through'`** (default), NOT `'write_back'`. Direct inspection of SGLang's `UnifiedRadixCache` explains why `H_wt_min1` failed:
- `unified_radix_cache.py:656-658`: `self.write_through_threshold = 1 if hicache_write_policy == "write_through" else 2`.
- `unified_tree_core.py:138, 1265-1283, 1548, 1613`: `node.hit_count` initializes to **`0`**, and `_inc_hit_count_and_check` increments `0 → 1` during the **initial `insert()`** call. Thus `hit_count >= 1` is **true on the first write**!
- **Actionable InfraRig fix:** Map SGLang's `write_through` (`threshold = 1`) to `write_through_min_hits = 0` in `radix_prefix_cache@1` (and reserve `write_through_min_hits = 1` for SGLang's `write_through_selective`, which sets `threshold = 2`).

### 4.2 Hybrid Host Mamba Backup (`86` Slots, `2.84 GB`) Saved `B0_revisit`
With `13` disjoint `32K` sessions (`425,984 < 524,288` KV tokens, `13 > 11` GPU Mamba slots), `B0`'s GPU SSM slot was evicted while its KV pages remained in L1. SGLang's `86`-slot Host Mamba cache restored `B0`'s SSM state seamlessly (`cached_tokens = 32,768`, **`+4.94 ms`** over `B12_control` vs frozen analytical **`+2.63 ms`** at `12 B/ns`). The `~6.4 GB/s` effective rate for `30.0 MiB` (`31,457,280 B / 4.94 ms`) reflects the logged `sync torch fallback` path (plus single-run jitter).

### 4.3 Unpredicted Hybrid-SSM Surprise: `f1` Missed the Shared `128K` Root Before `f2`/`f3` Hit It
In `evict_c_forking_prefix_tree`, all 4 branches share the **exact same `131,072`-token `repo` prefix**, yet **`f1` scored `0` cached tokens (`12,086.65 ms`)** — only `f2` and `f3` hit `131,072` (`5,843.92` and `5,831.40 ms`).
- **Source-verified cause (`unified_cache/components/mamba.py:200-228`):** When `f0` completed as a single unsplit chain (`0..245,760`), SGLang had **no Mamba checkpoint at `131,072`** (`full_kv_hit_length = 131,072`, `mamba_boundary_len = 0`).
- During `f1`'s match, `branching_checkpoint_depth()` identified `131,072` as the branching point, so `f1` **recomputed `0..131,072`** and eagerly persisted a Mamba checkpoint right at `131,072` — directly visible in `/opt/qwen4/sglang.log` line 1341 where `mamba usage` jumps **`0.27 → 0.36` (`3 → 4 / 11` slots) at exactly `pending-token: 114,688` (`245,760 − 131,072`)**.
- Once that checkpoint existed, `f2` and `f3` immediately hit `131,072` (`53.3%`, saving **`~6.25 s`** each).
- **Actionable InfraRig finding:** Standard KV-only radix trees assume a 2-branch fork hits the shared root on branch #2 (`f1`). Hybrid-SSM radix caches with lazy branching checkpoints (`branching_checkpoint_depth`) **miss on branch #2 (`f1`) and only hit starting on branch #3 (`f2+`)**.

### 4.4 L1-Control Gap (`+33–49 ms`) vs Fast PCIe Gen5 x16 Restore (`~46–47 GB/s` Inferred) — Honest Error-Cancellation Audit
1. **L1-resident control TTFT deficit (monotonically growing with context):**
   - `B12_control` (`32K`): obs `121.96 ms` vs sim `89.12 ms` → **`+32.83 ms` (`26.92%` APE)**
   - `A4_control` (`128K`): obs `131.89 ms` vs sim `91.64 ms` → **`+40.25 ms` (`30.52%` APE)**
   - `f3_control` (`245K`): obs `143.12 ms` vs sim `94.57 ms` → **`+48.55 ms` (`33.92%` APE)**
   - This is a **`~+30 ms` fixed offset** (Python `TreeCore` lookup, Mamba COW copy, `2,048`-tok chunk + decode-prep overhead) plus **`~+0.074 ms / 1K ctx`** steeper context scaling (`32K → 245K` grew `+21.16 ms` real vs `+5.44 ms` sim, **`3.9×`** steeper). Note also that `a2/A4_control` (`131.89 ms`) ran **`+22.33 ms`** slower than `v04`'s `agent_128k_turn2_hit` (`109.56 ms` server).
2. **Inferred L2→L1 H2D restore deltas (far faster than frozen `12 B/ns`!):**
   - `a1/A0_revisit − a2/A4_control`: **`+17.58 ms`** for `131,072 × 6,080 B + 31.5 MB = 828.4 MB` → **`~47.1 GB/s`** inferred.
   - `a2/A0_revisit − a2/A4_control`: **`+11.21 ms`** for `828.4 MB` (if compared against `v04`'s `109.56 ms` baseline: `+33.54 ms` → `24.7 GB/s`, and `a1`: `+39.91 ms` → `20.8 GB/s`).
   - `c/f0_revisit − c/f3_control`: **`+9.38 ms`**. Under **page-granularity LRU eviction**, `589,824 − 524,288 = 65,536` tokens (`398.5 MB` + `31.5 MB` SSM = **`430.0 MB`**, NOT the entire `114,688`-tok leaf) must be evicted and restored → **`~45.8 GB/s`** inferred.
   - Both `47.1 GB/s` and `45.8 GB/s` are **physically consistent with the verified `PCIe Gen5 x16` link** (theoretical unidirectional `~63 GB/s`, typical pinned H2D `~45–55 GB/s`), whereas our frozen no-prior sweep stopped at `24 B/ns` (`12 B/ns` central). *(Caveat: these are **inferred** deltas from end-to-end TTFT subtraction, NOT direct `cudaMemcpy`/NVTX bandwidth measurements.)*
3. **Why `H_wb_all` / `radix_H_wb_all` looked so close:** `(+40 ms L1 base miss) + (−52 ms Gen5 PCIe restore) ≈ −12 ms` at `a1/A0_revisit` (`7.49%` APE) and `(+49 ms) + (−51 ms) ≈ −3 ms` at `f0_revisit` (`1.84%` APE). Fixing both terms independently — (a) `write_through_min_hits = 0` for SGLang `write_through`, (b) page-level LRU eviction rather than whole-leaf eviction, (c) `PCIe Gen5 x16` `restore_link` bandwidth (`~45–50 B/ns` vs `12 B/ns` D2H/sync-Mamba), (d) `branching_checkpoint_depth` on hybrid-SSM radix splits, and (e) the `~+30 ms` L1-hit base overhead + steeper context slope — is required before claiming quantitative L2-restore calibration.

---

## 5. Rerun & Verification Commands

```powershell
# Verify immutable freeze & dual-backend SimPy parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v041_longctx_eviction_study --verify

# Re-score archived RTX 5090 D live observations
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v041_longctx_eviction_study --score
```

## 6. Unverified Items & Limitations
- **`n = 1` rep per scenario:** Run-to-run jitter (e.g., `a1/A0_revisit = 149.47 ms` vs `a2/A0_revisit = 143.10 ms` = `6.37 ms`) limits sub-`10 ms` restore-delta precision.
- **No direct NVTX / `cudaMemcpy` H2D or D2H trace** during `load_back` or `write_through`, so `~46–47 GB/s` and `~6.4 GB/s` are inferred from TTFT differences against L1-resident controls.
- **Default `INFO` logging** did not emit per-request evicted/restored token counts or HiCache transfer durations; exact `l2_restore_tokens` and `evicted_tokens` remain unlogged (`0` placeholders in JSONL).
- **WSL2 ephemeral `/tmp`:** `/tmp/v041_eviction/` was cleared on WSL shutdown after the run completed; raw per-request stdout lines are preserved verbatim in the archived JSONL and telemetry JSON.
