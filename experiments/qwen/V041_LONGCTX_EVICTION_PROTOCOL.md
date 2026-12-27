# v0.4.1 · Prospective Multi-Session Long-Context KV/SSM/Radix Eviction Study Protocol (`v041-longctx-eviction`)

**FROZEN — pure-CPU pre-reveal forecast awaiting live RTX 5090 D WSL2 SGLang measurement (`v041-longctx-eviction`).**

This protocol pre-registers falsifiable, competing-hypothesis predictions for multi-session KV overflow, hybrid Gated DeltaNet / Mamba SSM slot eviction, and hierarchical forking prefix-tree leaf eviction on `Qwen4-35B-A3B-NVFP4` + `DFlash2 block-8` (`/opt/qwen4/run_qwen4.sh` untouched, read-only reference). Zero GPU/SSH runs, zero post-hoc tuning, and zero modifications to any prior frozen study (`v04_longctx_agent_*`, `v03b_*`, `d3_*`, `v3_burst.json`, `v04_strata_*`).

---

## 1. First-Principles Derived Target Stack (InfraRig `v0.4.1`, base commit `109a68c`)

All cache geometry and payload sizes are derived natively from `ModelArch`, `derive_layer_params()`, `QuantPolicy`, and `ModelArch.effective_kv_page_size(16)`:

| Parameter | Derived / Configured Value | Source |
|---|---|---|
| Base / effective KV page size | `16` → **`64` tok/page** | `ModelArch.effective_kv_page_size(16)` (`indexer_compress_ratio = 4`) |
| Main KV (`10` QSA layers, `fp4_e4m3_block16`) | **`5,760` B/tok** | `derive_layer_params()["summary"]["kv_bytes_per_token"]` |
| QSA indexer KV (`10` layers, `fp8_e4m3`, stride `4`) | **`320` B/tok** | `derive_layer_params()["summary"]["indexer_kv_bytes_per_token"]` |
| Total KV payload per token | **`6,080` B/tok** | `5,760 + 320` (`389,120` B/page of `64` tok) |
| SSM auxiliary state (`30` GDN layers, BF16) | **`31,457,280` B (`30.0 MiB`)** | `derive_layer_params()["summary"]["linear_state_bytes_per_seq"]` |
| GPU L1 KV pool (`l1_pool`) | **`8,192` pages (`524,288` tok)** | `/opt/qwen4/run_qwen4.sh` (`--max-total-tokens 524288`) |
| Host L2 HiCache pool (`l2_pool`) | **`18,455` pages (`1,181,120` tok)** | Prior startup log (`6.80 GB` host KV pool) |
| GPU Mamba/GDN state slots (`mamba_pool`) | **`11` slots** | `max_mamba_cache_size = 11` |
| Chunked prefill / admission | `chunk = 2,048`, `max_num_seqs = 1`, `allow_mixed_batch = False` | `spec_serving_batcher@1` |
| Host backpressure | `command_ring_buffer@1` (`D = 4`, `sync_blocking = True`, Vidur host constants) | Legacy `15 ms` black-box launch removed |
| Speculative decode | `DFlash2 block-8`, `H_mid_accept` (`E[accept] = 2.5000`) | `v03b_multi_opt_study.MID_SPEC_WEIGHTS` |
| QSA indexer Top-K term | `gqa_attention_op@1` with `topk_select_budget = 2,048` | New `v0.4.1` term on `forward/attn_indexer` |
| PCIe `restore_link` & `evict_link` sweep | **`[10, 12, 24]` B/ns** (central **`12` B/ns**) | No-prior physical PCIe envelope; `restore_overhead_ns = 5,000`, `evict_overhead_ns = 0` |
| Request dispatch | Sequential, `30 s` inter-session gap (strict non-overlap asserted), `temperature = 0` | Server-side TTFT from `sched.arrive` |

> **Note on shared `pcie_h2d` binding:** `forward/ple_h2d` (`4,096 B/tok` per step) binds to the same physical `pcie_h2d` link as HiCache L2→L1 restores, so sweeping `pcie_h2d` across `[10, 12, 24]` B/ns shifts both L2 restore time and `ple_h2d` prefill transfer (e.g. `133,120 × 4,096 B × (1/12 − 1/24) = 22.71 ms`).

> **Top-K selection ablation (`topk_select_budget = 2,048` vs `0`):** At `131,072` cold tokens, `attn_indexer` prefill rises from `104.97 ms` to `107.23 ms` (**`+2.26 ms` / `+2.16%`**); at `245,760` cold tokens, from `369.02 ms` to `376.96 ms` (**`+7.94 ms` / `+2.15%`**).

---

## 2. Three Unseen Multi-Session Eviction Scenarios (All Prompts `% 64 == 0`)

### Scenario A — `evict_a_l1_kv_overflow` (L1 KV Pool Overflow & L2 HiCache Restore)
- **Sub-scenario `a1_onehit_evict`:** Sequential `A0, A1, A2, A3, A4` (`5 × 131,072` tok, `output = 32`; total `655,360 > 524,288` evicts `A0` from L1) → `A0_revisit` (`133,120` tok, `output = 32`).
- **Sub-scenario `a2_twohit_l2_restore`:** `A0` (`131,072`, `out = 32`) → `A0_touch` (`131,136`, `out = 16`, triggering `write_through_min_hits = 1` async L1→L2 backup) → `A1..A4` (`4 × 131,072`, `out = 32`) → `A0_revisit` (`133,120`, `out = 32`) → `A4_control` (`133,120`, `out = 32`, resident in L1).
- **Competing hypotheses on `radix_prefix_cache@1`:**
  - `H_wt_min1`: `write_policy = "write_through"`, `write_through_min_hits = 1`, `write_through_async = True`.
  - `H_wb_all`: `write_policy = "write_back"`.

### Scenario B — `evict_b_mamba_state_slots` (SSM State Pool Evicts Before KV Fills)
- Sequential `B0..B12` (`13 × 32,768` tok, `output = 32`; total KV `425,984 < 524,288` → **0 KV eviction**, but `13 > 11` Mamba slots!) → `B0_revisit` (`34,816` tok, `output = 32`) → `B12_control` (`34,816` tok, `output = 32`).
- **Competing hypotheses on `radix_prefix_cache@1` (under `H_wt_min1`):**
  - `H_ssm_hard_evict`: `aux_state_capacity = 11` (GPU SSM slot eviction truncates `B0_revisit` to `0` cached tokens).
  - `H_ssm_host_backup`: `aux_state_capacity = 0` (`B0_revisit` retains `32,768` KV tokens in L1; reports both raw DES TTFT and analytical `+30 MiB / BW + 5 us` Host-Mamba-only H2D restore latency).

### Scenario C — `evict_c_forking_prefix_tree` (Shared `128K` Root + 4 Forked `+112K` Branches)
- Shared root `"repo#2048"` (`131,072` tok = `2,048` pages) with 4 branches `"repo#2048/f{0..3}#1792"` (`245,760` tok each, `output = 32`; total tree `589,824 > 524,288` tok) → `f0_revisit` (`247,808`, `output = 32`) → `f3_control` (`247,808`, `output = 32`).
- **Competing models:** `radix_prefix_cache@1` (`radix_H_wt_min1` vs `radix_H_wb_all`) against legacy flat-key `prefix_cache@1` baseline (`flat_prefix_cache`).

---

## 3. Frozen Central Point Forecasts (`PCIe = 12 B/ns`) & No-Prior Envelopes (`[10, 12, 24] B/ns`)

*(Deterministic physical-domain sweeps, **NOT** calibrated probability intervals.)*

| Scenario / Hypothesis | Target | Cached (tok) | Hit Ratio | TTFT `12 B/ns` (ms) | PCIe `[10, 12, 24]` Env (ms) | TPOT (ms) | Cache Events (`l1h / l2r / ev1 / wt / wb / aux_ev`) |
|---|---|---:|---:|---:|---:|---:|---|
| `a1_onehit_evict` / `H_wt_min1` | `A0_revisit` | `0` | `0.0%` | **`5,844.30`** | `[5,821.58, 5,853.38]` | `3.881` | `0 / 0 / 3 / 0 / 0 / 0` |
| `a1_onehit_evict` / `H_wb_all` | `A0_revisit` | `131,072` | `98.5%` | **`160.67`** | `[125.81, 174.62]` | `3.881` | `0 / 1 / 3 / 0 / 3 / 0` |
| `a2_twohit_l2_restore` / `H_wt_min1` | `A0_revisit` | `131,072` | `98.5%` | **`160.71`** | `[125.83, 174.62]` | `3.881` | `2 / 1 / 3 / 2 / 0 / 0` |
| `a2_twohit_l2_restore` / `H_wt_min1` | `A4_control` | `131,072` | `98.5%` | `91.64` | `[91.29, 91.78]` | `3.050` | *(L1 resident control)* |
| `a2_twohit_l2_restore` / `H_wb_all` | `A0_revisit` | `131,136` | `98.5%` | **`158.42`** | `[123.55, 172.37]` | `3.881` | `2 / 1 / 3 / 0 / 3 / 0` |
| `evict_b_mamba_state_slots` / `H_ssm_hard_evict` | `B0_revisit` | `0` | `0.0%` | **`1,504.73`** | `[1,498.79, 1,507.11]` | `3.593` | `1 / 0 / 0 / 1 / 0 / 3` |
| `evict_b_mamba_state_slots` / `H_ssm_hard_evict` | `B12_control` | `32,768` | `94.1%` | `89.12` | `[88.78, 89.26]` | `3.593` | *(SSM resident control)* |
| `evict_b_mamba_state_slots` / `H_ssm_host_backup` | `B0_revisit` | `32,768` | `94.1%` | `89.12` (`91.75`*) | `[90.09, 92.42]`* | `3.593` | `2 / 0 / 0 / 2 / 0 / 0` |
| `evict_c_forking_prefix_tree` / `radix_H_wt_min1` | `f0_revisit` | **`131,072`** | **`52.9%`** | **`5,306.92`** | `[5,286.99, 5,314.89]` | `3.895` | `5 / 0 / 2 / 2 / 0 / 0` |
| `evict_c_forking_prefix_tree` / `radix_H_wb_all` | `f0_revisit` | **`245,760`** | **`99.2%`** | **`155.30`** | `[124.59, 167.59]` | `3.895` | `4 / 1 / 3 / 0 / 3 / 0` |
| `evict_c_forking_prefix_tree` / `flat_prefix_cache` | `f0_revisit` | **`0`** | **`0.0%`** | **`11,059.58`** | `[11,059.58, 11,059.58]` | `3.895` | `1 / 0 / 3 / 0 / 0 / 0` |
| `evict_c_forking_prefix_tree` / *(all 3)* | `f3_control` | `245,760` | `99.2%` | `94.57` | `[94.22, 94.71]` | `3.339` | *(L1 resident control)* |

*\*Analytical Host-Mamba-only H2D restore addendum: `31,457,280 B / BW + 5,000 ns` (`+3.151 / +2.626 / +1.316 ms` at `10 / 12 / 24 B/ns`).*

### Key Discriminating Contrasts (`PCIe = 12 B/ns`)
- **HiCache admission (`a1_onehit_evict/A0_revisit`):** `H_wt_min1` (`5,844.30 ms`, `0` cached) vs `H_wb_all` (`160.67 ms`, `131,072` cached) → **`36.37×` TTFT separation**.
- **L2 restore overhead (`a2_twohit_l2_restore`):** `A0_revisit` (`160.71 ms` / `158.42 ms`) vs L1-resident `A4_control` (`91.64 ms`) → **`+69.07 ms` / `+66.78 ms`**.
- **Hybrid SSM eviction (`evict_b_mamba_state_slots`):** `H_ssm_hard_evict` (`1,504.73 ms`, `0` cached) vs `B12_control` (`89.12 ms`, `32,768` cached) → **`16.88×` TTFT separation**; `H_ssm_host_backup` predicts `91.75 ms` (w/ `+30 MiB` H2D).
- **Prefix tree vs flat cache (`evict_c_forking_prefix_tree/f0_revisit`):** `radix_H_wb_all` (`155.30 ms`, `99.2%`) vs `radix_H_wt_min1` (`5,306.92 ms`, `52.9%`) vs `flat_prefix_cache` (`11,059.58 ms`, `0.0%`).

---

## 4. Pre-Registered Falsification Rules (`--score`)

1. **HiCache admission (`a1_onehit_evict/A0_revisit`, cross-checked on `a2_twohit_l2_restore/A0_revisit`):**
   - `cached_tokens >= 65,536` AND `TTFT < 1,000 ms` → supports **`H_wb_all`**.
   - `cached_tokens < 16,384` AND `TTFT > 2,000 ms` → supports **`H_wt_min1`**.
   - Otherwise → `inconclusive`.
2. **SSM slot eviction (`evict_b_mamba_state_slots/B0_revisit`, controlled by `B12_control`):**
   - `cached_tokens >= 16,384` AND `TTFT < 500 ms` → supports **`H_ssm_host_backup`**.
   - `cached_tokens < 4,096` AND `TTFT > 800 ms` → supports **`H_ssm_hard_evict`**.
   - Otherwise → `inconclusive`.
3. **Radix tree vs flat prefix cache (`evict_c_forking_prefix_tree/f0_revisit`, controlled by `f3_control`):**
   - `cached_tokens >= 196,608` AND `TTFT < 1,000 ms` → supports **`radix_H_wb_all`**.
   - `98,304 <= cached_tokens < 196,608` → supports **`radix_H_wt_min1`**.
   - `cached_tokens < 16,384` → supports **`flat_prefix_cache`**.
   - Otherwise → `inconclusive`.

---

## 5. Honest Model Simplifications & Notes

- **`a2_twohit_l2_restore` (`H_wt_min1`) `node_meta` upgrade:** `A0_touch` (`131,136` tok = `2,049` pages) triggers async `write_through` of `A0` (`2,048` pages) on hit and upgrades shared `node_meta` to `2,049` pages upon completion. On later L2 restore, `radix_prefix_cache@1` bills `2,049` pages + `30 MiB` (`828,764,160 B`, `+0.032 ms` at `12 B/ns`) while returning `2,048` L2-resident pages (`131,072` tok).
- **`evict_b_mamba_state_slots` (`H_ssm_host_backup`) H2D addendum:** Because KV pages remain in GPU L1, `radix_prefix_cache@1` emits a `0-ns` L1 hit (`89.12 ms`) without triggering L2 KV restore; the protocol explicitly tracks the `+30 MiB` Host-Mamba-only H2D restore addendum (`+2.626 ms` central → `91.75 ms`).
- **Server-side TTFT convention:** Excludes client HTTP JSON `input_ids` parsing overhead (`~95 ns/tok` observed in `v04-longctx-agent`).
- **No concurrent batching:** Sequential `30 s` spacing ensures each request completes before the next arrives (asserted in DES).

---

## 6. Verification & Post-Reveal Scoring CLI

```powershell
# Freeze & verify BEFORE live GPU reveal (pure CPU)
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v041_longctx_eviction_study --freeze
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v041_longctx_eviction_study --verify

# Score live RTX 5090 D JSONL AFTER reveal
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v041_longctx_eviction_study --score
```

`--score` reads `experiments/qwen/data/v041_longctx_eviction_observed.jsonl` (each line a JSON object with `scenario_id`, `request_id`, `prompt_tokens`, `cached_tokens`, `ttft_ms`, `tpot_ms`, `total_ms`, and optional `l2_restore_tokens` / `evicted_tokens`).
