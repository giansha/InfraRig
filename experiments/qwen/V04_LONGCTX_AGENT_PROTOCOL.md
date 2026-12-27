# v0.4 · Prospective 8K–512K Long-Context Coding Agent Study Protocol (`v04-longctx-agent`)

**FROZEN — pure-CPU pre-reveal forecast awaiting live RTX 5090 D WSL2 SGLang measurement (`v04-longctx-agent`).**

This protocol pre-registers an honest audit of InfraRig's **current** `Qwen4-35B-A3B-NVFP4` simulation model across `8K → 502K` single-sequence interactive Coding Agent turns on RTX 5090 D (`WSL2 SGLang`, matching `/opt/qwen4/run_qwen4.sh` untouched). Zero post-hoc tuning, zero GPU runs, and zero modifications to any prior frozen study (`v03b_*`, `d3_*`, `v3_burst.json`, `v04_strata_*`).

---

## 1. Eight Real Coding-Agent Cases (Single-Sequence, `output = 128`, `temperature = 0`)

Server flags mirrored from `/opt/qwen4/run_qwen4.sh` (`SHA-256: 63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`):
- `--context-length 524288`, `--max-total-tokens 524288`, `--chunked-prefill-size 2048`
- `--mem-fraction-static 0.92`, `--enable-hierarchical-cache`, `kv_cache_dtype = fp4_e4m3_block16`, `qsa_indexer_dtype = fp8_e4m3`
- `--speculative-algorithm DFLASH`, `--speculative-dflash-block-size 8` (`spec_draft_tokens = 7`, `spec_draft_steps = 1`)
- `max_mamba_cache_size = 11`, `mamba_ssm_dtype = bfloat16`, `page_size = 16` (`kv_pool = 32,768` pages = `524,288` tokens)

| `case_id` | Kind | `prompt_tokens` | `cached_tokens` | `new_prefill` | `output_tokens` | Prefill Chunks (`2048`) |
|---|---|---:|---:|---:|---:|---:|
| `agent_8k_cold` | cold | 8,192 | 0 | 8,192 | 128 | 4 |
| `agent_32k_cold` | cold | 32,768 | 0 | 32,768 | 128 | 16 |
| `agent_128k_cold` | cold | 131,072 | 0 | 131,072 | 128 | 64 |
| `agent_256k_cold` | cold | 262,144 | 0 | 262,144 | 128 | 128 |
| `agent_500k_cold` | cold | 500,000 | 0 | 500,000 | 128 | 245 |
| `agent_128k_turn2_hit` | Turn-2 hit | 133,120 | 131,072 | 2,048 | 128 | 1 |
| `agent_256k_turn2_hit` | Turn-2 hit | 264,192 | 262,144 | 2,048 | 128 | 1 |
| `agent_500k_turn2_hit` | Turn-2 hit | 502,048 | 500,000 | 2,048 | 128 | 1 |

---

## 2. Canonical Simulation Model & Honest Audit Findings

Reuses the exact untouched 10-operator `forward/*` chain and `draft/*` DFlash2 subsystem from [v3_burst.json](data/v3_burst.json), wrapped in the canonical `v0.3B` host-backpressure topology ([host_backpressure.py](host_backpressure.py), [v03b_multi_opt_study.py](v03b_multi_opt_study.py)):
- `command_ring_buffer@1`: `D = 4`, `sync_blocking = True`, `segments_per_prefill = 1`, `segments_per_decode = 1`, Vidur host constants verbatim (`sched_fixed = 1.4 ms`, `sched_per_seq = 0.1 ms`, `prep_fixed = 0.3 ms`, `prep_per_seq = 0.1 ms`, `post_fixed = 0.2 ms`, `post_per_seq = 0.05 ms`, `kernels_per_step = 242`, `eager_per_kernel = 5 us`, `graph_replay = 2 us`, `graph_max_seqs = 2`, `graph_prefill = False`). Legacy `forward/launch` (`prefill_fixed_host_ns = 15 ms`) is **removed** (zero double counting).
- `prefix_cache@1` (`page_size = 16`, `kv_pool = 32,768` pages) + `spec_serving_batcher@1` (`chunk = 2048`, `max_num_seqs = 1`, `allow_mixed_batch = False`, `policy = "prefill_first"`, `cache_prefix_write = "on_complete"`).
  - For single-sequence turns up to `502,176 <= 524,288` tokens, L1 `kv_pool` never evicts, so `prefix_cache@1` produces identical hits to L1+L2 `tiered_cache@1` HiCache.
  - Turn-2 cases execute a genuine 2-turn DES run in the same `Model`: Turn-1 `r0` uses `max_new_tokens = 1` strictly so `(P + 1) // 16 == P // 16` populates **exact** `P` cached tokens (`131,072` / `262,144` / `500,000`); Turn-2 `r1` arrives at `ceil(t_r0_done) + 1 ns` sharing `prefix_key` and computes **exact** `2,048` new prefill tokens.

### Four Explicit Model Audit Findings
1. **`tile_union_factor` does NOT affect `forward/attn_indexer`:** In `v3_burst.json`, `forward/attn_indexer` has `kv_budget = 0` (`kv_stride = 4`, `include_pv = false`), so `gqa_attention_op@1` leaves `attn_indexer` invariant under `tile_union_factor in {1, 2, 4}`. Instead, `tile_union_factor` scales the 10 QSA full-attention layers (`forward/gqa`, `kv_budget = 2048`).
2. **`forward/attn_indexer` $O(L^2)$ crossover overtakes `gqa_attention` at `500K` Turn-2:** `attn_indexer` grows from `0.12%` of TTFT (`0.410 ms`) at `agent_8k_cold` to `6.65%` (`1,527.45 ms`) at `agent_500k_cold`, and on `agent_500k_turn2_hit` (`2,048` new tokens against `500,000` cached) `attn_indexer` (`12.539 ms`, `12.51%`) is **1.91×** larger than `gqa_attention` (`6.560 ms`, `6.54%`).
3. **M2a WDDM spill predicts `f_spill = 0` at `chunk = 2048, mt = 524,288, alpha = 0.90`:** Linear extrapolation from M2a `4096/8192` telemetry gives `R_peak(2048) = 28,776 MiB < V_cap = 29,346.30 MiB`. However, `v0.3B` measured idle VRAM after load at `mt = 524,288, cap = 2` was `29,645 MiB` (`+299 MiB` above `0.90`). The primary frozen model keeps `f_spill = 0`; the live-idle-anchored check (`f_spill = 0.6728`) is stored strictly as read-only sensitivity context.
4. **Static VRAM gap (`estimate_memory_budget()` vs `v0.3B` measured idle):** `estimate_memory_budget()` + `DraftMemorySpec` yields `24,938.40 MiB` at `524,288` tokens (`+160.00 MiB` compressed `fp8_e4m3` indexer K-cache = `25,098.40 MiB`), excluding embeddings, CUDA graphs, draft workspace, and allocator fragmentation (`~4.5 GiB` gap vs measured `29,645 MiB` idle).

---

## 3. Frozen Central Point Forecast (`H_mid_accept`, `E[accept] = 2.50`, `tu = 1`, `spill = off`)

| `case_id` | TTFT (ms) | TPOT (ms) | Total (ms) | Prefill tok/s | `attn_indexer` (% TTFT) | `gqa_attention` (% TTFT) | `linear_attn_proj` (% TTFT) | `grouped_moe` (% TTFT) | L1 Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `agent_8k_cold` | 348.05 | 3.369 | 775.97 | 23,536.8 | 0.12% | 6.60% | 45.24% | 19.19% | 0 |
| `agent_32k_cold` | 1,406.96 | 3.372 | 1,835.17 | 23,290.0 | 0.47% | 7.23% | 44.76% | 18.99% | 0 |
| `agent_128k_cold` | 5,716.40 | 3.381 | 6,145.78 | 22,929.1 | 1.84% | 7.29% | 44.07% | 18.70% | 0 |
| `agent_256k_cold` | 11,646.00 | 3.393 | 12,076.94 | 22,509.4 | 3.60% | 7.18% | 43.26% | 18.36% | 0 |
| `agent_500k_cold` | 22,958.54 | 3.416 | 23,392.31 | 21,778.4 | 6.65% | 6.96% | 41.86% | 17.82% | 0 |
| `agent_128k_turn2_hit` | 91.04 | 3.111 | 486.09 | 22,496.7 | 3.63% | 7.21% | 43.24% | 18.35% | 1 |
| `agent_256k_turn2_hit` | 94.32 | 3.122 | 490.81 | 21,714.3 | 6.98% | 6.96% | 41.73% | 17.71% | 1 |
| `agent_500k_turn2_hit` | 100.27 | 3.143 | 499.37 | 20,425.2 | **12.51%** | 6.54% | 39.26% | 16.66% | 1 |

- **QSA scaling slope `TTFT(500K) / TTFT(8K)`:** `65.9632×` (`1.0807×` per token over linear scaling).
- **Predicted prefix-cache TTFT speedup (`cold / turn2_hit`):** `128K = 62.79×`, `256K = 123.48×`, `500K = 228.97×`.
- **Stage additivity:** `unaccounted_ms = 0.0` across all 8 cases.
- **Note on `r0` vs `r1` TPOT (`3.381` vs `3.111 ms`):** `spec_serving_batcher@1` hashes `(seed, req_id, decode_step)`, yielding deterministic `spec_accept_mean_actual = 2.5400` on `r0` (cold) vs `2.7609` on `r1` (Turn-2 hit) for `H_mid_accept`.

---

## 4. Acceptance Hypotheses & No-Prior Sensitivity Envelopes

All envelopes are deterministic physical-domain sweeps (**NOT** probability intervals):
- **Acceptance hypotheses (`v03b_multi_opt_study.py`):** `H_low_accept` (`E[acc] = 1.2000`), `H_mid_accept` (`H_central`, `E[acc] = 2.5000`), `H_high_accept` (`E[acc] = 5.4424`).
- **Truncated-geometric acceptance sweep:** `dflash_accept_mean` in `[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]` (`spec_accept_distribution(draft_tokens=7, ...)`).
- **Block-sparse tile-union sweep:** `qsa_tile_union_factor` in `[1, 2, 4]` on `forward/gqa`.
- **WDDM spill sweep (`alpha = 0.90`):** `False` vs `True` (identical zero spill under M2a linear extrapolation at `chunk = 2048`).

Full per-case envelopes, operator breakdowns, and `SimPyScheduler` parity proof are stored verbatim in [v04_longctx_agent_frozen.json](v04_longctx_agent_frozen.json).

---

## 5. Full-Stack VRAM Budget (`estimate_memory_budget()` + `DraftMemorySpec`, `mem_fraction_static = 0.92`)

| KV Tokens | Weights (MiB) | FP4 Main KV (MiB) | 11× GDN State (MiB) | DFlash2 Lower Bound (MiB) | `estimate_memory_budget` Total (MiB) | QSA FP8 Indexer `s=4` / `s=1` (MiB) | Headroom vs `29,998.44 MiB` (incl. `s=4`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 20,942.50 | 45.00 | 330.00 | 785.90 | 22,103.40 | 2.50 / 10.00 | +7,892.54 MiB |
| 32,768 | 20,942.50 | 180.00 | 330.00 | 785.90 | 22,238.40 | 10.00 / 40.00 | +7,750.04 MiB |
| 131,072 | 20,942.50 | 720.00 | 330.00 | 785.90 | 22,778.40 | 40.00 / 160.00 | +7,180.04 MiB |
| 262,144 | 20,942.50 | 1,440.00 | 330.00 | 785.90 | 23,498.40 | 80.00 / 320.00 | +6,420.04 MiB |
| 500,000 | 20,942.50 | 2,746.58 | 330.00 | 785.90 | 24,804.98 | 152.59 / 610.35 | +5,040.87 MiB |
| 524,288 | 20,942.50 | 2,880.00 | 330.00 | 785.90 | 24,938.40 | 160.00 / 640.00 | +4,900.04 MiB |

---

## 6. Verification & Post-Reveal Scoring CLI

```powershell
# Freeze & verify BEFORE live GPU run (pure CPU)
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v04_longctx_agent_study --freeze
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v04_longctx_agent_study --verify

# Score live RTX 5090 D JSONL AFTER live run
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v04_longctx_agent_study --score
```

`--score` reads `experiments/qwen/data/v04_longctx_agent_observed.jsonl` and reports per-case TTFT/TPOT/Total APE across `H_low/H_mid/H_high`, Prefill & Decode `tok/s` (Sim vs Real), Prefix-Cache TTFT speedup (`128K/256K/500K`), QSA scaling slope `TTFT(500K)/TTFT(8K)`, no-prior envelope coverage, and dominant stage gap attribution.
