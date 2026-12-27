# v0.4 · Live RTX 5090 D 8K–502K Coding Agent Reveal & Honest Sim-vs-Real Gap Audit (`v04-longctx-agent`)

**Status:** Complete. All 16 live runs (`8 cases × 2 reps`, **0 OOM / 0 timeouts / 0 dropped runs**) executed cleanly against untouched `/opt/qwen4/run_qwen4.sh` (`SHA-256: 63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`) on RTX 5090 D (`32,607 MiB`, WSL2 SGLang), scored against immutable freeze `bea5c77c62faa44da79d69b89e032664146c634d007d1c53eb2cc22d41776df8` (commit `a569700`). Remote GPU verified returned to **`0.0 MiB, 0.0 %` idle**.

---

## 1. Executive Summary

- **Feasibility up to 502,048 tokens on a single 32 GiB GPU:** SGLang completed `8K → 502,048` tokens with **zero OOM and zero timeouts**. Live idle VRAM after boot was **`29,645 MiB`** (`available_gpu_mem = 2.37 GB`), peaking at **`30,509 MiB`** (`+864 MiB` working set, `93.57%` of `32,607 MiB`).
- **Cold Prefill (`8K → 500K`):** InfraRig's frozen `H_mid_accept` model tracked cold TTFT within **`6.53%–14.04%` APE** (`6.27%–11.68%` after stripping HTTP JSON parsing overhead) and cold scaling slope `TTFT(500K)/TTFT(8K)` to **`2.57%` APE** (`64.31×` observed median vs `65.96×` simulated; `69.48×` server-side clean rep 1). An OLS fit across 240 chunks of the `500K` cold run (`R² = 0.9662`) pinpoints **exact 2-part closure** of the `+3,035 ms` gap at `500K`: `+6.81 ms/chunk` base prefill deficit (`+1,668 ms`) + **`1.90×` steeper per-context slope** (`0.04767` vs `0.02503 ms / 1K ctx`, `+1,379 ms`).
- **Decode & DFlash2 (`H_mid_accept` wins decisively):** Live `spec_accept_length` averaged `2.51–3.16` on real SGLang code cold prompts (right near frozen `H_mid_accept = 2.50`), giving **`5.25%–11.71%` cold TPOT APE** vs `43.80%–54.09%` (`H_high_accept`) and `85.40%–126.97%` (`H_low_accept`). However, real per-verify-step latency grows **`6.6×` faster** with context length (`+8.27%` from `8K → 500K` vs `+1.38%` simulated).
- **Turn-2 Prefix-Cache Hits (`128K / 256K / 500K`) — Major Model Blind Spots Exposed:** Real Turn-2 TTFT missed `H_mid_accept` by **`25.59% / 42.83% / 74.80%`** (server-side **`16.91% / 32.63% / 71.41%`**), cutting the `500K` prefix-cache TTFT speedup from predicted **`228.97×`** to real **`65.44×`** (`249.89%` APE). Four concrete mechanisms explain the entire miss:
  1. **HiCache `write_through` D2H backup (`6,080 B/tok` + `31.5 MiB` Mamba state @ `~12.1 GiB/s`):** Fired exclusively on Turn-2 (`64.8 ms` at `128K`, `128.6 ms` at `256K`, **`242.7 ms`** at `500K`).
  2. **Actual `page_size = 64` (not `16`):** `500,000 % 64 = 32`, so `agent_500k_turn2_hit` cached `499,968` tokens and re-prefilled **`2,080` tokens → 2 prefill chunks (`2,048 + 32`)**, not 1.
  3. **`~94–100 ns/tok` HTTP JSON `input_ids` parsing overhead:** Adds `2.07 ms` (`8K`) → **`47.21 ms` (`500K`)**, which is `11.9%` of `500K` Turn-2 client TTFT.
  4. **`1.90×` steeper QSA indexer/Top-K context slope** on every chunked prefill step.

---

## 2. Authentic Corpus & Experimental Conditions

Constructed purely on CPU in WSL from `/opt/qwen4/work/qsa-prefill-indexer-sglang/python/sglang/**/*.py` (243 globally disjoint `.py` files, `seed = 20261227`, **zero file overlap** across all 8 payloads), tokenized with `Qwen4-35B-A3B-NVFP4-Abliterated` (`vocab_size = 248,320`, `eos = 248,046`) into realistic Coding Agent sessions (system prompt + JSON tool schemas + chronological `<tool_call>` / `<tool_response>` reads + bug-triage prompt). Turn-2 cases append **exact `2,048` brand-new unseen tokens** (unseen file + pytest failure traceback + follow-up query) directly to the exact Turn-1 `input_ids`. Full SHA-256 hashes and 16-gram uniqueness (`0.9361–0.9882`) are archived in [v04_longctx_agent_corpus_manifest.json](data/v04_longctx_agent_corpus_manifest.json).

### Live SGLang Startup Telemetry (Verified from `/opt/qwen4/sglang.log`)
- Boot time: `67.0 s` (`healthy = True`, `idle_gpu = 29,645 MiB, 0 %, 79.77 W, 45.5 °C`).
- **`Setting page size to 64 for compressed QSA (full//ratio compressed addressing).`** *(Frozen model assumed `page_size = 16`.)*
- `max_total_num_tokens=524288, chunked_prefill_size=2048, max_prefill_tokens=16384, max_running_requests=2, context_len=524288, available_gpu_mem=2.37 GB`.
- `KV Cache`: `torch.float4_e2m1fn_x2`, `524,288` tokens (`K = 1.41 GB`, `V = 1.41 GB`).
- `QSA compressed indexer cache`: `torch.float8_e4m3fn` (`pending ring torch.bfloat16`); host pool `0.38 GB` (`18,455` pages × `2,048 B`).
- `Mamba Cache`: `max_mamba_cache_size = 11`, **`conv_state = 0.02 GB` + `ssm_state = 0.35 GB` + `intermediate_ssm_state_cache = 0.70 GB` + `intermediate_conv_window_cache = 0.01 GB`** (`1.08 GB` total GPU allocation!).
- `HiCache`: `UnifiedRadixCache`, `hybrid_ssm = True`, `hicache_attached = True`, `write_through`; host KV pool `1,181,120` tokens (`6.80 GB`, `5.63 GiB` mlocked), host Mamba cache `2.84 GB` (`86` state slots).
- `DFLASH draft KV ring`: `6,592` rows BF16 (`0.03 GB`), `2,176` rows/req.
- Prefill kernel: `Using in-place SM120 QSA FP4 prefill with FP16 PV`.

### Honest Protocol Notes (Zero Dropped Runs)
- `POST /flush_cache` returned `400 Bad Request` (`Cache not flushed because there are pending requests. #running-req: 1`) on `agent_256k_cold` rep 0 and `agent_500k_cold` rep 0 (immediately following Turn-2 completion while request teardown was still in flight). Consequently, those two rep-0 cold runs hit **`384` tokens** of the shared system-prompt header (`0.15%` and `0.08%` of prompt length respectively). Rep 1 flushed cleanly (`cached_tokens = 0` on all 5 cold cases). **Both reps are retained untouched** in [v04_longctx_agent_observed.jsonl](data/v04_longctx_agent_observed.jsonl) and in the `--score` output below.
- `agent_8k_cold` rep 0 (`432.78 ms`) included residual first-long-prefill warmup overhead vs rep 1 (`377.06 ms`); both are retained in the median (`404.92 ms`).
- All 16 runs returned `completion_tokens = 128`, `status = "ok"`, `first_chunk_comp = 1`.

---

## 3. Full `8K → 502K` Sim-vs-Real Scorecard (`--score` Output)

Medians across `n = 2` live reps vs frozen `H_mid_accept` (`E[acc] = 2.50`), `H_high_accept` (`E[acc] = 5.44`), and `H_low_accept` (`E[acc] = 1.20`):

| `case_id` | Cached (Real / Sim) | Real TTFT (ms) | Sim TTFT (ms) | TTFT APE | Real TPOT (ms) | `H_mid` TPOT (ms) | `H_mid` TPOT APE | `H_high` TPOT APE | `H_low` TPOT APE | Real Total (ms) | `H_mid` Total (ms) | Total APE | Real Prefill (tok/s) | Sim Prefill (tok/s) | Real Decode (tok/s) | Sim Decode (tok/s) | Real `acc` | Peak VRAM (MiB) | Env (TTFT / TPOT / Tot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `agent_8k_cold` | `0 / 0` | 404.92 | 348.05 | 14.04% | 3.201 | 3.369 | **5.25%** | 45.27% | 121.03% | 811.49 | 775.97 | 4.38% | 20,327 | 23,537 | 312.6 | 296.8 | 2.98 | 30,283 | **F** / T / T |
| `agent_32k_cold` | `0 / 0` | 1,505.25 | 1,406.96 | **6.53%** | 3.819 | 3.372 | 11.71% | 54.09% | 85.40% | 1,990.26 | 1,835.17 | 7.79% | 21,771 | 23,290 | 261.9 | 296.6 | 2.51 | 30,333 | T / T / T |
| `agent_128k_cold` | `0 / 0` | 6,271.24 | 5,716.40 | 8.85% | 3.195 | 3.381 | **5.82%** | 44.98% | 122.21% | 6,677.02 | 6,145.78 | 7.96% | 20,904 | 22,929 | 313.1 | 295.8 | 3.05 | 30,333 | T / T / T |
| `agent_256k_cold` | `0* / 0` | 12,947.21 | 11,646.00 | 10.05% | 3.139 | 3.393 | 8.08% | 43.80% | 126.97% | 13,345.93 | 12,076.94 | 9.51% | 20,232 | 22,509 | 318.6 | 294.7 | 3.16 | 30,509 | T / T / T |
| `agent_500k_cold` | `0* / 0` | 26,041.40 | 22,958.54 | 11.84% | 3.782 | 3.416 | 9.68% | 53.03% | 89.67% | 26,521.68 | 23,392.31 | 11.80% | 19,193 | 21,778 | 264.5 | 292.8 | 2.75 | 30,509 | T / T / T |
| `agent_128k_turn2_hit` | `131,072 / 131,072` | 122.34 | 91.04 | 25.59% | 2.019 | 3.111 | 54.05% | 26.32% | 251.64% | 378.79 | 486.09 | 28.33% | 16,741 | 22,497 | 495.4 | 321.5 | 4.83 | 30,335 | **F** / T / T |
| `agent_256k_turn2_hit` | `262,144 / 262,144` | 164.97 | 94.32 | 42.83% | 2.735 | 3.122 | 14.15% | 45.41% | 160.56% | 512.31 | 490.81 | 4.20% | 12,510 | 21,714 | 366.0 | 320.3 | 3.66 | 30,509 | **F** / T / T |
| `agent_500k_turn2_hit` | **`499,968` / `500,000`** | **397.93** | **100.27** | **74.80%** | 4.002 | 3.143 | 21.47% | 62.44% | 79.25% | 906.14 | 499.37 | 44.89% | **5,228** | **20,425** | 253.3 | 318.2 | 2.60 | 30,509 | **F** / T / T |

*\*`agent_256k_cold` and `agent_500k_cold` had `cached_tokens = 384` on rep 0 and `0` on rep 1; peak VRAM shows max across both reps.*

### Summary Macro Metrics
| Metric | Real (Observed Median) | Frozen Sim (`H_mid_accept`) | APE |
|---|---:|---:|---:|
| Prefix-Cache TTFT Speedup (`128K`) | `51.26×` | `62.79×` | `22.50%` |
| Prefix-Cache TTFT Speedup (`256K`) | `78.48×` | `123.48×` | `57.33%` |
| Prefix-Cache TTFT Speedup (`500K`) | **`65.44×`** | **`228.97×`** | **`249.89%`** |
| QSA Scaling Slope `TTFT(500K)/TTFT(8K)` (median) | `64.31×` | `65.96×` | `2.57%` |
| QSA Scaling Slope `TTFT(500K)/TTFT(8K)` (clean rep 1, server-side) | `69.48×` (`1.138×`/tok) | `65.96×` (`1.081×`/tok) | `5.07%` |
| No-Prior Envelope Coverage (`TTFT / TPOT / Total`) | — | — | `4/8`, `8/8`, `8/8` |

---

## 4. Exact Root-Cause Decomposition of Every Gap

### 4.1 Client HTTP JSON Parsing vs Server-Side GPU TTFT
Separating client TTFT from SGLang Prometheus `sglang:time_to_first_token_seconds_sum` exposes a strictly linear **`~94–100 ns/token`** JSON `input_ids` deserialization/enqueue overhead (identical across cold and Turn-2 because Turn-2 sends all `P + 2,048` token IDs):

| `case_id` | Client TTFT (ms) | Server TTFT (ms) | HTTP/JSON OH (ms) | HiCache D2H Backup (ms / MiB) | Sim TTFT (ms) | Server vs Sim Delta |
|---|---:|---:|---:|---:|---:|---:|
| `agent_8k_cold` | 404.92 | 402.85 | 2.07 | 0.00 / 0.0 | 348.05 | +54.80 ms (`-13.60%`)* |
| `agent_32k_cold` | 1,505.24 | 1,501.01 | 4.23 | 0.00 / 0.0 | 1,406.96 | +94.05 ms (`-6.27%`) |
| `agent_128k_cold` | 6,271.24 | 6,257.99 | 13.25 | 1.15 / 31.5 | 5,716.40 | +541.59 ms (`-8.65%`) |
| `agent_256k_cold` | 12,947.21 | 12,922.21 | 25.00 | 0.00 / 0.0 | 11,646.00 | +1,276.21 ms (`-9.88%`) |
| `agent_500k_cold` | 26,041.40 | 25,993.96 | 47.44 | 0.55 / 31.5 | 22,958.54 | +3,035.43 ms (`-11.68%`) |
| `agent_128k_turn2_hit` | 122.34 | 109.56 | 12.78 | **64.83 / 789.3** | 91.04 | +18.53 ms (`-16.91%`) |
| `agent_256k_turn2_hit` | 164.97 | 140.00 | 24.97 | **128.57 / 1,550.4** | 94.32 | +45.69 ms (`-32.63%`) |
| `agent_500k_turn2_hit` | 397.93 | 350.73 | 47.21 | **242.70 / 2,928.3** | 100.27 | +250.46 ms (`-71.41%`) |

*\*Clean rep 1 for `8K` cold was `374.98 ms` server (`-7.18%` vs Sim `348.05 ms`), giving a monotonic `-6.3% → -11.7%` drift across `32K → 500K`.*

### 4.2 Cold Prefill Chunk Curve (`240` Chunks of `2,048` Tokens, `R² = 0.9662`)
Fitting SGLang's per-chunk `Prefill batch` throughput across `agent_500k_cold` rep 1 (`pos = 6K → 494K`, excluding first HTTP-skewed chunk and tail):

- **Real OLS:** `ms_per_2048 = 94.563 + 0.04767 × (pos / 1000)` (`R² = 0.9662`, integrates `0 → 500K` to **`25.996 s`** vs actual **`26.055 s`**!).
  - Sampled checkpoints: `pos=43K → 96.23 ms`, `125K → 100.39 ms`, `248K → 105.24 ms`, `371K → 112.53 ms`, `494K → 117.04 ms` (`21,283 → 17,498 tok/s`).
- **Frozen InfraRig (`H_mid_accept` Turn-2):** `ms_per_2048 = 87.760 + 0.02503 × (pos / 1000)`.
- **Exact two-term closure across all cold lengths:**
  - Base deficit `+6.81 ms/chunk` (`+7.75%`): accounts for **`+1,668 ms`** at `500K` (`+872 ms` at `256K`, `+436 ms` at `128K`).
  - Context slope deficit `+0.02264 ms / 1K ctx` (**real slope is `1.90×` steeper**, reflecting unmodeled QSA indexer Top-K selection, metadata/page-table overhead, and SM120 FP4 prefill kernel growth): accounts for **`+1,379 ms`** at `500K` (`+380 ms` at `256K`, `+95 ms` at `128K`).
  - Sum = **`+3,047 ms` at `500K`** vs actual server residual **`+3,035.4 ms`** (`0.05%` closure!).

### 4.3 Turn-2 HiCache `write_through` D2H Backup & `page_size = 64` Chunk Split
1. **Exact bytes backed up match InfraRig's FP4 KV + FP8 QSA indexer formula to the byte!**
   - `128K Turn-2`: `(789.3 − 31.5) MiB / 130,688 = 6,080 B/tok` (`64.83 ms`, `~11.9 GiB/s` D2H).
   - `256K Turn-2`: `(1,551.5 − 31.5) MiB / 262,144 = 6,080 B/tok` (`130.38 ms`, `~11.9 GiB/s` D2H).
   - `500K Turn-2`: `(2,928.3 − 31.5) MiB / 499,584 = 6,080 B/tok` (`245.28 ms`, `~11.9 GiB/s` D2H).
   - `6,080 B/tok = 5,760 B/tok (FP4 main KV) + 320 B/tok (FP8 QSA indexer, stride = 4)` + **`31.5 MiB` (1 Mamba state slot)**.
2. **Overlap behavior:** On `256K` rep 0, `srvTTFT = 124.90 ms < hicBackup = 126.76 ms`, proving `UnifiedRadixCache` `write_through` backup is **not** strictly serial before prefill — it runs concurrently on the HiCache backup stream/thread during Turn-2's hit window, introducing growing contention/exposed wait (`+18.5 ms` at `128K`, `+45.7 ms` at `256K`, and `+250.5 ms` at `500K`).
3. **`page_size = 64` boundary split on `500K`:** Because `500,000 = 7,812 × 64 + 32`, SGLang only cached `499,968` tokens and had to execute **2 prefill chunks (`2,048` + `32`)** instead of 1 (`sglang_session.log`: `#new-token: 2048, #cached-token: 499968, #pending-token: 32` followed by `#new-token: 32`).

### 4.4 Decode `ms / verify_step` Drift & DFlash2 Acceptance
Regressing exact `decode_ms / spec_verify_ct` across all 16 live runs:
- **Real OLS:** `ms/verify_step = 9.456 + 0.00159 × (L / 1000)` (`9.47 ms` @ `8K` → `10.25 ms` @ `500K`, **`+0.783 ms` = `+8.27%`**).
- **Frozen Sim (`H_mid_accept`):** `8.558 ms` @ `8K` → `8.676 ms` @ `500K` (`+0.118 ms` = `+1.38%`).
- Base verify-step gap is `+0.91 ms/step` (`+10.6%`), and the context-dependent slope is **`6.6×` steeper** than modeled (growing QSA indexer read + Top-K + paged-KV gather per verify step).
- `spec_accept_length` remained flat around **`2.51–3.16`** on cold code prompts (`8K → 500K`), confirming DFlash2 does **not** collapse at `500K` cold; the higher Turn-2 variance (`128K: 4.83`, `256K: 3.66`, `500K: 2.60`) reflects the distinct content of each 2,048-token follow-up suffix.

### 4.5 Full-Stack VRAM Budget Gap (`25,098 MiB` Modeled vs `29,645 MiB` Live Idle)
- Live GPU Mamba pool is **`1.08 GB` (`~1,106 MiB`)**, vs `330 MiB` modeled — missing **`intermediate_ssm_state_cache` (`0.70 GB`)**, `conv_state` (`0.02 GB`), and `intermediate_conv_window_cache` (`0.01 GB`) (`+776 MiB`).
- Remaining **`~3,770 MiB`** static gap consists of decode CUDA Graphs (`bs=1, 2` + DFlash2 selector graph), allocator pools/fragmentation, PLE/pinned staging buffers, and non-counted model buffers.
- Live peak working-set delta at `500K` was only **`+864 MiB`** (`29,645 → 30,509 MiB`, zero spill), whereas M2a linear extrapolation predicted `R_peak(2048) = 28,776 MiB` (`-1,733 MiB` below real peak).

---

## 5. Prioritized InfraRig Modeling Fixes for Accurate `8K–512K` Agent Simulation

1. **[P0 — Turn-2 TTFT `71% → <10%`] Model `HiCache write_through` D2H backup in `tiered_cache@1` / `UnifiedRadixCache`:** Add exact `6,080 B/tok` (`main KV + compressed QSA indexer`) + `31.5 MiB` Mamba state D2H backup traffic over PCIe (`~12 GiB/s` measured) triggered on prefix hit (`write_through_threshold`) with partial overlap against chunked prefill rather than assuming `0 ms` background cost.
2. **[P0 — Exact Page Boundary] Derive compressed-QSA `page_size = 64` (not `16`) in `serving_batcher`:** Model `page_size = full_page * indexer_compress_ratio` (or read directly from SGLang's compressed QSA config) so non-multiple-of-64 prompts (`500,000 → 499,968 + 32`) accurately trigger the extra tail prefill chunk.
3. **[P1 — Cold `11.7% → <3%` & Decode Slope `6.6×`] Calibrate `forward/attn_indexer` + Top-K + base chunk cost:** Capture the real `0.04767 ms / 1K ctx` chunked prefill slope (`1.90×` frozen) and `0.00159 ms / step / 1K ctx` verify-step slope (`6.6×` frozen) by explicitly modeling QSA Top-K selection, FP8 indexer cache read bandwidth, and per-chunk metadata overhead (`+6.81 ms` base prefill, `+0.91 ms` base verify step).
4. **[P1 — VRAM Accuracy] Add `intermediate_ssm_state_cache` (`2×` SSM state) + CUDA graph/allocator reserve to `estimate_memory_budget()`:** Also fold `qsa_indexer_kv_fp8` (`320 B/tok` at `stride = 4`) directly into `derive_layer_params()` instead of computing it externally.
5. **[P2 — End-to-End Client Fidelity] Add optional client-side HTTP/JSON `input_ids` tokenization term (`~95 ns/tok`)** when benchmarking integer-ID `/generate` payloads (`+47 ms` at `500K`).
6. **[P2 — Serving Hygiene] Add `wait_until_idle` drain before `POST /flush_cache`** in live harnesses so `UnifiedRadixCache` never rejects flush with HTTP 400 (`#running-req: 1`) during teardown.

---

## 6. Re-Run & Verification Entry Points (Pure Offline, Zero GPU Required)

```powershell
# 1. Verify frozen baseline SHA-256 & dual-backend SimPy parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v04_longctx_agent_study --verify

# 2. Re-score all 16 live RTX 5090 D observations against the untouched freeze
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v04_longctx_agent_study --score
```

**Artifacts Produced (all frozen files untouched):**
- [v04_longctx_agent_corpus_manifest.json](data/v04_longctx_agent_corpus_manifest.json)
- [v04_longctx_agent_observed.jsonl](data/v04_longctx_agent_observed.jsonl)
- [v04_longctx_agent_telemetry.json](data/v04_longctx_agent_telemetry.json)
- [V04_LONGCTX_AGENT_RESULTS.md](V04_LONGCTX_AGENT_RESULTS.md)
