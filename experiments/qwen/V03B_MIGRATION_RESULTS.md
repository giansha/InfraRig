# v0.3B · Prospective Cross-Model Migration Reveal Results (`v03b-migration-llama`)

**Status: 4/4 immutable exit gates PASS. Zero post-freeze edits to any frozen artifact, zero refits to the held-out matrix, zero dropped rounds, `0/99` prompt-cache leaks.**

This report records the live RTX 5090 D Windows `llama.cpp` (build 10780, commit `0df974d77`, CUDA cc 12.0) measurements for [V03B_MIGRATION_PROTOCOL.md](V03B_MIGRATION_PROTOCOL.md) against the immutable frozen forecast [v03b_migration_frozen.json](v03b_migration_frozen.json) (`frozen_envelope_sha256: d23b30b6b7ce963d70ed0c0c84c2a90e09f8db92575731d5509fb7425547450b`, frozen at commit `0dd5ac6` prior to ever loading or executing target Model B on the GPU). Measured observations, immutable frozen predictions, and post-hoc physical diagnostics are kept strictly separate below.

---

## 1. Exit-Gate Scorecard (Immutable Scorer Output)

| Gate | Criterion | Threshold | Measured Result | Verdict |
|---:|---|---|---|---|
| **1** | VRAM capacity classification (`8` configs) & feasible VRAM MAPE (`6` configs) | `8/8 (100%)` & `<= 5.0%` | **`8/8 (100%)`** (`2/2` overflow caught, `6/6` clean GPU load), feasible VRAM MAPE **`1.47%`** (`0.12%`–`2.15%`) | **PASS** |
| **2** | Migration audit + no-prior envelope coverage on Top-1 probe + non-empty surviving hypotheses (`rel_tol = 0.25`) | Audit flags OK, probe inside `[min, max]`, `all_falsified == False` | `safe -> overflow` & 3/3 `Q4_K_M` `quant_or_backend_changed` & `dense_ffn` #1 (`82.4%`); probe `596.36 ms / 1962.05 ms` inside `[392.0, 2136.8] / [1554.4, 4658.8]`; `2` live (`H_mid_high`, `H_mid_mid`), `4` falsified (`all_falsified = False`) | **PASS** |
| **3** | `K=2` shortlist observed Regret (`makespan_ms` & `mean_tpot_ms`) + decidable `makespan_ms` pairwise accuracy | Regret `<= 5.0%` & pairwise `>= 80.0%` | `makespan_ms` Regret **`0.263%`** (`['b_c131k_q4_p1', 'b_c32k_q8_p2']`), `mean_tpot_ms` Regret **`0.000%`** (`['b_c131k_q4_p1', 'b_c32k_f16_p1']`), decidable `makespan` pairwise **`8/8 (100.0%)`**, `tpot` pairwise `8/10 (80.0%)` | **PASS** |
| **4** | Post-1-probe held-out 6-config `makespan_ms` & `mean_tpot_ms` MAPE + structural/execution integrity | Both MAPEs `<= 15.0%`, `0` high `model_diff` flags, `SimPy` passed, `0` cache leaks, rel MAD `<= 10.0%` | `makespan_ms` MAPE **`4.61%`**, `mean_tpot_ms` MAPE **`3.47%`**, `0` high diff flags, `SimPy` **`passed (6/6)`**, `0/99` cache leaks, max rel MAD **`1.242%`** | **PASS** |

- **Cryptographic immutability (`v03b_migration_score.py`):** `v03b_migration_frozen.json`, `v03b_migration_study.py`, `V03B_MIGRATION_PROTOCOL.md`, and `data/v03b_migration_modelA_baseline.json` all retain exact commit-`0dd5ac6` SHA-256 digests (`3/3` static sources untouched, `frozen_envelope_sha256 = d23b30b6...`).
- **Diagnostic zero-shot envelope coverage (before 1-probe calibration):** pre-frozen no-prior physical envelopes cover **`6/6 (100%)`** feasible configs on `makespan_ms` and **`6/6 (100%)`** on `mean_tpot_ms`.

---

## 2. Stage A — VRAM Capacity Verification & Top-1 VoI Probe (`probe_b_mixed_p1`)

### VRAM Capacity & Overflow Boundary (`--fit off`, Usable Free VRAM = `30,991 MiB`)

| Variant | `ctx` | `kv` | `p` | Pred VRAM (MiB) | Pred Regime | Obs VRAM (MiB) | Obs Outcome | APE (%) |
|---|---:|---|---:|---:|---|---:|---|---:|
| `b_c131k_q8_p1` *(Model A drop-in)* | 131072 | `q8_0` | 1 | 37,135.1 | `overflow` | 32,130 *(pegged)* | **Overflow / WDDM host spill** (`CUDA0` model `18,508.35` + KV `17,408.00` + compute `680.09 = 36,596.4 MiB`) | — |
| `b_c65k_f16_p1` | 65536 | `f16` | 1 | 36,111.1 | `overflow` | 32,130 *(pegged)* | **Overflow / WDDM host spill** (`CUDA0` model `18,508.35` + KV `16,384.00` + compute `256.01 = 35,148.4 MiB`) | — |
| `b_c32k_f16_p1` | 32768 | `f16` | 1 | 27,919.1 | `safe` | 27,426 | Clean GPU load | 1.80 |
| `b_c32k_q8_p1` | 32768 | `q8_0` | 1 | 24,079.1 | `safe` | 23,588 | Clean GPU load | 2.08 |
| `b_c65k_q8_p1` | 65536 | `q8_0` | 1 | 28,431.1 | `safe` | 28,076 | Clean GPU load | 1.26 |
| `b_c131k_q4_p1` | 131072 | `q4_0` | 1 | 28,943.1 | `high_watermark` | 28,908 | Clean GPU load | **0.12** |
| `b_c32k_q8_p2` | 32768 | `q8_0` | 2 | 24,079.1 | `safe` | 23,572 | Clean GPU load | 2.15 |
| `b_c65k_q8_p2` | 65536 | `q8_0` | 2 | 28,431.1 | `safe` | 28,044 | Clean GPU load | 1.38 |

- **Exact first-principles buffer verification:** Model B `CPU_Mapped` `token_embd` matched `417.66 MiB` (`0.00 MiB` error), GPU weights `18,504.1` vs `18,508.35 MiB` (`0.023%` error), and KV buffers `4,352 / 8,192 / 8,704 / 9,216 / 16,384 / 17,408 MiB` matched `llama-server` logs to `0.00 MiB`.

### Single Top-1 VoI Probe (`probe_b_mixed_p1`: `2048p + 128g` on `b_c32k_q8_p1`, `3` Cold Reps)

- **Observed median (`cache_n = 0` on 3/3 reps):** `prompt_ms = 596.363 ms` (`3,434 tok/s`), `decode_ms = 1,962.047 ms` (`tpot = 15.449 ms/tok`, `64.7 tok/s`).
- **Pre-frozen no-prior physical envelope:** `prompt_ms ∈ [391.96, 2,136.78] ms`, `decode_ms ∈ [1,554.43, 4,658.79] ms` — both strictly covered.
- **Hypothesis discrimination (`rel_tol = 0.25`):** `H_mid_high` (best consistent, max rel err `10.76%`) and `H_mid_mid` survive; `H_low_low`, `H_low_high`, `H_high_mid`, and `H_high_high` are falsified (`all_falsified = False`).
- **Pre-registered closed-form 1-probe calibration:** yields `q4km_prefill_mfu_bps = 5557` (`55.6%` of Blackwell INT8 MMA `419 TFLOP/s`) and `q4km_decode_mbu_bps = kv_attn_mbu_bps = 7012` (`70.1%` of GDDR7 `1,792 GB/s`).

---

## 3. Stage B — Held-Out 6-Config Randomized-Block Reveal (`24` Rounds / `96` Cold Requests)

2 randomized interleaved blocks × 6 feasible configs × 2 simultaneous cold rounds (`[1024, 2048, 4096, 8192] × 128`, `temperature = 0`, `seed = 42`, `cache_prompt = false`, `0/96` cache leaks; GPU returned to `0 MiB, 0 %`):

| Variant | Obs `makespan` (ms) | Rel MAD (%) | Post-1-Probe Pred `makespan` (ms) | APE (%) | Obs `mean_tpot` (ms/tok) | Post-1-Probe Pred `mean_tpot` (ms/tok) | APE (%) | Obs `mean_ttft` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`b_c65k_q8_p2`** | **9,892.11** | 1.069 | 8,923.92 | 9.79 | 24.150 | 22.740 | 5.84 | 3,673.09 |
| **`b_c32k_q8_p2`** ★ | **9,918.12** | 1.242 | 8,923.92 | 10.02 | 24.547 | 22.740 | 7.36 | 3,667.59 |
| **`b_c131k_q4_p1`** ★☆ | 12,983.76 | 0.587 | 12,742.96 | 1.85 | 15.703 | 15.690 | **0.08** | 5,076.04 |
| **`b_c32k_f16_p1`** ☆ | 13,115.08 | 0.460 | 13,040.42 | **0.57** | **15.305** | 16.276 | 6.34 | 5,389.73 |
| `b_c32k_q8_p1` | 13,167.42 | 0.972 | 12,846.43 | 2.44 | 15.796 | 15.894 | 0.62 | 5,226.95 |
| `b_c65k_q8_p1` | 13,240.07 | 0.559 | 12,846.43 | 2.97 | 15.806 | 15.894 | 0.56 | 5,182.98 |
| **Aggregate (6 configs)** | — | max `1.242%` | — | **MAPE `4.61%`** | — | — | **MAPE `3.47%`** | — |

*(★ = in frozen `makespan_ms` `K=2` shortlist; ☆ = in frozen `mean_tpot_ms` `K=2` shortlist.)*

---

## 4. Honest Post-Hoc Physical Diagnostics (Zero Impact on Frozen Scores)

1. **Quantized KV FlashAttention dequantization overhead (`f16` vs `q8_0`/`q4_0`):** At short-to-medium contexts (`1K–8K`), live `b_c32k_f16_p1` achieved slightly faster decode TPOT (`15.305 ms/tok`) than `b_c32k_q8_p1` (`15.796 ms/tok`, `+3.2%`) and `b_c131k_q4_p1` (`15.703 ms/tok`, `+2.6%`), accounting for the 2/10 `pairwise_tpot` flips and the `6.34%` TPOT APE on `b_c32k_f16_p1`. Pure KV-byte roofline scaling omits `llama.cpp`'s per-block quantized-KV dequantization ALU cost in FlashAttention; this is a clean physical refinement target for future KV-quantized attention modeling.
2. **Concurrent `parallel=2` batch-2 MMQ & slot-scheduling overhead (~10%):** Post-1-probe predictions derived solely from a `parallel=1` probe underpredicted `b_c32k_q8_p2` / `b_c65k_q8_p2` makespan by `9.79%–10.02%` (`8,924 ms` vs `9,892–9,918 ms`), reflecting batch-2 MMQ kernel dispatch and slot-synchronization overhead in `llama-server` while still capturing the dominant ~25% makespan speedup and `100% (8/8)` decidable makespan ranking.
3. **Scope boundary:** This live study validates **same-engine (`llama.cpp` Windows CUDA) cross-architecture, cross-quantization migration** (`Qwen3.8-27B-NVFP4-MTP` hybrid -> `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M` pure dense full-GQA) on RTX 5090 D. Cross-engine hybrid CPU/GPU MoE migration (e.g., WSL2 SGLang `Qwen4-35B-A3B` -> Windows Strata `Nemotron-3.5-Super-120B-A12B-NVFP4`) remains an unmeasured optional follow-up.

## 5. Offline Re-Run Entry Points

```powershell
# Verify immutable frozen predictions, SHA-256 digests, and 6/6 SimPy parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_migration_study --verify

# Recompute all 4 exit gates and optional Markdown/SVG review reports
uv run --offline --no-project python -m experiments.qwen.v03b_migration_score --export-dir <out_dir>
```
