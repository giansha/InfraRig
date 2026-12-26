# v0.3B · Prospective Cross-Model Migration Study Protocol (`v03b-migration-llama`)

**FROZEN — awaiting live Top-1 discriminating probe and randomized-block reveal measurement on target Model B (`DeepSeek-R1-Distill-Qwen-32B-Q4_K_M`).**

This protocol pre-registers the prospective RTX 5090 D live validation for InfraRig v0.3B Workflow 1 ([ARCHITECTURE_V03B.md](../../docs/zh/ARCHITECTURE_V03B.md) §4.2, §6) plus no-prior parametric uncertainty sensitivity (`infrarig/analysis/uncertainty.py`): a same-engine Windows `llama.cpp` (build 10780, commit `0df974d77`, CUDA cc 12.0) migration from an existing production serving model (**Model A**: `Qwen3.8-27B-NVFP4-MTP`) to a structurally distinct, unmeasured target model (**Model B**: `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M`).

All VRAM capacity regimes, migration audits, no-prior physical-domain sensitivity envelopes, competing hypotheses, Top-1 VoI probe selection, closed-form 1-probe calibration formulas, and `K=2` deployment shortlists are frozen in [v03b_migration_frozen.json](v03b_migration_frozen.json) **before** Model B is ever loaded or executed on the GPU.

---

## 1. Zero-Leakage Audit & Allowed Source Inputs

1. **Zero Model B Execution Before Freeze:**
   - Only static binary GGUF header metadata (architecture, layer/head dimensions, tensor types, file byte size) of `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf` (`19,851,335,840 B` = `18.488 GiB`) and static `llama.cpp` CUDA source (`ggml/src/ggml-cuda/mmq.cu` verifying `turing_mma_available` INT8 MMA dispatch for `GGML_TYPE_Q4_K` on Blackwell cc 12.0) were inspected prior to freeze.
   - **Zero** Model B loads, warmups, timings, or VRAM allocations occurred before freezing and committing [v03b_migration_frozen.json](v03b_migration_frozen.json).
2. **Legitimate Source Model A Baseline (`data/v03b_migration_modelA_baseline.json`):**
   - Existing production Model A (`qwen3.8-27b-text-nvfp4-mtp.gguf`, `18.304 GiB`, 16 full GQA + 48 linear Gated DeltaNet + 1 BF16 MTP layer) was profiled on RTX 5090 D (`32,579 MiB` total / `30,991 MiB` idle free) using its existing `llama-server.exe` flags (`--ctx-size 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --parallel 1`):
     - `nospec`: `21,222 MiB` VRAM (`15,497.88 MiB` GPU weights + `4,352.00 MiB` KV + `149.62 MiB` RS + `720.28 MiB` compute + `502.22 MiB` CUDA/driver overhead; `CPU_Mapped` `token_embd = 2,425.00 MiB`).
     - `mtp` (`--spec-type draft-mtp --spec-draft-n-max 4`): `23,628 MiB` VRAM (`+810.09 MiB` `blk.64` weights + `+598.50 MiB` 5× rollback RS buffer + `+997 MiB` draft KV/context; mean accept length `3.41–3.69`).
     - `llama-bench` (`d=0`): `pp2048 = 5,335.8 tok/s` (`383.8 ms`), `tg128 = 75.90 tok/s` (`13.18 ms/tok`).
   - Source runtime overhead `R_rt = 1,223 MiB` and usable capacity `C_usable = 30,991 MiB` (`usable_memory_fraction_bps = 9512`, `high_watermark_bps = 9200`) are transferred directly from Model A to Model B without fitting.

---

## 2. Structural Migration Traps & 8 Candidate Target Configurations

Despite near-identical GGUF file sizes (`18.30 GiB` vs `18.49 GiB`), Model B replaces 48 linear-attention layers with full GQA (`64` full layers × `8` KV heads × `128` dim), inflating KV cache per token by **4.0×** (`34 KiB/tok -> 136 KiB/tok` at `q8_0`), widening dense FFN by **1.59×** (`17,408 -> 27,648`), and switching kernels from Blackwell native **NVFP4** to mixed **`Q4_K`/`Q6_K`** (`Q4_K_M`, exact rational bitwidths `155/32`, `587/128`, `105/16` bits).

All 8 Model B configurations run `llama-server.exe` with `--n-gpu-layers all --flash-attn on --fit off --no-cache-prompt --batch-size 2048 --ubatch-size 512`, varying only `(--ctx-size, --cache-type-k/v, --parallel)`:

| `variant_id` | `ctx_size` | `kv_dtype` | `parallel` | `ctx/slot` | Predicted VRAM (MiB) | Predicted Regime (`usable=30991`, `hwm=92%`) |
|---|---:|---|---:|---:|---:|---|
| `b_c131k_q8_p1` | 131072 | `q8_0` | 1 | 131072 | `37,135` (`119.8%`) | **`overflow`** *(Model A drop-in)* |
| `b_c65k_f16_p1` | 65536 | `f16` | 1 | 65536 | `36,111` (`116.5%`) | **`overflow`** |
| `b_c32k_f16_p1` *(baseline)* | 32768 | `f16` | 1 | 32768 | `27,919` (`90.1%`) | `safe` |
| `b_c32k_q8_p1` | 32768 | `q8_0` | 1 | 32768 | `24,079` (`77.7%`) | `safe` |
| `b_c65k_q8_p1` | 65536 | `q8_0` | 1 | 65536 | `28,431` (`91.8%`) | `safe` |
| `b_c131k_q4_p1` | 131072 | `q4_0` | 1 | 131072 | `28,943` (`93.4%`) | **`high_watermark`** |
| `b_c32k_q8_p2` | 32768 | `q8_0` | 2 | 16384 | `24,079` (`77.7%`) | `safe` *(2-slot concurrent)* |
| `b_c65k_q8_p2` | 65536 | `q8_0` | 2 | 32768 | `28,431` (`91.8%`) | `safe` *(2-slot concurrent)* |

---

## 3. Unseen Workload, No-Prior Sensitivity, Top-1 Probe & Closed-Form Calibration

- **Held-out simultaneous cold-prefix workload (`t = 0`, `temperature = 0`, `seed = 42`, `ignore_eos = true`, `cache_prompt = false`):**
  - 4 natural-prose requests tokenized via `/tokenize` to exact lengths `[1024, 2048, 4096, 8192]` (`total = 15,360` input tokens) with unique request headers and `n_predict = 128` each.
  - Hard integrity assertion: `cache_n == 0` and `predicted_n == 128` on every request.
- **No-prior full-domain sensitivity (`run_uncertainty_sensitivity`, zero assumed prior):**
  - `q4km_decode_mbu_bps in [3000, 9000]` (5 points), `q4km_prefill_mfu_bps in [1500, 8500]` (5 points), `kv_attn_mbu_bps in [3000, 8500]` (4 points).
- **Competing hypotheses & VoI probe selection (`plan_discriminating_probes`):**
  - 6 regime hypotheses (`H_low_low`, `H_low_high`, `H_mid_mid`, `H_mid_high`, `H_high_mid`, `H_high_high`) spanning `MFU in {25%, 50%, 75%}` × `MBU in {40%, 60%, 75%, 80%}`.
  - 3 candidate probes (`probe_b_mixed_p1`: `2048p+128g`, `probe_b_prefill_only`: `2048p+4g`, `probe_b_decode_short_ctx`: `64p+128g`, all `cost = 1.0`).
- **Pre-registered closed-form 1-probe calibration update (zero fit to held-out matrix):**
  - From the single Top-1 probe observation `(obs_prompt_ms, obs_decode_ms)` and frozen 100%-roofline decomposition `(R_p, L_p, R_d, L_d)`:
    - `q4km_prefill_mfu_bps = clamp(round(10_000 * R_p / max(obs_prompt_ms - L_p, 0.1)), 1000, 9500)`
    - `q4km_decode_mbu_bps = clamp(round(10_000 * R_d / max(obs_decode_ms - L_d, 0.1)), 1000, 9500)`
    - `kv_attn_mbu_bps = q4km_decode_mbu_bps`

---

## 4. Pre-Registered Exit Gates (Immutable)

1. **Gate 1 (VRAM Capacity & Overflow Boundary):** `8/8 (100%)` binary feasibility accuracy (`overflow` = CUDA load failure or WDDM host-RAM spillover above `30,991 MiB` free VRAM with `--fit off`), AND feasible `6/6` predicted VRAM MAPE **`<= 5.0%`**.
2. **Gate 2 (Migration Audit & No-Prior Envelope Coverage):** `audit_model_migration()` flags `safe -> overflow` on `b_c131k_q8_p1`, classifies `dense_ffn`/`full_proj`/`lm_head` as `quant_or_backend_changed`, ranks `dense_ffn` #1 in `prioritized_bench_plan`; live Top-1 probe `prompt_ms` and `decode_ms` fall inside the pre-frozen physical envelope; and `evaluate_hypotheses(rel_tol = 0.25)` retains `>= 1` surviving hypothesis (`all_falsified == False`).
3. **Gate 3 (Shortlist Regret & Config Ranking):** `K=2` shortlist observed Regret **`<= 5.0%`** on both primary `makespan_ms` and secondary `mean_tpot_ms`, AND decidable (`> 3%`) `makespan_ms` pairwise ranking accuracy **`>= 80.0%`**.
4. **Gate 4 (Post-1-Probe Accuracy & Execution Integrity):** Post-1-probe held-out 6-config `makespan_ms` MAPE **`<= 15.0%`** AND `mean_tpot_ms` MAPE **`<= 15.0%`**, `0` high-severity unintended `model_diff` flags, `SimPyScheduler` parity `passed`, `0` prompt-cache leaks, and cross-block relative MAD **`<= 10.0%`**.

---

## 5. Two-Stage Live Execution Plan & CLI Entry Points

1. **Stage A (VRAM Boundary Check + Single Top-1 Probe):** Verify overflow boundary configs (`b_c131k_q8_p1`, `b_c65k_f16_p1`) load failure/spill behavior with `--fit off`, and run the Top-1 VoI probe (`3` cold reps) on `b_c32k_q8_p1` -> `data/v03b_migration_probe_observed.jsonl`.
2. **Stage B (Randomized-Block Full Reveal):** Run `2` randomized interleaved blocks across all `6` feasible Model B configs (`2` cold simultaneous 4-request rounds per warmed isolated server = `24` rounds / `96` requests) -> `data/v03b_migration_reveal_observed.jsonl` and `data/v03b_migration_vram_observed.json`. Confirm RTX 5090 D returns to `0 MiB, 0 %`.

```powershell
# Freeze & verify BEFORE any live Model B GPU run
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_migration_study --freeze
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_migration_study --verify

# Score probe + reveal AFTER live Model B GPU run
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_migration_study --score --export-dir <out_dir>
```
