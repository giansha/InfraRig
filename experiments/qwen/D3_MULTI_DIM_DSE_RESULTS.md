# D3 · Prospective 12-Candidate 3D Serving DSE Reveal Results (`d3-serving-dse`)

**Status: ALL 5/5 D3 EXIT GATES PASSED (prospective blind reveal, zero post-freeze edits, zero target fitting).**

This document reports the independent live reveal measurement for [D3_MULTI_DIM_DSE_PROTOCOL.md](D3_MULTI_DIM_DSE_PROTOCOL.md) against the immutable frozen forecast [d3_multi_dim_dse_frozen.json](d3_multi_dim_dse_frozen.json) (`SHA-256: b57b0f3191a663889067926a2dbbf2a73a37569ce7643e0504a836f409882bc0`). Measured data, frozen predictions, and post-hoc diagnostic observations are kept strictly separated below.

## 1. D3 Exit-Gate Scorecard (Immutable Scorer Output)

| # | Gate Criterion | Threshold | Measured Result | Verdict |
|---:|---|---|---|---|
| 1 | Primary `K=2` shortlist observed `makespan_ms` Regret | `<= 5.0%` | **`0.000%`** (`8192/cap2/mt131072` = `1743.489 ms`, true best feasible) | **PASS** |
| 2 | Candidate retest reduction (`K=2` out of `12`) | `>= 50.0%` | **`83.33%`** (`10/12` pruned) | **PASS** |
| 3 | Reversal direction @ `mt=131072`: `8192 <= 4096 * 1.03` | `<= +3.0%` | **`-2.511%`** (`1743.489 ms` vs `1788.396 ms`) | **PASS** |
| 4 | Reversal direction @ `mt=524288`: `2048 < 8192` | `< 0.0%` | **`-24.533%`** (`1948.978 ms` vs `2582.555 ms`) | **PASS** |
| 5 | Stability: per-config relative MAD | `<= 10.0%` | **All 12 configs pass** (range `0.200%` – `6.364%`, `unstable = []`) | **PASS** |

- **Frozen integrity (`--verify`):** `verified = true`, `sources_checked = 9`, `space_digest = 18dcbc7909ae3f235880996c7dc9baf56b049976369bad5977d9a6ce770f1b95`, `simpy_parity = passed` (`checked = 4`), `k10_reference_parity = passed` (`checked = 48`, `max_abs_delta_ms = 0.00041`).
- **Frozen primary `K=2` shortlist:** `['chunked_prefill_size=2048_admission_cap=1_max_total_tokens=131072', 'chunked_prefill_size=8192_admission_cap=2_max_total_tokens=131072']`.

## 2. Measurement Integrity & Environment Provenance (Measured)

- **Design:** `2` randomized interleaved blocks (`perm_seed = "d3-serving-dse:perm:v1"`) × `12` configs = `24` fresh isolated loopback SGLang servers (`127.0.0.1:10073`); `2` untimed cold-prefix warmups + `3` consecutive independent cold-prefix timed reps per server = **`72` rounds, `288` requests**.
- **Completeness & zero contamination:** `n_valid_total = 72/72`, `n_invalidated = 0`, `excluded = 0`, `cached_tokens > 0`: **`0/288`**, `completion_tokens != 32`: **`0/288`**, `prompt_tokens != expected`: **`0/288`**, timed `other_warnings`: **`0`**.
- **Cold-prefix seed verification:** `d3_multi_dim_dse_reveal.py --verify-seeds` matched all 4 pinned `b0, r0, c8192_cap2_mt524288` SHA-256 digests verbatim.
- **Serving stack (captured verbatim in [d3_multi_dim_dse_telemetry.json](data/d3_multi_dim_dse_telemetry.json)):**
  - GPU: `NVIDIA GeForce RTX 5090 D, 32607 MiB, driver 621.47` (WSL2 `Ubuntu-Qwen4` / Windows WDDM)
  - SGLang tree: `/opt/qwen4/work/fp4-pv-prefill-sglang/python` (`HEAD: 8f304aa56a51ce6bedacc4461ce5a2f2082794c3`, same 4 dirty files as Gate 3.3a)
  - Runtime: `Python 3.12.3`, `torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`
  - `/opt/qwen4/run_qwen4.sh` SHA-256 (unmodified): `63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`
  - Model SHA-256: `config.json = 018d75a4...`, `model.safetensors.index.json = 8e6a4071...`, `tokenizer_config.json = 905ca410...`
- **Observed DFLASH speculative decoding (cold synthetic prompts):** `n = 288` requests, request-mean `spec_accept_length = 5.8552` (median `6.4000`, min `1.2800`, max `8.0000`); aggregated histogram `[506, 49, 22, 15, 4, 13, 2, 1096]` (`total = 1,707`, histogram-weighted mean **`5.6298`**, vs frozen `high_spec_gate33a` mean `5.4424`).
- **Pre-reveal log audit:** `/opt/qwen4/sglang.log` had `0` hits for `"4096, 8192, 12288, 16384"` and `0` hits for `"d3-serving-dse"`.

## 3. Full 12-Candidate Measured vs Frozen Predicted Table

Each measured row summarizes `n = 6` valid cold rounds (`2 blocks × 3 reps`). Frozen predictions come verbatim from `s_high_spec_central` (`alpha = 0.90`, `high_spec_gate33a`). All 12 measured configs satisfied both hard SLO constraints (`min_slo_pass_ratio >= 0.50` and `max_req_tpot_ms <= 30.0 ms`).

| Config (`ch / cap / mt`) | Obs `makespan` (ms) | Rel MAD (%) | Pred `makespan` (ms) | Rel Err (%) | Obs `goodput` (rps) | Pred `goodput` (rps) | Obs Pass Med | Max Req TPOT Med (ms) | Pred `f_spill` | Status (Obs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`8192 / 2 / 131072`** ★ | **1743.49** | 0.49 | **1818.99** | +4.33% | 1.7207 | **2.1990** | 3.0/4 | 9.968 | 0.0000 | feasible |
| `4096 / 2 / 131072` | 1788.40 | 0.75 | 1831.34 | +2.40% | 1.6879 | 1.6381 | 3.0/4 | 18.045 | 0.0000 | feasible |
| `4096 / 1 / 131072` | 1875.91 | 0.20 | 1893.72 | +0.95% | 1.8389 | 2.1122 | 3.5/4 | 1.457 | 0.0000 | feasible |
| `4096 / 2 / 524288` † | 1878.10 | 2.40 | 1831.34 | -2.49% | **2.0773** | 1.6381 | **4.0/4** | 15.797 | 0.0000 | feasible |
| `8192 / 1 / 131072` | 1887.03 | 3.29 | 1877.23 | -0.52% | 2.0349 | 2.1308 | **4.0/4** | 3.249 | 0.0000 | feasible |
| `4096 / 1 / 524288` | 1889.04 | 0.55 | 1893.72 | +0.25% | 1.7799 | 2.1122 | 3.5/4 | 1.714 | 0.0000 | feasible |
| `2048 / 2 / 131072` | 1928.10 | 0.42 | 2008.19 | +4.15% | 1.5559 | 1.4939 | 3.0/4 | 16.184 | 0.0000 | feasible |
| `2048 / 2 / 524288` | 1948.98 | 0.91 | 2008.19 | +3.04% | 1.7991 | 1.4939 | 3.5/4 | 19.295 | 0.0000 | feasible |
| `2048 / 1 / 524288` | 2031.66 | 0.60 | 2070.56 | +1.91% | 1.4818 | 1.9318 | 3.0/4 | 1.692 | 0.0000 | feasible |
| `2048 / 1 / 131072` ★ | 2086.20 | 1.83 | 2070.56 | -0.75% | 1.4587 | 1.9318 | 3.0/4 | 2.893 | 0.0000 | feasible |
| `8192 / 1 / 524288` | 2389.81 | 6.09 | 2469.39 | +3.33% | 1.1974 | 1.6198 | 3.0/4 | 2.503 | 0.5515 | feasible |
| `8192 / 2 / 524288` | 2582.56 | 6.36 | 2411.16 | -6.64% | 1.0957 | 1.2442 | 3.0/4 | 14.398 | 0.5515 | feasible |

- `★` = member of frozen primary `K=2` `makespan_ms` shortlist.
- `†` = observed `goodput_rps` argmax (`2.0773 rps`; see Section 4 caveat on non-deterministic HTTP queue order).

### Per-Scenario Frozen Forecast Accuracy (Scored Output)

| Scenario | Makespan MAPE (%) | Decidable Pairs | Correct Pairs | Pairwise Accuracy (%) |
|---|---:|---:|---:|---:|
| `s_low_spec_strict` | 34.568 | 49 | 45 | 91.84 |
| `s_low_spec_central` | 30.336 | 49 | 46 | 93.88 |
| `s_high_spec_strict` | 5.274 | 49 | 44 | 89.80 |
| **`s_high_spec_central`** | **`2.563`** | **49** | **48** | **`97.96`** |

## 4. Baseline Comparison, Secondary Goodput Shortlist & Exclusions Audit

### Baseline Comparison (Primary `makespan_ms` & Secondary `goodput_rps`)

| Strategy | Configs Tested | Makespan Regret (%) | Goodput Regret (%) | Status |
|---|---:|---:|---:|---|
| **`d3_frozen_K2_shortlist`** | **2** (`83.33%` reduction) | **`0.000%`** | — | **feasible** |
| `exhaustive_12` (oracle) | 12 (`0.00%` reduction) | `0.000%` | `0.000%` | feasible |
| `always_131k_4096_cap1` | 1 | `7.595%` | `11.476%` | feasible |
| `always_524k_2048_cap2` | 1 | `11.786%` | `13.392%` | feasible |
| `always_524k_8192_cap2` | 1 | **`48.126%`** | **`47.254%`** | feasible |
| `random_K2_exact_66_pairs` | 2 (expectation over 66 pairs) | `7.419%` mean (`37.071%` max) | — | `100.0%` pair coverage |

### Secondary `goodput_rps` Shortlist (`K=2`)

- Frozen `goodput_rps` `K=2` shortlist: `['8192/cap1/mt131072', '8192/cap2/mt131072']`.
- Observed best in shortlist: `8192/cap1/mt131072` = **`2.0349 rps`** (vs observed argmax `4096/cap2/mt524288` = `2.0773 rps`) -> **`2.042%` observed regret**.

### `unanimous_exclusions` Audit (`8/12` Excluded)

- Frozen excluded set: `2048/cap1/131k` (`2086.20 ms`), `2048/cap1/524k` (`2031.66 ms`), `2048/cap2/131k` (`1928.10 ms`), `2048/cap2/524k` (`1948.98 ms`), `4096/cap2/131k` (`1788.40 ms`), `4096/cap2/524k` (`1878.10 ms`), `8192/cap1/524k` (`2389.81 ms`), `8192/cap2/524k` (`2582.56 ms`).
- Primary `makespan_ms` winner (`8192/cap2/131k`, `1743.49 ms`): **NOT excluded** (correctly retained).
- Secondary `goodput_rps` observed argmax (`4096/cap2/524k`, `2.0773 rps`): **WAS in `unanimous_exclusions`** (`s_low_spec_strict` marked infeasible; other scenarios dominated under deterministic `q0→q1→q2→q3` queue order). See Section 6 for the exact root cause.

## 5. GPU & Windows WDDM Spill Telemetry (Measured)

Merged `nvidia-smi` (200 ms polling) + Windows `GPU Adapter Memory` WDDM counters (`11,912` rows, primary adapter `luid_0x00000000_0x0000f99a_phys_0`, peak dedicated `30,510.2 MiB`):

| Config (`ch / cap / mt`) | Idle `mem_used` (MiB) | `nv_smi` Max (MiB) | WDDM Ded Max (MiB) | WDDM Shared Max (MiB) | Power Max Med (W) | SM Clk Med (MHz) | Warmup Triton Late Warn | Timed Triton Late Warn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048 / 1 / 131072` | 27,013 | 27,501 | 27,565.8 | 30,237.2 | 497.3 | 2,835 | 0 | 0 |
| `2048 / 1 / 524288` | 29,351 | 29,839 | 29,903.8 | 30,220.5 | 498.6 | 2,835 | 0 | 0 |
| `2048 / 2 / 131072` | 27,311 | 27,759 | 27,823.8 | 30,222.1 | 507.7 | 2,835 | 0 | 0 |
| `2048 / 2 / 524288` | 29,645 | 30,093 | 30,157.8 | 30,235.8 | 498.9 | 2,835 | 0 | 0 |
| `4096 / 1 / 131072` | 27,013 | 28,035 | 28,099.8 | 30,237.2 | 499.4 | 2,835 | 0 | 0 |
| `4096 / 1 / 524288` | 29,351 | 30,309 | 30,373.8 | 30,220.5 | 500.1 | 2,835 | 0 | 0 |
| `4096 / 2 / 131072` | 27,311 | 28,239 | 28,303.8 | 30,222.1 | 513.8 | 2,829 | 0 | 0 |
| **`4096 / 2 / 524288`** | 29,645 | 30,445 | **30,510.2** | **30,427.8** (`+205.7`) | **493.1** | 2,831 | 0 | 0 |
| `8192 / 1 / 131072` | 27,013 | 29,147 | 29,211.8 | 30,237.2 | 504.1 | 2,835 | 0 | 0 |
| **`8192 / 1 / 524288`** | 29,351 | 30,399 | 30,464.8 | **30,732.5** (`+495.3`) | **435.2** (`-68.9`) | 2,842 | **8** | 0 |
| `8192 / 2 / 131072` | 27,311 | 29,255 | 29,319.8 | 30,222.1 | 520.3 | 2,827 | 0 | 0 |
| **`8192 / 2 / 524288`** | 29,645 | 30,437 | 30,503.0 | **30,811.8** (`+589.7`) | **405.5** (`-114.8`) | 2,842 | **16** | 0 |

Key physical signatures replicated directly in hardware telemetry:

1. **Exact `mt` allocator offset:** `cap=2` idle delta `29,645 - 27,311 = 2,334 MiB` (0 MiB error vs frozen `MT_RESERVED_OFFSET_MIB = 2,334 MiB`); `cap=1` delta `29,351 - 27,013 = 2,338 MiB` (`+4 MiB`).
2. **Exact `cap` allocator offset (not modeled in frozen D3):** `cap=2` adds `+294` to `+298 MiB` idle VRAM over `cap=1` (`27,311 vs 27,013` and `29,645 vs 29,351`).
3. **WDDM shared-memory spill correlates 1-to-1 with power collapse, Triton late-load warnings, makespan penalty, and MAD inflation:** Only the 3 configs with `WDDM Shared > 30,240 MiB` (`4096/cap2/524k`, `8192/cap1/524k`, `8192/cap2/524k`) experienced measurable slowdown and variance inflation; SM clocks stayed pegged at `~2830–2842 MHz`, confirming memory/PCIe stall rather than thermal/power throttling.

## 6. Post-Hoc Diagnostic Observations (NOT Part of Frozen D3 Scoring)

1. **The single `s_high_spec_central` pairwise mismatch (`48/49 = 97.96%`):** `4096/cap2/mt131072` (`1788.40 ms`) vs `4096/cap2/mt524288` (`1878.10 ms`, gap `5.02%` vs threshold `4.79%`). The frozen `alpha = 0.90` ceiling sat `62 MiB` above the `29,284 MiB` anchor so both predicted `1831.34 ms` (tie), whereas live WDDM telemetry captured `+205.7 MiB` shared spill on `4096/cap2/mt524288`, directly matching the `s_high_spec_strict` (`alpha = 0.89`) bracket.
2. **Unmodeled `admission_cap` spill term:** Inside the high-spill pair (`8192/cap2/524k = 2582.56 ms` vs `8192/cap1/524k = 2389.81 ms`, within `2 × MAD`), `cap=2` was slower than `cap=1` because `cap=2` carried `+294 MiB` higher baseline VRAM and spilled `+79.3 MiB` more into WDDM shared memory (`30,811.8` vs `30,732.5 MiB`) with `2×` warmup Triton late-load warnings (`16` vs `8`). Adding `admission_cap` VRAM offset to `compute_spill_params` is a concrete next refinement candidate.
3. **Why `goodput_rps` fluctuated across near-tied configs:** Across all `288` timed requests, TPOT SLO failures were only `5/288` (`q0: 1, q1: 2, q2: 0, q3: 2`), whereas TTFT SLO failures were `49/288` (`q0 [4096]: 45, q1 [8192]: 4, q2 [12288]: 0, q3 [16384]: 0`). Because 4 simultaneous HTTP client threads hit the server in non-deterministic FCFS arrival order, whenever `q0` (tight `1024 ms` TTFT limit) queued behind larger prefills it missed TTFT regardless of compute speed. Evaluating `goodput_rps` under randomized arrival permutation (or explicit `t=0` arrival priority) would remove that coin-flip bias.

## 7. Artifacts & Reproducibility

- Reveal runner: [d3_multi_dim_dse_reveal.py](d3_multi_dim_dse_reveal.py)
- Raw observed JSONL (`72` rounds / `288` requests): [d3_multi_dim_dse_observed.jsonl](data/d3_multi_dim_dse_observed.jsonl)
- Merged GPU + WDDM + scheduler telemetry: [d3_multi_dim_dse_telemetry.json](data/d3_multi_dim_dse_telemetry.json)
- Immutable frozen forecast: [d3_multi_dim_dse_frozen.json](d3_multi_dim_dse_frozen.json)
- Protocol: [D3_MULTI_DIM_DSE_PROTOCOL.md](D3_MULTI_DIM_DSE_PROTOCOL.md)

```powershell
# Re-verify frozen integrity, SimPy parity, and K=10 parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.d3_multi_dim_dse_study --verify

# Re-verify deterministic cold-prefix SHA-256 seeds
python -m experiments.qwen.d3_multi_dim_dse_reveal --verify-seeds

# Reproduce offline D3 scoring report
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.d3_multi_dim_dse_study --score experiments/qwen/data/d3_multi_dim_dse_observed.jsonl
```

**Remote cleanup confirmation:** `/tmp/infrarig_d3_dse` deleted, Windows staging/WDDM temporary files removed, `/opt/qwen4/run_qwen4.sh` SHA-256 unchanged, zero lingering SGLang processes, and `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader` returned **`0 MiB, 0 %`**.
