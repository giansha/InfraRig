# v0.3B · Prospective Multi-Optimization & Discriminating-Probe Reveal Results (`v03b-multi-opt`)

**Status: 5/6 immutable gate checks PASS, 1/6 FAIL (Gate 2: Top-1 VoI probe falsified all 3 pre-registered hypotheses, so no surviving hypothesis exists to show a post-probe MAPE improvement). Zero post-freeze edits, zero refits, zero dropped rounds.**

This document reports the live RTX 5090 D measurements for [V03B_MULTI_OPT_PROTOCOL.md](V03B_MULTI_OPT_PROTOCOL.md) against the immutable frozen forecast [v03b_multi_opt_frozen.json](v03b_multi_opt_frozen.json) (`SHA-256: 79612eedb8ca8d1be696ae5e2bdf7d5478f21c948aad91908f293b47c77b9b72`). Measured data, frozen predictions, and post-hoc diagnostic observations are kept strictly separate below.

## 1. Exit-Gate Scorecard (Immutable Scorer Output)

| # | Gate Criterion | Threshold | Measured Result | Verdict |
|---:|---|---|---|---|
| 1a | Primary `makespan_ms` `K=2` shortlist observed Regret | `<= 5.0%` | **`0.000%`** (`dflash_mt131k_c8192_cap2` = `1416.844 ms`, true best feasible, is in shortlist) | **PASS** |
| 1b | Secondary `mean_tpot_ms` `K=2` shortlist observed Regret | `<= 5.0%` | **`0.000%`** (`dflash_mt131k_c4096_cap1` = `1.295 ms/tok`, true best feasible, is in shortlist) | **PASS** |
| 2 | Top-1 probe separates surviving vs falsified hypotheses (`rel_tol = 0.15`) AND post-probe surviving MAPE `<=` pre-probe mean MAPE | live set non-empty and falsified set non-empty | **`live = []`, `falsified = [H_high, H_mid, H_low]`** (`all_falsified = true`); `post_probe_mean_mape_pct = null` | **FAIL** |
| 3a | `model_diff` high-severity structural flags | `0` | `0` on all 5 non-baseline variants | **PASS** |
| 3b | `simpy_parity` | `passed` | `passed` (`checked = 6`, all 6 variant topologies) | **PASS** |
| 3c | Per-variant cross-block relative MAD (`makespan_ms`) | `<= 10.0%` | all 6 pass (range `0.669%` – `4.493%`, `unstable = []`) | **PASS** |

- **Frozen integrity (`--verify`, run before and after the live run):** `verified = true`, `sha256 = 79612eed…`, `sources_checked = 10`, `simpy_parity = passed (6)`, `all_6_variant_simpy_parity = passed`, `top_probe_id = probe_single_long_decode`, `model_diff_high_flags = 0` (all), `review_checklist`: `workload_parity / resource_integrity / feasibility_resolved / simpy_parity = passed`, `hypothesis_convergence = failed` (pre-registered as unresolved before the probe), `migration_negative_transfer = not_applicable`.
- **Frozen shortlists:** `makespan_ms` → `['ar_mt131k_c4096_cap2', 'dflash_mt131k_c8192_cap2']`; `mean_tpot_ms` → `['ar_mt131k_c4096_cap2', 'dflash_mt131k_c4096_cap1']`; reported `goodput_rps` → `['ar_mt131k_c4096_cap2', 'dflash_mt131k_c8192_cap2']` (`4/6 = 66.67%` retest reduction each).

## 2. Measurement Integrity & Environment Provenance (Measured)

- **Design:** Stage 1 = 1 fresh isolated loopback SGLang server (`127.0.0.1:10073`) running `dflash_mt131k_c4096_cap2`, `2` untimed cold-prefix warmups + `3` timed reps of `probe_single_long_decode` (`prompt = 2048`, `out = 128`). Stage 2 = `2` randomized interleaved blocks (`perm_seed = "v03b-multi-opt:perm:v1"`) × `6` variants = `12` fresh isolated servers; `2` untimed cold-prefix warmups + `3` consecutive cold-prefix timed reps per server = **`36` rounds, `144` requests**.
- **Block order (measured schedule):**
  - block 0: `dflash_mt131k_c4096_cap2 → dflash_mt131k_c4096_cap1 → dflash_mt524k_c8192_cap2 → ar_mt524k_c8192_cap2 → ar_mt131k_c4096_cap2 → dflash_mt131k_c8192_cap2`
  - block 1: `dflash_mt131k_c8192_cap2 → ar_mt131k_c4096_cap2 → dflash_mt524k_c8192_cap2 → ar_mt524k_c8192_cap2 → dflash_mt131k_c4096_cap1 → dflash_mt131k_c4096_cap2`
- **Completeness & zero contamination:** probe `3/3` valid; reveal `n_valid_total = 36/36`, `n_invalidated = 0`; `cached_tokens > 0`: **`0/147`**; `completion_tokens != 128`: **`0/147`**; `prompt_tokens != expected`: **`0/147`**; timed Triton late-load warnings: **`0`**; timed `other_warnings` (retract / OOM / spill): **`0`**.
- **Cold-prefix seeds:** templates `v03b-multi-opt:b{block}:r{rep}:v{variant_id}:q{req_idx}` / `v03b-multi-opt-probe:p{probe_id}:r{rep}:q{req_idx}`; the generated `b0, r0, ar_mt131k_c4096_cap2` SHA-256 digests match `sample_b0_r0_ar_baseline_sha256` in the frozen JSON verbatim. Warmups used distinct `warmup-v03b-*` seeds.
- **Launch mapping:** each launcher is a byte-level derivation of `/opt/qwen4/run_qwen4.sh` with only `--host 127.0.0.1`, `--port 10073`, the log path, the SGLang `PYTHONPATH` tree, `--chunked-prefill-size`, `--max-running-requests`, `--max-total-tokens` changed; `ar_*` launchers additionally drop exactly the 5 `--speculative-*` lines and `export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` (each removal asserted to occur exactly once). SGLang startup logs confirm the intended `max_total_num_tokens`, `chunked_prefill_size`, and `max_running_requests` for every server.
- **Serving stack:** `NVIDIA GeForce RTX 5090 D, 32607 MiB` (WSL2 `Ubuntu-Qwen4` / Windows WDDM); SGLang tree `/opt/qwen4/work/fp4-pv-prefill-sglang/python` (`HEAD 8f304aa56a51ce6bedacc4461ce5a2f2082794c3`, same 4 dirty files as D3 / Gate 3.3a); full runtime and model hashes are in [v03b_multi_opt_telemetry.json](data/v03b_multi_opt_telemetry.json) (`probe_stage.environment`, `reveal_stage.environment`).
- **Host model inventory note (outside this run):** while WSL2 SGLang currently holds `Qwen4-35B-A3B` + `Dflash2`, Windows-side storage on `campus-target` also holds Strata `Nemotron-3.5-Super-120B-A12B-NVFP4`, `Qwen3.8-27B-NVFP4-MTP`, and `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M` GGUFs. None of those Windows-side artifacts were touched or loaded in this study.
- **`/opt/qwen4/run_qwen4.sh` SHA-256:** `63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2` before Stage 1, asserted at the start of each stage, and after cleanup (unchanged).

## 3. Stage 1 — Minimal Top-1 Discriminating Probe (`probe_single_long_decode`)

| Rep | Makespan (ms) | TTFT (ms) | TPOT (ms/tok) | `spec_accept_length` | Correct-drafts histogram | `cached_tokens` |
|---:|---:|---:|---:|---:|---|---:|
| r0 | 243.06 | 93.52 | 1.1775 | 7.5294 | `[1, 0, 0, 0, 0, 0, 0, 16]` | 0 |
| r1 | 241.72 | 93.23 | 1.1692 | 7.5294 | `[1, 0, 0, 0, 0, 0, 0, 16]` | 0 |
| r2 | 293.29 | 93.40 | 1.5740 | 5.8182 | `[5, 1, 1, 0, 0, 0, 0, 15]` | 0 |
| **median** | **243.06** (rel MAD `0.552%`) | 93.40 | **1.1775** (rel MAD `0.705%`) | 7.5294 | — | — |

| Hypothesis | `E[accept]` | Pred makespan (ms) | Pred TPOT (ms/tok) | Makespan rel err | TPOT rel err | Status (`rel_tol = 0.15`) |
|---|---:|---:|---:|---:|---:|---|
| `H_high_accept` | 5.4424 | 411.5342 | 1.7518 | `+69.31%` | `+48.77%` | **falsified** |
| `H_mid_accept` | 2.5000 | 616.9015 | 3.3689 | `+153.81%` | `+186.11%` | **falsified** |
| `H_low_accept` | 1.2000 | 1087.5350 | 7.0747 | `+347.43%` | `+500.82%` | **falsified** |

- **Outcome:** the observation lies *below* all three frozen hypothesis bands (`live_hypothesis_ids = []`, `all_falsified = true`). `post_probe_plan.resolved_reason = "all_falsified"`, so there is no surviving set to score a post-probe MAPE against, and Gate 2 fails by its pre-registered definition.
- **Direction is still informative (not a gate criterion):** the probe ordering matches the full reveal ordering — the nearest hypothesis (`H_high_accept`) is also the best-scoring hypothesis on the 6-variant reveal (Section 4), and `H_low_accept`'s autoregressive reversal is ruled out both by the probe and by the reveal.
- **Pre-probe vs post-probe MAPE:** pre-probe 3-hypothesis mean `makespan_ms` MAPE = **`45.556%`** (worst `93.380%`); post-probe = **`null`** (no surviving hypothesis).

## 4. Stage 2 — Full 6-Variant Randomized-Block Reveal (Measured vs Frozen)

Each measured row summarizes `n = 6` valid cold rounds (`2 blocks × 3 reps`). All 6 variants satisfied both hard constraints on medians (`min_slo_pass_ratio >= 0.50`, `max_req_tpot_ms <= 20.0`).

| Variant | Obs `makespan` (ms) | Rel MAD (%) | Pred `makespan` `H_high` (ms) | Rel Err `H_high` | Obs mean TPOT (ms/tok) | Pred TPOT `H_high` | Obs `goodput` (rps) | Obs Pass Med | Max Req TPOT Med (ms) | `nvidia-smi` VRAM peak (MiB) | Idle VRAM after load (MiB) | Power max (med, W) | `cached_tokens == 0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`dflash_mt131k_c8192_cap2`** ★☆ | **1416.84** | 1.268 | 1645.54 | +16.14% | 1.527 | 3.904 | **2.8232** | **4.0/4** | 2.202 | 30,095 | 27,311 | 495.6 | 24/24 |
| `dflash_mt131k_c4096_cap2` | 1454.37 | 2.165 | 1653.79 | +13.71% | 1.961 | 3.920 | 1.4609 | 2.5/4 | 3.705 | 28,303 | 27,311 | 492.6 | 24/24 |
| `dflash_mt131k_c4096_cap1` ☆ | 1781.40 | 3.161 | 1914.64 | +7.48% | **1.295** | 1.550 | 1.7281 | 3.0/4 | 1.618 | 28,037 | 27,013 | 447.9 | 24/24 |
| `dflash_mt524k_c8192_cap2` | 1964.12 | 4.493 | 2030.45 | +3.38% | 1.704 | 4.603 | 1.5274 | 3.0/4 | 2.651 | **30,964** | 29,645 | 388.1 | 24/24 |
| `ar_mt524k_c8192_cap2` | 2686.07 | 0.669 | 2793.58 | +4.00% | 6.686 | 7.596 | 0.9257 | 2.5/4 | 7.205 | 29,581 | 27,509 | 434.5 | 24/24 |
| `ar_mt131k_c4096_cap2` ★☆ *(baseline)* | 2745.27 | 0.864 | 2721.11 | −0.88% | 6.973 | 7.506 | 0.9115 | 2.5/4 | 8.004 | 26,295 | 25,167 | 432.2 | 24/24 |

- `★` = frozen `makespan_ms` `K=2` shortlist member; `☆` = frozen `mean_tpot_ms` `K=2` shortlist member.
- `ar_*` rows have no draft model, so their predictions are identical across all 3 hypotheses.

### Per-Hypothesis Frozen Forecast Accuracy on the Full Reveal (Scored + Derived)

| Hypothesis | `makespan_ms` MAPE (%) (scorer) | Decidable pairs (`obs gap > 3%`) | Correct pairs | Predicted `makespan` winner |
|---|---:|---:|---:|---|
| **`H_high_accept`** | **`7.599`** | 13 | **13** | `dflash_mt131k_c8192_cap2` ✔ |
| `H_mid_accept` | `35.689` | 13 | 10 | `dflash_mt131k_c8192_cap2` ✔ |
| `H_low_accept` | `93.380` | 13 | 4 | `ar_mt131k_c4096_cap2` ✘ (observed **last**, `+93.76%` regret) |

- **Observed rankings:** `makespan`: `c8192_cap2 < c4096_cap2 < c4096_cap1 < mt524k_dflash < ar_mt524k < ar_mt131k`; `mean_tpot`: `c4096_cap1 < c8192_cap2 < mt524k_dflash < c4096_cap2 < ar_mt524k < ar_mt131k`; `goodput`: `c8192_cap2 > c4096_cap1 > mt524k_dflash > c4096_cap2 > ar_mt524k > ar_mt131k`.
- The `H_high_accept` `makespan_ms` ranking matches the observed ranking on all 13 decidable pairs. The 2 non-decidable pairs fall inside the observed `3%` tie band: `ar_mt524k` vs `ar_mt131k` (gap `2.20%`, which `H_high_accept` orders the other way) and `c8192_cap2` vs `c4096_cap2` (gap `2.65%`, same order).

## 5. Baseline Comparison & Exclusions Audit (Measured)

| Strategy | Variants Tested | `makespan` Regret | `mean_tpot` Regret | `goodput` Regret |
|---|---:|---:|---:|---:|
| **Frozen `K=2` shortlists** (makespan / TPOT / goodput) | **2** each (`66.67%` reduction) | **`0.000%`** | **`0.000%`** | **`0.000%`** |
| `exhaustive_6` (oracle) | 6 | `0.000%` | `0.000%` | `0.000%` |
| `always_baseline` (`ar_mt131k_c4096_cap2`) | 1 | **`93.760%`** | **`438.456%`** | `67.714%` |
| `always_run_qwen4_default` (`dflash_mt524k_c8192_cap2`) | 1 | `38.627%` | `31.583%` | `45.898%` |
| `always_dflash_mt131k_c4096_cap2` | 1 | `2.648%` | `51.429%` | `48.254%` |
| `random_K2` (expectation over all 15 pairs) | 2 | `16.975%` mean (`89.581%` max) | `45.704%` mean (`416.293%` max) | — |

- **`unanimous_exclusions` audit:** the only frozen unanimous exclusion (`dflash_mt524k_c8192_cap2`, both `makespan` and `mean_tpot` shortlists) is observed 4th on makespan (`+38.63%`) and 3rd on TPOT (`+31.58%`); it is neither observed winner → **correctly excluded**.
- **Shortlist composition boundary:** both `K=2` shortlists spend one slot on `ar_mt131k_c4096_cap2`, which is only optimal under `H_low_accept`. That hedge was observed to be the worst variant on all three objectives; the `0%` regret comes entirely from the second (DFlash2) slot.

## 6. GPU Telemetry (Measured)

`nvidia-smi` 200 ms polling inside every timed round + SGLang server log slices (per-round prefill/decode batches, Triton late-load warnings) are stored in [v03b_multi_opt_telemetry.json](data/v03b_multi_opt_telemetry.json).

| Variant | Idle after load (MiB) | VRAM peak (MiB) | Power max (med / max, W) | Temp max (°C) | SM clk med (MHz) | Warmup Triton late (b0, b1) | Timed Triton late | Req-mean `spec_accept_length` | Aggregate accept histogram (hist mean) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `ar_mt131k_c4096_cap2` | 25,167 | 26,295 | 432.2 / 471.3 | 58.8 | 2857 | 0, 0 | 0 | — | — |
| `ar_mt524k_c8192_cap2` | 27,509 | 29,581 | 434.5 / 472.5 | 59.3 | 2857 | 0, 0 | 0 | — | — |
| `dflash_mt131k_c4096_cap1` | 27,013 | 28,037 | 447.9 / 465.9 | 58.0 | 2848 | 0, 0 | 0 | 6.8909 | `[70, 16, 32, 10, 3, 9, 2, 348]` (6.337) |
| `dflash_mt131k_c4096_cap2` | 27,311 | 28,303 | 492.6 / 498.5 | 63.9 | 2842 | 0, 0 | 0 | 7.0081 | `[91, 10, 7, 11, 1, 1, 0, 365]` (6.393) |
| `dflash_mt131k_c8192_cap2` | 27,311 | 30,095 | 495.6 / 498.1 | 58.7 | 2839 | 0, 0 | 0 | 7.1027 | `[68, 10, 13, 6, 3, 1, 1, 366]` (6.639) |
| `dflash_mt524k_c8192_cap2` | 29,645 | **30,964** | **388.1** / 438.1 | 56.3 | 2850 | **9**, 0 | 0 | 7.0944 | `[53, 11, 8, 2, 3, 2, 2, 370]` (6.891) |
| Stage 1 probe (`dflash_mt131k_c4096_cap2`, 1 req) | 27,311 | 27,759 | 212.6 – 227.0 (per rep) | 52.1 | — | 0 | 0 | 7.5294 (median) | — |

- **All DFlash2 reveal requests (`n = 96`):** aggregate histogram `[282, 47, 60, 29, 10, 13, 5, 1449]`, histogram-weighted mean **`6.558`** tok/step, vs frozen `H_high_accept` `5.4424`, `H_mid_accept` `2.5000`, `H_low_accept` `1.2000`.
- **Windows WDDM Dedicated/Shared counters: NOT captured.** The background `Get-Counter` poller left no CSV for this run, so WDDM shared-memory spill could not be checked directly. VRAM pressure evidence for this run therefore comes only from `nvidia-smi` and the SGLang log.

## 7. Post-Hoc Diagnostic Observations (NOT Part of Frozen Scoring)

1. **Why every hypothesis was falsified on the probe:** on the cold synthetic prompts, DFlash2 accepted near the block-size ceiling. With `block_size = 8`, a full accept yields 8 tokens per verify step; the probe's `[1, 0, 0, 0, 0, 0, 0, 16]` histogram means `17` verify steps for `128` tokens (`7.53` tok/step), above even the `H_high_accept` mean of `5.44`. The probe TTFT for an isolated 2048-token cold prefill (`93.4 ms`) is also about half the DES-predicted single-request TTFT (`189.05 ms`). Both the decode and prefill terms are therefore overpredicted for an isolated short request. The pre-registered hypothesis set varied only acceptance, and its range stopped below what was observed.
2. **The 6-variant makespan is still well predicted by `H_high_accept` (`7.60%` MAPE, `13/13` pairs):** the 4-request workload is dominated by the 8192/12288-token prefills and admission queueing, which the frozen model reproduces. The per-request TPOT error is large (`+20%` to `+170%` on DFlash2 variants) because the TPOT term is driven directly by the acceptance histogram. For the autoregressive variants, the TPOT error is small (`+7.6%` / `+13.6%`).
3. **Measured draft-model VRAM footprint is ~2.84× the frozen lower bound:** idle VRAM after load, `dflash − ar`, is `27,311 − 25,167 = 2,144 MiB` at `mt=131072` and `29,645 − 27,509 = 2,136 MiB` at `mt=524288`, vs the frozen `D_weights = 753.71 MiB`. The protocol already declared that bound conservative because it omits the draft KV ring and CUDA workspace. This run quantifies the gap at `≈ +1,385 MiB`.
4. **Replicated D3 allocator offsets:** `mt` offset (DFlash2, `cap=2`) `29,645 − 27,311 = 2,334 MiB` (exactly the frozen `MT_RESERVED_OFFSET_MIB`). The `admission_cap` offset is `27,311 − 27,013 = 298 MiB` (`cap=2` over `cap=1`), matching D3's `+294`–`+298 MiB`.
5. **The spill-zone signature appears only on `dflash_mt524k_c8192_cap2`:** it has the highest VRAM peak (`30,964 MiB`), the only non-zero warmup Triton late-load count (`9`, block 0), the lowest DFlash2 power (`388.1 W` median max vs `~493–496 W` for the other `cap=2` DFlash2 servers), and the largest MAD (`4.49%`). It is observed `+38.6%` slower than `dflash_mt131k_c8192_cap2`, whereas the frozen `alpha = 0.90` `H_high_accept` model predicts only `+23.4%` (`f_spill = 0` at both sizes in the primary model). WDDM counters were not captured, so the spill attribution remains inferred, not measured.
6. **TTFT SLO failures are queue-order effects, not compute failures:** across the `144` reveal requests, TPOT SLO failures are `0`; TTFT SLO failures are `41`, all on `q0 [2048, 512 ms]` (`25`) and `q1 [4096, 1024 ms]` (`16`). They occur when the 4 simultaneous HTTP clients reach the FCFS scheduler with a short request behind a longer prefill (the same mechanism documented in D3). `goodput_rps` therefore carries client-arrival-order noise, e.g. `dflash_mt131k_c4096_cap2` per-round goodput ranges `1.35`–`2.85 rps`.
7. **`study_digest` is not reproducible across `--verify` invocations:** frozen `5ba7e39c…`, pre-run `--verify` `ebe95ee5…`, post-run `--verify` `910011db…`. `verify_freeze` does not check `study_digest`, and all checked fields (envelope SHA-256, source hashes, `probe_predictions`, shortlist IDs, `top_probe_id`, `artifacts_sha256`, SimPy parity) matched. The digest most likely includes a wall-clock field; this was not investigated further.

## 8. Artifacts & Reproducibility

- Stage 1 probe observations (`3` rounds): [v03b_multi_opt_probe_observed.jsonl](data/v03b_multi_opt_probe_observed.jsonl)
- Stage 2 reveal observations (`36` rounds / `144` requests): [v03b_multi_opt_reveal_observed.jsonl](data/v03b_multi_opt_reveal_observed.jsonl)
- Merged probe + reveal GPU / scheduler / startup telemetry and post-run cleanup record: [v03b_multi_opt_telemetry.json](data/v03b_multi_opt_telemetry.json)
- Immutable frozen forecast: [v03b_multi_opt_frozen.json](v03b_multi_opt_frozen.json); protocol: [V03B_MULTI_OPT_PROTOCOL.md](V03B_MULTI_OPT_PROTOCOL.md)
- Live runner (not committed to this repository): `/opt/qwen4/work/v03b_live/v03b_live_runner.py` on `campus-target` (`--stage probe | reveal | verify-seeds | merge-wddm`); raw per-server SGLang logs under `/opt/qwen4/work/v03b_live/logs/`.

```powershell
# Re-verify frozen integrity and SimPy parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_multi_opt_study --verify

# Reproduce offline probe + reveal scoring
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_multi_opt_study --score
```

**Remote cleanup confirmation:** no SGLang process remained, port `10073` was not listening, `/opt/qwen4/run_qwen4.sh` SHA-256 was unchanged (`63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`), and `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader` returned **`NVIDIA GeForce RTX 5090 D, 0 MiB, 32607 MiB, 0 %`**. Every one of the 13 servers (1 probe + 12 reveal) stopped back to `0 MiB` before the next launch.
