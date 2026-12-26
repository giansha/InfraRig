# D3 · Prospective Multi-Dimensional RTX 5090 D Serving DSE Protocol (`d3-serving-dse`)

**FROZEN — awaiting independent D3 reveal measurement (`d3-serving-dse`).**

This protocol pins the pre-registered design, zero-leakage audit, native `infrarig.library.dse.run_workspace_dse` freeze, 1D continuous reversal scans, live measurement design, baselines, and D3 exit thresholds specified in [ARCHITECTURE_V03A.md](../../docs/zh/ARCHITECTURE_V03A.md) (Section 6). The frozen predictions in [d3_multi_dim_dse_frozen.json](d3_multi_dim_dse_frozen.json) are immutable; **do not** modify the model, scenarios, constraints, SLOs, or frozen JSON after inspecting any candidate timing result.

## 1. Zero-Leakage Audit (Read-Only, Pre-Freeze)

Audit scope: local repository working tree (`experiments/qwen/data/`, `experiments/validation/holdout_manifest.json`) and Git history (`git log --all`) prior to freeze (pure read-only; zero live serving or timing performed on `[4096, 8192, 12288, 16384]`).

- **`experiments/qwen/data/` literal scan** (all `20` files):
  - `d3-serving-dse`: **0 hits**.
  - `d3_multi_dim_dse`: **0 hits**.
  - `4096, 8192, 12288, 16384`: **0 hits**.
  - `12288`:
    - `p0_8192_clean_trace.json` (`3` lines): `"kv": 12288` intermediate KV-cache step count inside `4×10K` (not a request prompt length).
    - `service_mixed_cold_telemetry.json` (`3` lines): `"pending_token": 12288` intermediate queue snapshot inside `[6144, 9216, 14336]` (not a request prompt length).
  - `16384`:
    - `p0_8192_clean_trace.json` (`3` lines): `"kv": 16384` intermediate KV-cache step count inside `4×10K`.
    - `pv.json` (`2` lines): `"context": 16384` microbenchmark KV context length.
    - `service_mixed_cold_telemetry.json` (`18` lines): `max_prefill_tokens=16384` SGLang server startup banner.
    - `v3_burst.json` (`1` line): `"out_features": 16384` linear-layer dimension.
  - `4096` / `8192`: appear only as `chunked_prefill_size` budgets, tensor dimensions, or intermediate KV-cache step counts — never as a 4-request `[4096, 8192, 12288, 16384]` simultaneous composition.
- **`experiments/validation/holdout_manifest.json` scan:** **0 hits** for `12288`, `16384`, or `d3-serving-dse`.
- **`git log --all` pickaxe audit:**
  - `-S "d3-serving-dse"`: **0 commits**.
  - `-S "d3_multi_dim_dse"`: **0 commits**.
  - `-S "4096, 8192, 12288, 16384"` / `-S "4096,8192,12288,16384"`: **0 commits**.
  - `-S "12288"` / `-S "16384"`: only earlier commits (`584d97a`, `e1ea4a8`, `cd4cd97`, `919056e`, `ff61485`, `8e9903a`, `517deee`) referencing intermediate KV counts, `max_prefill_tokens=16384`, `out_features: 16384`, or `pv.json` context length.
- **Finding:** **Zero** historical performance records exist in the repository for the unseen simultaneous 4-request heterogeneous cold-prefix workload `[4096, 8192, 12288, 16384]` (`total = 40,960` input tokens, `output_tokens = 32`).
- **Governance Caveat:** A local repository audit does not rule out unarchived external runs; the independent reveal operator (`d3-reveal`) must inspect local server logs before starting timed blocks.

## 2. Unseen Workload & Cold-Prefix Isolation

- **Composition:** `4` simultaneous requests arriving at `t = 0`:
  - `q0`: `4096` input tokens, `output_tokens = 32`
  - `q1`: `8192` input tokens, `output_tokens = 32`
  - `q2`: `12288` input tokens, `output_tokens = 32`
  - `q3`: `16384` input tokens, `output_tokens = 32`
  - Total cold prompt tokens per round: **`40,960`**
- **Deterministic Cold-Prefix Seed (Frozen):**
  - Seed template: `seed = f"d3-serving-dse:b{block}:r{rep}:c{cand}:q{req_idx}"` (`block in {0, 1}`, `rep in {0, 1, 2}`, `cand` = config label such as `8192_cap2_mt524288`, `req_idx in {0, 1, 2, 3}`).
  - Hash function: `SHA-256(seed.encode("utf-8"))` (helpers: `generate_cold_prefix_seed` / `derive_cold_prefix_sha256` in [d3_multi_dim_dse_study.py](d3_multi_dim_dse_study.py)).
  - Mapping rule: seed a deterministic PRNG with `int.from_bytes(SHA-256(seed), "big")` and draw `prompt_tokens[req_idx]` non-special vocabulary tokens (excluding BOS/EOS/PAD/IM_START/IM_END and all added special tokens), prepending a unique 64-token header derived from `SHA-256(f"{seed}:p{j}")` to guarantee zero HiCache / RadixAttention overlap across blocks, reps, candidates, or requests.
  - Sample `b=0, r=0, c=8192_cap2_mt524288` SHA-256 digests are pinned verbatim inside `d3_multi_dim_dse_frozen.json`.
  - **Hard Assertion:** `cached_tokens == 0` and `completion_tokens == 32` for every request in every round.

## 3. 12-Candidate 3D Design Space & Pinned Serving Stack

### Design Axes (Native `DesignAxis` / `DesignSpace`, `sampler="grid"`)

| Axis | Values | Unit |
|---|---|---|
| `chunked_prefill_size` | `(2048, 4096, 8192)` | tokens |
| `admission_cap` | `(1, 2)` | concurrent reqs |
| `max_total_tokens` | `(131072, 524288)` | KV pool tokens |

- **Total candidates:** `3 × 2 × 2 = 12`
- **Retest budget:** `budget_k = 2` -> **`10/12 = 83.33%` reduction** (`>= 50.0%` D3 bar)

### Pinned SGLang Serving Stack (matching Gate 3.3a `service-mixed-cold`)

- Device: RTX 5090 D (`32,607 MiB` GDDR7, WSL2 `Ubuntu-Qwen4` / Windows WDDM)
- Model path: `/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated`
- SGLang tree: `/opt/qwen4/work/fp4-pv-prefill-sglang/python`
- **Varying flags ONLY:** `--chunked-prefill-size`, `--max-running-requests`, `--max-total-tokens`
- Pinned flags: non-hybrid batching (`allow_mixed_batch=false`, `policy=prefill_first`), prefill CUDA graph disabled, FP4 KV cache, Exact-V FP16 PV attention, DFLASH speculative decoding (`block_size=8`), HiCache enabled, loopback endpoint (`127.0.0.1`).
- Reveal preflight capture: record verbatim `git rev-parse HEAD` (SGLang tree), dirty files, driver/CUDA/PyTorch/Triton versions, and model config SHA-256 digests.

## 4. Pure-Catalog Model & Deterministic Sensitivity Scenarios

To drive `infrarig.library.dse.run_workspace_dse(..., verify_simpy_sample=4)` with **zero custom component registries** and **zero modifications to `infrarig/*`**, each `(candidate, scenario)` compiles to a **100% pure-catalog Schema v1 `Model`**:

- Standard `command_ring_buffer@1` (`queue_depth=4`, `sync_blocking=True`, `segments_per_prefill=1`, `segments_per_decode=1`, Vidur-style decomposed host constants verbatim from [host_backpressure.py](host_backpressure.py)).
- Unmodified 10-operator `forward/*` chain from `experiments/qwen/data/v3_burst.json`.
- Standard `batch_transfer_op@1` (`forward/wddm_spill`, `token_mode="prefill_only"`, bound to `wddm_spill_pcie` `50 B/ns`) encoding M2a's zero-fit SimGrid-style WDDM VRAM-spill term:
  - `mt524288` anchors (`p0_8192_clean_trace.json`): `4096 -> (W=872.41, R=29284)` MiB, `8192 -> (W=1729.30, R=30300)` MiB, `2048 -> (W=443.965, R=28776)` MiB (linear extrapolation).
  - `mt131072` exact M2a measured offset: `R_peak(B, 131072) = R_peak(B, 524288) - 2334 MiB` (`26442 / 26950 / 27966` MiB; frees `2.2793 GiB` -> `f_spill = 0.0000` for all chunks at `alpha >= 0.89`).
  - `f_spill = clip((R_peak - alpha * 32607) / W_chunk, 0, 1)`, `bytes_per_token = round(f_spill * 1,310,720)`.
- **Parity Verification (`--verify`):**
  - `HeapScheduler == SimPyScheduler` (`simpy==4.1.2`): **`simpy_parity="passed"` (`checked=4`)**.
  - Pure-catalog `K=1` vs unmodified `host_backpressure.py` `K=10` + `gpu_spill_oracle@1`: **`max_abs_delta_ms = 0.00041 ms` (`0.41 µs` across all 48 `(candidate, scenario)` pairs)**.
- **Transparency Note on `bottleneck_shifts`:** Native `run_workspace_dse` reports `len(bottleneck_shifts) == 0` because `v3_burst.json` emits multi-stage dict values in `by_scope[*]["busy_ns"]` whereas `infrarig/library/dse.py` expects scalar `busy_ns` when ranking scopes. Exact scalar `scope_busy_ms` (`gpu0`, `host`, `node0`, `pcie_spill`, `client`) are preserved per evaluation inside `detailed_evaluations` in the frozen JSON without modifying `infrarig/*`.

### Deterministic Sensitivity Scenarios (NOT Probability Intervals)

Incorporating the disclosed Gate 3.3a (`service-mixed-cold`) calibration lesson where cold synthetic prompts exhibited `spec_accept_length ≈ 5.44` (vs `≈ 1.20` in earlier `p0_serving`):

| Scenario | `v_cap_alpha` | `V_cap` (MiB) | DFLASH Weights (`E[accept]`) | Source |
|---|---:|---:|---|---|
| `s_low_spec_strict` | `0.89` | 29,020.23 | `[80, 20, 0, 0, 0, 0, 0, 0]` (`1.20`) | M2a `0.89` bracket + `p0_serving` |
| `s_low_spec_central` | `0.90` | 29,346.30 | `[80, 20, 0, 0, 0, 0, 0, 0]` (`1.20`) | M2a `0.90` reserve + `p0_serving` |
| `s_high_spec_strict` | `0.89` | 29,020.23 | `[102, 13, 6, 4, 1, 0, 3, 201]` (`5.44`) | M2a `0.89` bracket + Gate 3.3a `n=330` hist |
| `s_high_spec_central` | `0.90` | 29,346.30 | `[102, 13, 6, 4, 1, 0, 3, 201]` (`5.44`) | M2a `0.90` reserve + Gate 3.3a `n=330` hist |

## 5. Frozen Objectives, Hard Constraints, Shortlist & 1D Reversal Scans

- **Primary objective:** `makespan_ms` (`lower`, `tie_fraction = 0.03`)
- **Secondary objective:** `goodput_rps` (`higher`, `tie_fraction = 0.03`; per-request SLO: `ttft_ms <= 0.25 * prompt_tokens` -> `1024 / 2048 / 3072 / 4096 ms`, `tpot_ms <= 20.0 ms`)
- **Hard constraints:** `min_slo_pass_ratio >= 0.50` AND `max_req_tpot_ms <= 30.0 ms`

### Native `run_workspace_dse` Decision Summary

- **Strict `K=1` Consensus (`makespan_ms`):** `None` (**`abstention_reason = "tie_in_scenario"`** — `8192/cap2/131072` and `4096/cap2/131072` are within `3%` tie band: `+0.54%` to `+0.68%`).
- **Primary `K=2` Minimax-Regret Shortlist (`exact_enum`):**
  - `['chunked_prefill_size=2048_admission_cap=1_max_total_tokens=131072', 'chunked_prefill_size=8192_admission_cap=2_max_total_tokens=131072']`
  - Predicted `worst_case_regret = 0.000000` across all 4 scenarios; **`reduction_ratio = 83.33%`** (`10/12` pruned).
  - *(Transparency note: `8192/cap2/131072` alone hits `0.00%` regret across all 4 scenarios; `exact_enum` breaks the zero-regret tie lexicographically on the second slot.)*
- **Secondary `goodput_rps` Shortlist (`K=2`):**
  - `consensus = None` (`tie_in_scenario`); shortlist `['chunked_prefill_size=8192_admission_cap=1_max_total_tokens=131072', 'chunked_prefill_size=8192_admission_cap=2_max_total_tokens=131072']`, `worst_case_regret = 0.000000` (brackets the regime reversal where `cap=1` wins low-spec goodput at `1.551 rps` and `cap=2` wins high-spec goodput at `2.199 rps`).
- **`unanimous_exclusions` (`8/12`):** `2048/cap1/131k`, `2048/cap1/524k`, `2048/cap2/131k`, `2048/cap2/524k`, `4096/cap2/131k`, `4096/cap2/524k`, `8192/cap1/524k`, `8192/cap2/524k`.
- **Pareto Fronts:**
  - `s_low_spec_strict` & `s_low_spec_central`: `['8192/cap2/131k', '8192/cap1/131k']` (infeasible: `4` in strict, `3` in central due to `max_req_tpot_ms > 30.0 ms`).
  - `s_high_spec_strict` & `s_high_spec_central`: `['8192/cap2/131k']` (`0` infeasible).

### 1D Continuous Reversal Scans (`v_cap_alpha in [0.87, 0.96]`, `mt=524288, cap=2`)

| Scenario | Eval Count | Transition | Threshold | Bracket `[lo, hi]` | Margin vs `0.90` |
|---|---:|---|---:|---|---:|
| `s_high_spec_central` | 43 | Reversal: `8192 -> 2048` | `0.87730` | `[0.87727, 0.87734]` | `-0.02270` |
| `s_high_spec_central` | 43 | Reversal: `2048 -> 4096` | `0.89371` | `[0.89367, 0.89375]` | `-0.00629` |
| `s_high_spec_central` | 43 | Reversal: `4096 -> 8192` | `0.92863` | `[0.92859, 0.92867]` | `+0.02863` |
| `s_high_spec_central` | 43 | Cliff (`max_req_tpot_ms`): `2048` feas | `0.87730` | `[0.87727, 0.87734]` | `-0.02270` |
| `s_high_spec_central` | 43 | Cliff (`max_req_tpot_ms`): `4096` feas | `0.88348` | `[0.88344, 0.88352]` | `-0.01652` |
| `s_low_spec_central` | 37 | Reversal: `None -> 4096` | `0.89723` | `[0.89719, 0.89727]` | `-0.00277` |
| `s_low_spec_central` | 37 | Reversal: `4096 -> 8192` | `0.92863` | `[0.92859, 0.92867]` | `+0.02863` |
| `s_low_spec_central` | 37 | Cliff (`max_req_tpot_ms`): `4096` feas | `0.89723` | `[0.89719, 0.89727]` | `-0.00277` |
| `s_low_spec_central` | 37 | Cliff (`max_req_tpot_ms`): `8192` feas | `0.90074` | `[0.90070, 0.90078]` | `+0.00074` |

### 12-Candidate Predicted Summary (`makespan_ms` / `goodput_rps` / `status`)

| Config (`ch / cap / mt`) | `s_low_spec_strict` | `s_low_spec_central` | `s_high_spec_strict` | `s_high_spec_central` |
|---|---|---|---|---|
| `8192 / 2 / 131072` | **2288.33** / 1.311 (3/4, feas) | **2288.33** / 1.311 (3/4, feas) | **1818.99** / **2.199** (4/4, feas) | **1818.99** / **2.199** (4/4, feas) |
| `4096 / 2 / 131072` | 2300.67 / 0.869 (2/4, feas) | 2300.67 / 0.869 (2/4, feas) | 1831.34 / 1.638 (3/4, feas) | 1831.34 / 1.638 (3/4, feas) |
| `4096 / 2 / 524288` | 2625.31 / 0.762 (2/4, **infeas**) | 2300.67 / 0.869 (2/4, feas) | 2155.98 / 1.392 (3/4, feas) | 1831.34 / 1.638 (3/4, feas) |
| `2048 / 2 / 131072` | 2477.52 / 0.807 (2/4, **infeas**) | 2477.52 / 0.807 (2/4, **infeas**) | 2008.19 / 1.494 (3/4, feas) | 2008.19 / 1.494 (3/4, feas) |
| `2048 / 2 / 524288` | 2477.52 / 0.807 (2/4, **infeas**) | 2477.52 / 0.807 (2/4, **infeas**) | 2008.19 / 1.494 (3/4, feas) | 2008.19 / 1.494 (3/4, feas) |
| `8192 / 1 / 131072` | 2579.06 / **1.551** (4/4, feas) | 2579.06 / **1.551** (4/4, feas) | 1877.23 / 2.131 (4/4, feas) | 1877.23 / 2.131 (4/4, feas) |
| `4096 / 1 / 131072` | 2595.55 / 1.541 (4/4, feas) | 2595.55 / 1.541 (4/4, feas) | 1893.72 / 2.112 (4/4, feas) | 1893.72 / 2.112 (4/4, feas) |
| `4096 / 1 / 524288` | 2920.19 / 1.370 (4/4, feas) | 2595.55 / 1.541 (4/4, feas) | 2218.36 / 1.803 (4/4, feas) | 1893.72 / 2.112 (4/4, feas) |
| `2048 / 1 / 131072` | 2772.39 / 1.443 (4/4, feas) | 2772.39 / 1.443 (4/4, feas) | 2070.56 / 1.932 (4/4, feas) | 2070.56 / 1.932 (4/4, feas) |
| `2048 / 1 / 524288` | 2772.39 / 1.443 (4/4, feas) | 2772.39 / 1.443 (4/4, feas) | 2070.56 / 1.932 (4/4, feas) | 2070.56 / 1.932 (4/4, feas) |
| `8192 / 2 / 524288` | 3082.95 / 0.649 (2/4, **infeas**) | 2880.49 / 0.694 (2/4, **infeas**) | 2613.62 / 1.148 (3/4, feas) | 2411.16 / 1.244 (3/4, feas) |
| `8192 / 1 / 524288` | 3373.68 / 1.186 (4/4, feas) | 3171.22 / 1.261 (4/4, feas) | 2671.85 / 1.497 (4/4, feas) | 2469.39 / 1.620 (4/4, feas) |

## 6. Live Measurement Design, Baselines & Exit Thresholds

- **Design:** **2 randomized interleaved blocks** across all 12 configs; **1 warmed isolated server per `(block, config)` running 3 consecutive independent cold-prefix reps**.
  - Total independent cold samples: `2 blocks × 3 reps = 6` per config (`72` rounds × `4` requests = `288` cold requests, `cached_tokens == 0`, ~15 min total on RTX 5090 D).
- **Required per-round JSONL fields:** `block`, `rep`, `chunked_prefill_size`, `admission_cap`, `max_total_tokens`, `makespan_ms`, `requests` (list of 4 dicts with `prompt_tokens`, `cached_tokens`, `completion_tokens`, `ttft_ms`, `tpot_ms`, `spec_accept_length`, `spec_verify_ct`, `output_ids_sha256`).
- **Baselines:**
  - `exhaustive_12` (oracle cost = 12 configs, `0.00%` regret)
  - `always_524k_8192_cap2`
  - `always_524k_2048_cap2`
  - `always_131k_4096_cap1`
  - `random_K2_exact_66_pairs` (exact expectation over all `C(12, 2) = 66` pairs)
- **D3 Exit Thresholds (Immutable):**
  1. `K=2` shortlist real observed Regret **`<= 5.0%`** on primary `makespan_ms`
  2. Candidate retest reduction **`>= 50.0%`** (`10/12 = 83.33%`)
  3. Reversal direction match: `mt131072: 8192 <= 4096 * 1.03` (faster or within 3% tie), AND `mt524288: 2048 < 8192`
  4. Per-config relative MAD **`<= 10.0%`**

## 7. Immutable Freeze Pointer

- **Status:** **`FROZEN`** (`frozen_awaiting_reveal`)
- **Frozen Artifact:** [d3_multi_dim_dse_frozen.json](d3_multi_dim_dse_frozen.json)
- **Envelope SHA-256:** `b57b0f3191a663889067926a2dbbf2a73a37569ce7643e0504a836f409882bc0`
- **Native `space_digest`:** `18dcbc7909ae3f235880996c7dc9baf56b049976369bad5977d9a6ce770f1b95`
- **Verification & Scoring Commands:**

```powershell
# Verify frozen SHA-256, source hashes, native replay, SimPy parity, and K=10 parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.d3_multi_dim_dse_study --verify

# Score live reveal JSONL against frozen forecast
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.d3_multi_dim_dse_study --score <observed.jsonl>
```
